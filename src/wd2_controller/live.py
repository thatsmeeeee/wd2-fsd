"""Human-gated, macOS-only flight-test controller for a single GFN window.

This is deliberately a constrained test harness, not an unattended driver.
It requires an explicit live switch, checks that the selected window owns the
foreground before every key transition, and releases every synthetic key on
exit, loss of focus, low confidence, or F8 takeover.
"""

from __future__ import annotations

import argparse
import signal
import subprocess
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from PIL import Image

from .action_gate import ActionGate, KeyboardAction, action_confidence
from .checkpoint_runtime import build_policy_checkpoint, read_policy_checkpoint
from .data import crop_minimap, image_tensor
from .intervention_bridge import PolicySidecar
from .train import choose_device


KEY_CODES = {"a": 0, "s": 1, "d": 2, "w": 13}
F8_KEY_CODE = 100
F10_KEY_CODE = 109


@dataclass(frozen=True)
class WindowTarget:
    window_id: int
    pid: int
    owner: str
    title: str


def macos_apis():
    try:
        import Quartz
        from AppKit import NSWorkspace
    except ImportError as error:
        raise SystemExit(
            "Live control needs the macOS extras. Run: .venv/bin/python -m pip install -e '.[live]'"
        ) from error
    return Quartz, NSWorkspace


def require_accessibility_permission() -> None:
    Quartz, _ = macos_apis()
    preflight = getattr(Quartz, "CGPreflightPostEventAccess", None)
    if preflight is not None and not preflight():
        raise SystemExit(
            "Accessibility permission is missing. Enable it for the terminal in "
            "System Settings > Privacy & Security > Accessibility."
        )


def find_target(window_id: int) -> WindowTarget:
    Quartz, _ = macos_apis()
    for row in Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionAll, Quartz.kCGNullWindowID):
        if int(row.get(Quartz.kCGWindowNumber, -1)) == window_id:
            return WindowTarget(
                window_id=window_id,
                pid=int(row.get(Quartz.kCGWindowOwnerPID, 0)),
                owner=str(row.get(Quartz.kCGWindowOwnerName, "")),
                title=str(row.get(Quartz.kCGWindowName, "")),
            )
    raise SystemExit(f"Window {window_id} was not found. Run ./scripts/wd2_recorder.sh list-windows.")


def frontmost_target() -> WindowTarget:
    Quartz, NSWorkspace = macos_apis()
    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    if app is None:
        raise SystemExit("No foreground application was found.")
    pid = int(app.processIdentifier())
    candidates = []
    for row in Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID):
        bounds = row.get(Quartz.kCGWindowBounds, {})
        if int(row.get(Quartz.kCGWindowOwnerPID, -1)) != pid or int(row.get(Quartz.kCGWindowLayer, 1)) != 0:
            continue
        if float(bounds.get("Width", 0)) < 200 or float(bounds.get("Height", 0)) < 200:
            continue
        candidates.append((float(bounds["Width"]) * float(bounds["Height"]), row))
    if not candidates:
        raise SystemExit("The focused app has no usable on-screen window. Focus the GFN game and try again.")
    _, row = max(candidates, key=lambda item: item[0])
    return WindowTarget(
        window_id=int(row[Quartz.kCGWindowNumber]), pid=pid,
        owner=str(row.get(Quartz.kCGWindowOwnerName, "")), title=str(row.get(Quartz.kCGWindowName, "")),
    )


class MacKeyEmitter:
    def __init__(self, target: WindowTarget) -> None:
        self.Quartz, self.NSWorkspace = macos_apis()
        self.target = target
        self.pressed: set[str] = set()

    def focused(self) -> bool:
        app = self.NSWorkspace.sharedWorkspace().frontmostApplication()
        return app is not None and int(app.processIdentifier()) == self.target.pid

    def _post(self, key: str, down: bool) -> None:
        event = self.Quartz.CGEventCreateKeyboardEvent(None, KEY_CODES[key], down)
        self.Quartz.CGEventPost(self.Quartz.kCGHIDEventTap, event)

    def apply(self, action: KeyboardAction) -> None:
        desired = {
            "a" if action.steer < 0 else "d" if action.steer > 0 else None,
            "w" if action.throttle else None,
            "s" if action.brake_reverse else None,
        } - {None}
        for key in sorted(self.pressed - desired):
            self._post(key, False)
        for key in sorted(desired - self.pressed):
            self._post(key, True)
        self.pressed = desired

    def release_all(self) -> None:
        for key in sorted(self.pressed):
            self._post(key, False)
        self.pressed.clear()

    def takeover_pressed(self) -> bool:
        return bool(self.Quartz.CGEventSourceKeyState(self.Quartz.kCGEventSourceStateHIDSystemState, F8_KEY_CODE))

    def resume_pressed(self) -> bool:
        return bool(self.Quartz.CGEventSourceKeyState(self.Quartz.kCGEventSourceStateHIDSystemState, F10_KEY_CODE))


def capture_window(window_id: int, path: Path) -> Image.Image:
    completed = subprocess.run(
        ["/usr/sbin/screencapture", "-x", "-l", str(window_id), str(path)],
        text=True,
        capture_output=True,
    )
    if completed.returncode:
        raise RuntimeError(completed.stderr.strip() or "screencapture failed")
    with Image.open(path) as source:
        return source.convert("RGB").copy()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Constrained live GFN flight test. F8 enters persistent human mode; "
            "F10 explicitly resumes AI."
        )
    )
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument("--window-id", type=int)
    target_group.add_argument("--frontmost", action="store_true", help="Use the game window focused during the 3-second countdown.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--enable-live", action="store_true", help="Required before any synthetic key is emitted.")
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--rate-hz", type=float, default=7.5)
    parser.add_argument("--min-confidence", type=float, default=0.85)
    parser.add_argument(
        "--policy-log",
        type=Path,
        help="Optional append-only policy sidecar for offline human-takeover merging.",
    )
    args = parser.parse_args()
    if not args.enable_live:
        raise SystemExit("Refusing to emit keys without --enable-live.")
    if not 1 <= args.max_seconds <= 60:
        raise SystemExit("--max-seconds must be between 1 and 60 for a flight test.")
    if not 1 <= args.rate_hz <= 10:
        raise SystemExit("--rate-hz must be between 1 and 10.")

    require_accessibility_permission()
    supplied_config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    checkpoint = read_policy_checkpoint(args.checkpoint)
    device = choose_device(supplied_config.get("train", {}).get("device", "auto"))
    model, config = build_policy_checkpoint(checkpoint, device, supplied_config)
    clip_length = int(config["data"]["clip_length"])
    box = tuple(config["data"]["minimap_box"])
    frames, minimaps, previous_actions = (
        deque(maxlen=clip_length),
        deque(maxlen=clip_length),
        deque(maxlen=clip_length),
    )
    previous_action = [0.0, 0.0, 0.0, 0.0]
    gate = ActionGate(min_confidence=args.min_confidence, max_steer_hold_ticks=6)
    stop = False
    human_mode = False
    previous_f8 = False
    previous_f10 = False

    def request_stop(*_unused: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    policy_session_id = (
        f"policy-{args.policy_log.stem}" if args.policy_log is not None else "live-policy"
    )
    policy_sidecar = PolicySidecar(args.policy_log, policy_session_id)
    print("Focus GFN now. The test begins in 3 seconds.")
    time.sleep(3)
    target = frontmost_target() if args.frontmost else find_target(args.window_id)
    emitter = MacKeyEmitter(target)
    print(
        f"LIVE TEST: {target.owner} / {target.title} (window {target.window_id}); "
        "F8=human takeover, F10=explicit AI resume, Ctrl-C=stop."
    )
    deadline = time.monotonic() + args.max_seconds
    period = 1 / args.rate_hz
    with tempfile.TemporaryDirectory(prefix="wd2-live-") as directory, torch.no_grad():
        image_path = Path(directory) / "frame.jpg"
        try:
            while not stop and time.monotonic() < deadline:
                started = time.monotonic()
                f8_now = emitter.takeover_pressed()
                f10_now = emitter.resume_pressed()
                f8_edge = f8_now and not previous_f8
                f10_edge = f10_now and not previous_f10
                previous_f8, previous_f10 = f8_now, f10_now
                if not human_mode and f8_edge:
                    human_mode = True
                    emitter.release_all()
                    previous_action = [0.0, 0.0, 0.0, 0.0]
                    policy_sidecar.event("takeover", reason="F8")
                    print("F8 takeover: AI paused, human has control.", flush=True)
                if human_mode:
                    if f10_edge:
                        human_mode = False
                        frames.clear()
                        minimaps.clear()
                        previous_actions.clear()
                        previous_action = [0.0, 0.0, 0.0, 0.0]
                        policy_sidecar.event("resume_ai", reason="F10")
                        print(
                            "F10 resume: AI restarting after context warmup; "
                            "human remains responsible for takeover.",
                            flush=True,
                        )
                    else:
                        time.sleep(max(0.0, period - (time.monotonic() - started)))
                        continue
                if human_mode:
                    continue
                if emitter.takeover_pressed():
                    # The edge was consumed above; keep the loop fail-closed if
                    # the key remains physically held.
                    time.sleep(max(0.0, period - (time.monotonic() - started)))
                    continue
                if not emitter.focused():
                    emitter.release_all()
                    if not human_mode:
                        human_mode = True
                        policy_sidecar.event("takeover", reason="focus_lost")
                        print("GFN focus lost: AI paused, human has control.", flush=True)
                    time.sleep(max(0.0, period - (time.monotonic() - started)))
                    continue
                image = capture_window(target.window_id, image_path)
                frames.append(image_tensor(image, (config["data"]["image_width"], config["data"]["image_height"])))
                minimap = crop_minimap(image, box)
                minimaps.append(image_tensor(minimap, (192, 192)))
                # Live mode must use its own last emitted action; never human labels.
                previous_actions.append(previous_action)
                if len(frames) == clip_length:
                    scene = torch.stack(list(frames)).unsqueeze(0).to(device)
                    maps = torch.stack(list(minimaps)).unsqueeze(0).to(device)
                    history = torch.tensor(list(previous_actions), dtype=torch.float32).unsqueeze(0).to(device)
                    outputs, _ = model(scene, maps, history)
                    steer_logits = outputs["steer_logits"][0, 0]
                    steer_probabilities = torch.softmax(steer_logits, dim=-1).cpu().tolist()
                    pedals = torch.sigmoid(outputs["pedal_logits"][0, 0]).cpu().tolist()
                    confidence = action_confidence(steer_probabilities, pedals)
                    proposal = KeyboardAction(int(steer_logits.argmax().item()) - 1, pedals[0] >= .5, pedals[1] >= .5)
                    decision = gate.decide(proposal, frame_valid=True, focused=emitter.focused(), confidence=confidence.minimum, manual_takeover=emitter.takeover_pressed())
                    emitter.apply(decision.action if decision.allowed else KeyboardAction())
                    emitted = decision.action if decision.allowed else KeyboardAction()
                    previous_action = [float(emitted.throttle), float(emitted.steer < 0), float(emitted.steer > 0), float(emitted.brake_reverse)]
                    policy_sidecar.event(
                        "policy_tick",
                        monotonic_ns=time.monotonic_ns(),
                        proposal={
                            "steer": proposal.steer,
                            "throttle": proposal.throttle,
                            "brake_reverse": proposal.brake_reverse,
                        },
                        emitted_action={
                            "steer": emitted.steer,
                            "throttle": emitted.throttle,
                            "brake_reverse": emitted.brake_reverse,
                        },
                        gate_allowed=decision.allowed,
                        gate_reason=decision.reason,
                        confidence={
                            "minimum": confidence.minimum,
                            "steering": confidence.steering,
                            "throttle": confidence.throttle,
                            "brake_reverse": confidence.brake_reverse,
                        },
                        focused=emitter.focused(),
                    )
                    print(
                        f"t={args.max_seconds - max(0, deadline - time.monotonic()):4.1f}s "
                        f"conf={confidence.minimum:.2f} "
                        f"(steer={confidence.steering:.2f},W={confidence.throttle:.2f},S={confidence.brake_reverse:.2f}) "
                        f"gate={decision.reason} "
                        f"raw=(steer={proposal.steer:+d},W={pedals[0]:.3f},S={pedals[1]:.3f}) "
                        f"applied=(steer={emitted.steer:+d},W={int(emitted.throttle)},S={int(emitted.brake_reverse)})",
                        flush=True,
                    )
                time.sleep(max(0.0, period - (time.monotonic() - started)))
        finally:
            emitter.release_all()
            policy_sidecar.close()
    print("Live test ended; all synthetic keys released.")


if __name__ == "__main__":
    main()
