"""Recorder-only intervention scenarios; deliberately contains no game control."""

from __future__ import annotations

import json
import os
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Protocol


class ControlState(str, Enum):
    AI_ACTIVE = "AI_ACTIVE"
    HUMAN_RECOVERY = "HUMAN_RECOVERY"
    CLEAN_REPLAY = "CLEAN_REPLAY"
    HUMAN_ONLY = "HUMAN_ONLY"
    FINALIZING = "FINALIZING"
    ERROR = "ERROR"


class ScenarioStatus(str, Enum):
    RECORDING = "recording"
    COMPLETED = "completed"
    DISCARDED = "discarded"
    INTERRUPTED = "interrupted"
    INVALID = "invalid"


class Executor(Protocol):
    def release_all_actions(self) -> None: ...
    def enter_human_mode(self) -> None: ...
    def resume_ai_mode(self) -> None: ...


@dataclass
class NoOpExecutor:
    calls: list[str] = field(default_factory=list)

    def release_all_actions(self) -> None:
        self.calls.append("release_all_actions")

    def enter_human_mode(self) -> None:
        self.calls.append("enter_human_mode")

    def resume_ai_mode(self) -> None:
        self.calls.append("resume_ai_mode")


@dataclass
class FrameSample:
    timestamp_ns: int
    wall_time_ns: int
    action: dict[str, int]
    action_source: str
    frame_bytes: bytes | None = None
    model_action: dict[str, int] | None = None
    confidence: float | None = None
    focus_valid: bool = True
    window_valid: bool = True
    visual_hash: str | None = None
    duplicate_candidate: bool = False
    observation: dict[str, object] | None = None

    def label(
        self, takeover_ns: int | None = None, relative_file: str | None = None
    ) -> dict[str, object]:
        data = asdict(self)
        data.pop("frame_bytes")
        if relative_file is not None:
            data["file"] = relative_file
        data["time_to_takeover_ms"] = (
            (takeover_ns - self.timestamp_ns) / 1_000_000 if takeover_ns is not None else None
        )
        return data


class RingBuffer:
    def __init__(self, seconds: float = 8, max_bytes: int = 64 * 1024 * 1024) -> None:
        self.duration_ns = int(seconds * 1_000_000_000)
        self.max_bytes = max_bytes
        self.samples: deque[FrameSample] = deque()
        self.bytes = 0

    def append(self, sample: FrameSample) -> None:
        self.samples.append(sample)
        self.bytes += len(sample.frame_bytes or b"")
        while self.samples and (
            sample.timestamp_ns - self.samples[0].timestamp_ns > self.duration_ns
            or self.bytes > self.max_bytes
        ):
            self.bytes -= len(self.samples.popleft().frame_bytes or b"")

    def snapshot(self) -> list[FrameSample]:
        return list(self.samples)


class ScenarioStore:
    def __init__(
        self,
        root: Path,
        session_id: str,
        scenario_id: str,
        pre_takeover_seconds: int,
        metadata: dict[str, object] | None = None,
    ) -> None:
        self.path = root / scenario_id
        self.path.mkdir(parents=True, exist_ok=False)
        self.scenario = {
            "schema_version": 2,
            "scenario_id": scenario_id,
            "session_id": session_id,
            "status": ScenarioStatus.RECORDING.value,
            "created_at": time.time_ns(),
            "pre_takeover_seconds": pre_takeover_seconds,
            "training_eligible": True,
            "reason": None,
            "sections": {"bad_attempt": False, "recovery_reset": False, "clean_replay": False},
            "repeat_mistake": False,
            "repeat_mistake_count": 0,
            "timing_profile": None,
        }
        if metadata:
            self.scenario["collection_metadata"] = dict(metadata)
        self.write_scenario()

    def write_scenario(self) -> None:
        temporary = self.path / "scenario.tmp"
        temporary.write_text(json.dumps(self.scenario, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, self.path / "scenario.json")

    def event(self, event: str, key: str | None, timestamp_ns: int, **extra: object) -> None:
        row = {"event": event, "key": key, "timestamp_ns": timestamp_ns, **extra}
        with (self.path / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    def write_samples(
        self, section: str, samples: list[FrameSample], takeover_ns: int | None = None
    ) -> None:
        folder = self.path / section
        frames = folder / "frames"
        frames.mkdir(parents=True, exist_ok=True)
        with (folder / "labels.jsonl").open("a", encoding="utf-8") as labels:
            for index, sample in enumerate(samples):
                relative_file = None
                if sample.frame_bytes is not None:
                    filename = f"frame_{sample.timestamp_ns}_{index:04d}.jpg"
                    (frames / filename).write_bytes(sample.frame_bytes)
                    relative_file = f"frames/{filename}"
                labels.write(
                    json.dumps(sample.label(takeover_ns, relative_file), sort_keys=True) + "\n"
                )
        self.scenario["sections"][section] = True
        if not all(item.focus_valid and item.window_valid for item in samples):
            self.scenario["training_eligible"] = False
            self.scenario["reason"] = "invalid_focus_or_window"
        self.write_scenario()

    def finish(self, status: ScenarioStatus, timestamp_ns: int, reason: str | None = None) -> None:
        self.scenario["status"] = status.value
        self.scenario["reason"] = reason or self.scenario["reason"]
        if status is not ScenarioStatus.COMPLETED:
            self.scenario["training_eligible"] = False
        if status is ScenarioStatus.COMPLETED:
            self.scenario["timing_profile"] = derive_timing_profile(self.path)
        self.scenario["finalized_at_monotonic_ns"] = timestamp_ns
        self.write_scenario()

    def mark_repeat_mistake(self, timestamp_ns: int) -> bool:
        """Record one human marker; it never changes eligibility or a model."""
        if self.scenario["repeat_mistake_count"]:
            return False
        self.scenario["repeat_mistake"] = True
        self.scenario["repeat_mistake_count"] = 1
        self.scenario["repeat_mistake_at_monotonic_ns"] = timestamp_ns
        self.event("repeat_mistake", "F6", timestamp_ns)
        self.write_scenario()
        return True


def _read_labels(path: Path) -> list[dict[str, object]]:
    labels_path = path / "labels.jsonl"
    if not labels_path.exists():
        return []
    return [json.loads(line) for line in labels_path.read_text(encoding="utf-8").splitlines() if line]


def derive_timing_profile(scenario_path: Path, early_threshold_ms: float = 1000.0) -> dict[str, object]:
    """Describe observable takeover timing without asserting why it happened."""
    bad = _read_labels(scenario_path / "bad_attempt")
    human = [
        row for section in ("recovery_reset", "clean_replay")
        for row in _read_labels(scenario_path / section)
        if row.get("action_source") == "physical_human"
    ]
    if not bad or not human:
        return {"label": "unknown", "basis": "insufficient_recorded_control_timing"}
    takeover_ns = bad[0].get("time_to_takeover_ms")
    first_human_ts = human[0].get("timestamp_ns")
    first_human_delay = None
    if isinstance(takeover_ns, (int, float)) and isinstance(first_human_ts, (int, float)):
        # time_to_takeover_ms is measured from each bad frame; recover the
        # takeover timestamp from the last pre-takeover frame.
        last_bad_ts = bad[-1].get("timestamp_ns")
        last_lead_ms = bad[-1].get("time_to_takeover_ms")
        if isinstance(last_bad_ts, (int, float)) and isinstance(last_lead_ms, (int, float)):
            takeover_at = last_bad_ts + last_lead_ms * 1_000_000
            first_human_delay = (first_human_ts - takeover_at) / 1_000_000
    if first_human_delay is None:
        return {"label": "unknown", "basis": "missing_monotonic_timestamps"}
    return {
        "label": "early_preventive_candidate" if first_human_delay <= early_threshold_ms else "late_recovery_candidate",
        "basis": "first_human_control_delay_only",
        "first_human_control_delay_ms": first_human_delay,
        "early_threshold_ms": early_threshold_ms,
        "last_model_action": bad[-1].get("model_action") or bad[-1].get("action"),
        "first_human_action": human[0].get("action"),
    }


class InterventionController:
    """Pure transition logic; callers provide recorder samples and physical keys."""

    def __init__(
        self,
        root: Path,
        session_id: str,
        executor: Executor | None = None,
        pre_takeover_seconds: int = 8,
        metadata: dict[str, object] | None = None,
    ) -> None:
        self.root, self.session_id = root, session_id
        self.executor = executor or NoOpExecutor()
        self.state = ControlState.AI_ACTIVE
        self.buffer = RingBuffer(seconds=pre_takeover_seconds)
        self.pre_takeover_seconds = pre_takeover_seconds
        self.metadata = metadata or {}
        self.store: ScenarioStore | None = None
        self.takeover_ns: int | None = None
        self.invalid_events: list[str] = []

    def record(self, sample: FrameSample) -> None:
        if self.state is ControlState.AI_ACTIVE:
            self.buffer.append(sample)
        elif self.store and self.state is ControlState.HUMAN_RECOVERY:
            self.store.write_samples("recovery_reset", [sample])
        elif self.store and self.state is ControlState.CLEAN_REPLAY:
            self.store.write_samples("clean_replay", [sample])

    def f8(self, timestamp_ns: int) -> None:
        if self.state is ControlState.AI_ACTIVE:
            scenario_id = f"scenario_{uuid.uuid4().hex}"
            self.store = ScenarioStore(
                self.root,
                self.session_id,
                scenario_id,
                self.pre_takeover_seconds,
                metadata=self.metadata,
            )
            self.takeover_ns = timestamp_ns
            self.store.scenario["takeover_at_monotonic_ns"] = timestamp_ns
            self.store.write_samples("bad_attempt", self.buffer.snapshot(), timestamp_ns)
            self.store.event("takeover", "F8", timestamp_ns)
            self.executor.release_all_actions()
            self.executor.enter_human_mode()
            self.state = ControlState.HUMAN_RECOVERY
        elif self.state is ControlState.HUMAN_RECOVERY and self.store:
            self.store.scenario["clean_replay_started_at_monotonic_ns"] = timestamp_ns
            self.store.write_scenario()
            self.store.event("clean_replay_start", "F8", timestamp_ns)
            self.state = ControlState.CLEAN_REPLAY
        elif self.state is ControlState.CLEAN_REPLAY and self.store:
            self.state = ControlState.FINALIZING
            self.store.scenario["clean_replay_ended_at_monotonic_ns"] = timestamp_ns
            self.store.event("clean_replay_end", "F8", timestamp_ns)
            self.store.finish(ScenarioStatus.COMPLETED, timestamp_ns)
            self.state = ControlState.AI_ACTIVE
        else:
            self.invalid_events.append("F8")

    def f7(self, timestamp_ns: int) -> None:
        if self.store and self.state in {ControlState.HUMAN_RECOVERY, ControlState.CLEAN_REPLAY}:
            self.store.event("scenario_discard", "F7", timestamp_ns)
            self.store.finish(ScenarioStatus.DISCARDED, timestamp_ns)
        else:
            self.invalid_events.append("F7")
        self.executor.release_all_actions()
        self.executor.enter_human_mode()
        self.state = ControlState.HUMAN_ONLY

    def f9(self, timestamp_ns: int) -> None:
        if self.store and self.state in {ControlState.HUMAN_RECOVERY, ControlState.CLEAN_REPLAY}:
            self.store.event("emergency_human_only", "F9", timestamp_ns)
            self.store.finish(ScenarioStatus.INTERRUPTED, timestamp_ns)
        self.executor.release_all_actions()
        self.executor.enter_human_mode()
        self.state = ControlState.HUMAN_ONLY

    def repeat_mistake(self, timestamp_ns: int) -> bool:
        """Attach the optional one-action recurrence marker to this scenario."""
        if not self.store or self.state not in {ControlState.HUMAN_RECOVERY, ControlState.CLEAN_REPLAY}:
            self.invalid_events.append("repeat_mistake")
            return False
        return self.store.mark_repeat_mistake(timestamp_ns)

    @staticmethod
    def recover_interrupted(root: Path) -> list[Path]:
        recovered: list[Path] = []
        for path in root.glob("scenario_*/scenario.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("status") == ScenarioStatus.RECORDING.value:
                data.update(
                    status=ScenarioStatus.INTERRUPTED.value,
                    training_eligible=False,
                    reason="recovered_after_crash",
                )
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
                os.replace(temporary, path)
                recovered.append(path.parent)
        return recovered
