#!/usr/bin/env python3
"""Generate a fake intervention scenario; it never interacts with a game."""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from wd2_controller.intervention import FrameSample, InterventionController  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, default=Path("artifacts/intervention-simulation"))
parser.add_argument("--discard", action="store_true")
parser.add_argument("--emergency-stop", action="store_true")
parser.add_argument("--simulate-crash", action="store_true")
parser.add_argument("--repeat-mistake", action="store_true")
args = parser.parse_args()
controller = InterventionController(args.output, "simulated-session")
for i in range(10):
    controller.record(FrameSample(i * 1_000_000_000, i, {"steer": 0}, "model_proposed", b"jpeg"))
controller.f8(10_000_000_000)
if args.repeat_mistake:
    controller.repeat_mistake(10_100_000_000)
if args.simulate_crash:
    print("recovered:", InterventionController.recover_interrupted(args.output))
    raise SystemExit
for i in range(2):
    controller.record(
        FrameSample((11 + i) * 1_000_000_000, 0, {"steer": 1}, "physical_human", b"jpeg")
    )
if args.discard:
    controller.f7(13_000_000_000)
elif args.emergency_stop:
    controller.f9(13_000_000_000)
else:
    controller.f8(13_000_000_000)
    for i in range(3):
        controller.record(
            FrameSample((14 + i) * 1_000_000_000, 0, {"steer": 1}, "physical_human", b"jpeg")
        )
    controller.f8(17_000_000_000)
print(
    "state:",
    controller.state.value,
    "scenario:",
    controller.store.path if controller.store else None,
)
