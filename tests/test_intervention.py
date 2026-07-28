import json
from pathlib import Path

from wd2_controller.intervention import (
    ControlState,
    FrameSample,
    InterventionController,
    NoOpExecutor,
)


def sample(timestamp: int, focus: bool = True) -> FrameSample:
    return FrameSample(
        timestamp, timestamp, {"steer": 0}, "model_proposed", b"jpeg", focus_valid=focus
    )


def test_three_f8s_write_complete_scenario(tmp_path: Path) -> None:
    executor = NoOpExecutor()
    flow = InterventionController(tmp_path, "s", executor)
    flow.record(sample(1))
    flow.f8(2)
    flow.record(sample(3))
    flow.f8(4)
    flow.record(sample(5))
    flow.f8(6)
    data = json.loads((flow.store.path / "scenario.json").read_text())
    assert flow.state is ControlState.AI_ACTIVE
    assert data["status"] == "completed" and data["sections"] == {
        "bad_attempt": True,
        "recovery_reset": True,
        "clean_replay": True,
    }
    assert executor.calls == ["release_all_actions", "enter_human_mode"]


def test_discard_emergency_and_crash_recovery(tmp_path: Path) -> None:
    flow = InterventionController(tmp_path, "s")
    flow.f8(2)
    flow.f7(3)
    assert flow.state is ControlState.HUMAN_ONLY
    flow = InterventionController(tmp_path, "s")
    flow.f8(4)
    assert InterventionController.recover_interrupted(tmp_path)
    assert json.loads((flow.store.path / "scenario.json").read_text())["status"] == "interrupted"


def test_buffer_bounds_timing_and_invalid_focus(tmp_path: Path) -> None:
    flow = InterventionController(tmp_path, "s", pre_takeover_seconds=1)
    flow.record(sample(0))
    flow.record(sample(2_000_000_000, focus=False))
    flow.f8(2_500_000_000)
    labels = (flow.store.path / "bad_attempt" / "labels.jsonl").read_text().splitlines()
    row = json.loads(labels[0])
    assert len(labels) == 1 and row["time_to_takeover_ms"] == 500.0
    assert row["file"] == "frames/frame_2000000000_0000.jpg"
    assert (flow.store.path / "bad_attempt" / row["file"]).exists()
    assert json.loads((flow.store.path / "scenario.json").read_text())["training_eligible"] is False


def test_repeat_marker_and_observation_metadata_are_audit_only(tmp_path: Path) -> None:
    flow = InterventionController(
        tmp_path,
        "s",
        metadata={"failure_group_id": "brake-at-junction", "route_id": "r1"},
    )
    flow.record(
        FrameSample(
            0,
            0,
            {"steer": 0},
            "model_proposed",
            b"jpeg",
            model_action={"steer": 0, "brake_reverse": 0},
            observation={"screen_state": "driving"},
        )
    )
    flow.f8(1_000_000_000)
    assert flow.repeat_mistake(1_100_000_000)
    assert not flow.repeat_mistake(1_200_000_000)
    flow.record(FrameSample(1_500_000_000, 0, {"steer": 1}, "physical_human", b"jpeg"))
    flow.f8(2_000_000_000)
    flow.f8(3_000_000_000)
    data = json.loads((flow.store.path / "scenario.json").read_text())
    label = json.loads((flow.store.path / "bad_attempt" / "labels.jsonl").read_text())
    assert data["schema_version"] == 2
    assert data["repeat_mistake"] is True and data["repeat_mistake_count"] == 1
    assert data["collection_metadata"]["failure_group_id"] == "brake-at-junction"
    assert label["observation"] == {"screen_state": "driving"}
    assert data["timing_profile"]["label"] == "early_preventive_candidate"
