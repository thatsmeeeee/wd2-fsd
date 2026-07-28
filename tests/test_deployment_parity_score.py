import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "score_deployment_parity.py"
SPEC = importlib.util.spec_from_file_location("score_deployment_parity", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
score = MODULE.score


def row(session: str, timestamp: int, target: int, predicted: int, *, target_brake: bool = False, predicted_brake: bool = False) -> dict:
    action = {"steer": predicted, "throttle": False, "brake_reverse": predicted_brake}
    return {
        "session_id": session,
        "control_timestamp_ns": timestamp,
        "target_action": {"steer": target, "throttle": 0, "brake_reverse": target_brake},
        "previous_action": [0.0, 0.0, 0.0, 0.0],
        "raw_action": action,
        "post_gate_action": action,
        "gate_reason": "allowed",
    }


def test_sequence_metrics_do_not_cross_session_boundaries() -> None:
    rows = [
        row("a", 0, 0, 0),
        row("a", 1_000_000_000, 0, 0),
        row("b", 100_000_000_000, 1, 1),
        row("b", 101_000_000_000, 1, 1),
    ]

    result = score(rows, "post_gate_action")

    assert result["action_switches_per_minute"] == 0.0
    assert result["target_action_switches_per_minute"] == 0.0
    assert result["action_run_length_ticks"] == {"median": 2, "p95": 2}


def test_switch_rate_sums_session_durations_instead_of_capture_gap() -> None:
    rows = [
        row("a", 0, 0, 0),
        row("a", 1_000_000_000, 1, 1),
        row("b", 100_000_000_000, 0, 0),
        row("b", 101_000_000_000, -1, -1),
    ]

    result = score(rows, "post_gate_action")

    assert result["action_switches_per_minute"] == 60.0
    assert result["target_action_switches_per_minute"] == 60.0


def test_directional_onset_release_and_brake_onset_metrics_are_reported() -> None:
    rows = [
        row("a", 0, 0, 0),
        row("a", 1, 1, 1),
        row("a", 2, 1, 1, target_brake=True, predicted_brake=True),
        row("a", 3, 0, 0, target_brake=False, predicted_brake=False),
    ]

    result = score(rows, "post_gate_action")

    assert result["steer_onset_f1"] == 1.0
    assert result["steer_release_f1"] == 1.0
    assert result["brake_onset_f1"] == 1.0
