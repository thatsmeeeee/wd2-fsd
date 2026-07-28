import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "summarize_policy_candidate.py"
SPEC = importlib.util.spec_from_file_location("summarize_policy_candidate", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_compact_policy_metrics_preserves_safety_fields() -> None:
    metrics = {
        "overall": {
            "steer_macro_f1": 0.4,
            "gain_over_persistence": 0.1,
            "steer_onset_f1": 0.2,
            "steer_release_f1": 0.3,
            "brake_f1": 0.1,
            "brake_onset_f1": 0.2,
            "false_turn_rate_on_straight": 0.1,
            "action_distribution": {"neutral_rate": 0.4},
        },
        "offline_gate": {"status": "reject"},
    }
    result = MODULE.compact(metrics)
    assert result["brake_f1"] == 0.1
    assert result["offline_gate"]["status"] == "reject"
