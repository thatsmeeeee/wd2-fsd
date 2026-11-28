import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "audit_steering_onsets.py"
SPEC = importlib.util.spec_from_file_location("audit_steering_onsets", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_directional_timing_audit_tracks_late_and_missed_onsets() -> None:
    target = [{"index": 2, "steer": -1}, {"index": 8, "steer": 1}]
    predicted = [{"index": 4, "steer": -1}, {"index": 20, "steer": 1}]
    summary = MODULE.empty_summary()

    MODULE.add_events(summary, target, predicted, early_ticks=1, late_ticks=3)
    result = MODULE.finish(summary)

    assert result["target_onsets"] == 2
    assert result["predicted_onsets"] == 2
    assert result["timing_matches"] == 1
    assert result["late_matches"] == 1
    assert result["missed_within_window"] == 1
    assert result["lead_ticks"] == {"min": -2, "p50": -2, "max": -2, "mean": -2.0}
