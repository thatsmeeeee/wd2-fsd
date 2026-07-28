import json
from pathlib import Path

from wd2_controller.intervention_dataset import failure_group_key, stable_split


def test_grouping_uses_only_explicit_metadata_or_marker() -> None:
    assert failure_group_key({"repeat_mistake": True}) == "repeat_mistake:unassigned"
    assert failure_group_key({"repeat_mistake": False}) == "unmarked:unassigned"
    assert failure_group_key({"collection_metadata": {"failure_group_id": "g1"}}) == "explicit:g1"


def test_stable_split_is_group_deterministic() -> None:
    assert stable_split("explicit:g1") == stable_split("explicit:g1")
    assert stable_split("explicit:g1", 0.2) in {"train", "val"}


def test_scenario_metadata_is_json_serializable(tmp_path: Path) -> None:
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps({"repeat_mistake": True}), encoding="utf-8")
    assert json.loads(path.read_text())["repeat_mistake"] is True
