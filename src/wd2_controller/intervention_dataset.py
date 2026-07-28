"""Offline grouping and export helpers for human-gated intervention scenarios."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def failure_group_key(scenario: dict) -> str:
    """Return only an explicit or recurrence marker; never infer a failure cause."""
    metadata = scenario.get("collection_metadata") or {}
    explicit = metadata.get("failure_group_id")
    if explicit:
        return f"explicit:{explicit}"
    if scenario.get("repeat_mistake"):
        return "repeat_mistake:unassigned"
    return "unmarked:unassigned"


def scenario_summary(path: Path) -> dict[str, object]:
    scenario_path = path / "scenario.json"
    if not scenario_path.exists():
        return {"scenario_id": path.name, "status": "missing", "group_key": "invalid"}
    scenario = json.loads(scenario_path.read_text(encoding="utf-8"))
    sections = {}
    for section in ("bad_attempt", "recovery_reset", "clean_replay"):
        sections[section] = len(read_jsonl(path / section / "labels.jsonl"))
    return {
        "scenario_id": scenario.get("scenario_id", path.name),
        "session_id": scenario.get("session_id"),
        "status": scenario.get("status"),
        "training_eligible": bool(scenario.get("training_eligible", False)),
        "repeat_mistake": bool(scenario.get("repeat_mistake", False)),
        "timing_profile": scenario.get("timing_profile"),
        "group_key": failure_group_key(scenario),
        "collection_metadata": scenario.get("collection_metadata", {}),
        "sections": sections,
    }


def summaries(root: Path) -> list[dict[str, object]]:
    return [scenario_summary(path) for path in sorted(root.glob("scenario_*"))]


def stable_split(group_key: str, val_fraction: float = 0.2) -> str:
    """Split complete groups deterministically; never split one scenario's rows."""
    digest = hashlib.sha256(group_key.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / 2**64
    return "val" if bucket < val_fraction else "train"


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            count += 1
    return count
