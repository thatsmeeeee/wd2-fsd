from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "pipeline_status.py"
SPEC = importlib.util.spec_from_file_location("pipeline_status", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_readable_duration() -> None:
    assert MODULE.readable(65) == "00:01:05"
    assert MODULE.readable(None) == "odhaduji"
