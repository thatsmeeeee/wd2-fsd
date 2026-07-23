from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_deployment_parity.py"
SPEC = importlib.util.spec_from_file_location("deployment_parity", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_shuffle_is_deterministic_derangement_with_time_separation() -> None:
    rows = [{"frame_receipt_ts_ns": index * 4_000_000_000} for index in range(5)]
    first = MODULE.shuffled_indices(rows, seed=23, minimum_separation_ns=3_000_000_000)
    second = MODULE.shuffled_indices(rows, seed=23, minimum_separation_ns=3_000_000_000)
    assert first == second
    assert all(source != target for target, source in enumerate(first))
    assert all(
        abs(rows[source]["frame_receipt_ts_ns"] - rows[target]["frame_receipt_ts_ns"])
        >= 3_000_000_000
        for target, source in enumerate(first)
    )


def test_scene_minimap_mask_zeros_only_the_minimap_region() -> None:
    scene = torch.ones(3, 100, 100)
    MODULE.mask_minimap(scene, (0.0, 0.67, 0.16, 1.0))
    assert torch.all(scene[:, 67:, :16] == 0)
    assert torch.all(scene[:, :67, :] == 1)
    assert torch.all(scene[:, 67:, 16:] == 1)


def test_expert_seed_mode_is_exposed_by_the_cli_contract() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert "gated_self_expert_seed" in source
