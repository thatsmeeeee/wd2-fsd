from __future__ import annotations

import json

import pytest
import torch

from wd2_controller.data import ActionHistoryClipDataset, action_target
from wd2_controller.history_model import HistoryOnlyPolicy
from wd2_controller.model import DualStreamPolicy
from wd2_controller.train import class_balance_weights


def test_event_target_recovers_short_key_pulse() -> None:
    row = {
        "action": {"steer": 0, "throttle": 1, "brake_reverse": 0},
        "action_pulse_next_window": {"A": True, "S": True},
    }
    assert action_target(row, "held")["steer"] == 0
    event = action_target(row, "event")
    assert event["steer"] == -1
    assert event["brake_reverse"] == 1
    assert event["throttle"] == 0


def test_balance_modes_are_mean_normalized_and_gentler() -> None:
    counts = [100, 1000, 100]
    unweighted = class_balance_weights(counts, "none")
    square_root = class_balance_weights(counts, "sqrt_inverse")
    inverse = class_balance_weights(counts, "inverse")
    assert unweighted.tolist() == pytest.approx([1, 1, 1])
    assert float(square_root.mean()) == pytest.approx(1.0)
    assert square_root[0] / square_root[1] < inverse[0] / inverse[1]


@pytest.mark.parametrize(
    ("use_minimap", "use_previous_action", "scene_pool", "map_pool"),
    [
        (True, True, (1, 1), (1, 1)),
        (True, False, (2, 3), (2, 2)),
        (False, True, (2, 3), (1, 1)),
    ],
)
def test_policy_ablation_shapes(
    use_minimap: bool,
    use_previous_action: bool,
    scene_pool: tuple[int, int],
    map_pool: tuple[int, int],
) -> None:
    model = DualStreamPolicy(
        feature_dim=32,
        hidden_dim=32,
        action_horizon=1,
        scene_pool_size=scene_pool,
        map_pool_size=map_pool,
        use_minimap=use_minimap,
        use_previous_action=use_previous_action,
    )
    outputs, hidden = model(
        torch.rand(1, 2, 3, 32, 48),
        torch.rand(1, 2, 3, 32, 32),
        torch.zeros(1, 2, 4),
    )
    assert outputs["steer_logits"].shape == (1, 1, 3)
    assert outputs["pedal_logits"].shape == (1, 1, 2)
    assert hidden.shape == (1, 1, 32)


def test_history_only_baseline_shapes() -> None:
    model = HistoryOnlyPolicy(hidden_dim=16)
    steer, pedals = model(torch.zeros(2, 10, 4))
    assert steer.shape == (2, 3)
    assert pedals.shape == (2, 2)


def test_action_history_dataset_does_not_decode_images(tmp_path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {
            "session_id": "s",
            "frame_id": index,
            "frame_receipt_ts_ns": index,
            "action": {"steer": 0, "throttle": 1, "brake_reverse": 0},
            "valid": True,
            "absolute_file": str(tmp_path / "missing.jpg"),
        }
        for index in range(2)
    ]
    manifest.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    dataset = ActionHistoryClipDataset(manifest, clip_length=2)
    sample = dataset[0]
    assert sample["previous_action"].shape == (2, 4)
