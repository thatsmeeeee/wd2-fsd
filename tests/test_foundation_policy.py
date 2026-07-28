from __future__ import annotations

import sys
import types
from pathlib import Path

import torch
import yaml

from wd2_controller.model import DualStreamPolicy


class _FakeDINO(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(hidden_sizes=[8, 16, 24, 32])

    def forward(self, *, pixel_values: torch.Tensor, output_hidden_states: bool) -> types.SimpleNamespace:
        assert output_hidden_states is True
        feature_map = torch.zeros((pixel_values.shape[0], 32, 6, 10), dtype=pixel_values.dtype, device=pixel_values.device)
        return types.SimpleNamespace(hidden_states=(pixel_values, feature_map))


def test_dinov3_encoder_keeps_policy_contract(monkeypatch) -> None:
    fake_transformers = types.SimpleNamespace(
        AutoModel=types.SimpleNamespace(
            from_pretrained=lambda *args, **kwargs: _FakeDINO(),
            from_config=lambda *args, **kwargs: _FakeDINO(),
        ),
        AutoConfig=types.SimpleNamespace(from_pretrained=lambda *args, **kwargs: object()),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    model = DualStreamPolicy(
        feature_dim=32,
        hidden_dim=48,
        action_horizon=1,
        scene_pool_size=(3, 5),
        use_previous_action=False,
        scene_encoder_kind="dinov3_convnext_tiny",
    )
    scene = torch.rand(2, 3, 3, 64, 96)
    minimap = torch.rand(2, 3, 3, 32, 32)
    previous = torch.zeros(2, 3, 4)
    outputs, hidden = model(scene, minimap, previous)
    assert outputs["steer_logits"].shape == (2, 1, 3)
    assert outputs["pedal_logits"].shape == (2, 1, 2)
    assert hidden.shape == (1, 2, 48)
    assert not model.scene_encoder.backbone.training


def test_foundation_config_is_causal_and_frozen() -> None:
    path = Path("configs/experiments/v9_dinov3_foundation.yaml")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config["model"]["scene_encoder_kind"] == "dinov3_convnext_tiny"
    assert config["model"]["scene_encoder_frozen"] is True
    assert config["model"]["use_previous_action"] is False
    assert config["data"]["clip_length"] == 10
