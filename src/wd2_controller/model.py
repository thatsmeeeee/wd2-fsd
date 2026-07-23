"""Small dual-stream temporal policy suitable for Apple Silicon prototyping."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class DepthwiseBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, stride, 1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class ImageEncoder(nn.Module):
    def __init__(
        self,
        out_dim: int,
        base_channels: int = 24,
        pool_size: tuple[int, int] | list[int] = (1, 1),
    ) -> None:
        super().__init__()
        pool_height, pool_width = (int(value) for value in pool_size)
        if pool_height < 1 or pool_width < 1:
            raise ValueError("pool_size dimensions must be positive")
        channels = [base_channels, 40, 64, 96, 160]
        layers: list[nn.Module] = [
            nn.Conv2d(3, channels[0], 3, 2, 1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.SiLU(),
        ]
        for in_ch, out_ch in zip(channels, channels[1:]):
            layers.append(DepthwiseBlock(in_ch, out_ch, stride=2))
        layers.extend([
            nn.AdaptiveAvgPool2d((pool_height, pool_width)),
            nn.Flatten(),
            nn.Linear(channels[-1] * pool_height * pool_width, out_dim),
            nn.SiLU(),
        ])
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class DualStreamPolicy(nn.Module):
    """Scene + minimap encoders, recurrent state, and multi-task policy heads.

    Inputs have shape [batch, time, channels, height, width]. The model is
    intentionally small enough to train on the 24 GB unified-memory target.
    """

    def __init__(
        self,
        feature_dim: int = 256,
        hidden_dim: int = 512,
        gru_layers: int = 1,
        action_horizon: int = 10,
        action_input_dim: int = 4,
        pedal_dim: int = 2,
        scene_pool_size: tuple[int, int] | list[int] = (1, 1),
        map_pool_size: tuple[int, int] | list[int] = (1, 1),
        use_minimap: bool = True,
        use_previous_action: bool = True,
    ) -> None:
        super().__init__()
        self.action_horizon = action_horizon
        self.action_input_dim = action_input_dim
        self.pedal_dim = pedal_dim
        self.use_minimap = use_minimap
        self.use_previous_action = use_previous_action
        self.scene_encoder = ImageEncoder(feature_dim, base_channels=24, pool_size=scene_pool_size)
        self.map_encoder = (
            ImageEncoder(feature_dim // 2, base_channels=16, pool_size=map_pool_size)
            if use_minimap
            else None
        )
        fused_dim = feature_dim
        if use_minimap:
            fused_dim += feature_dim // 2
        if use_previous_action:
            fused_dim += action_input_dim
        self.fusion = nn.Sequential(nn.Linear(fused_dim, hidden_dim), nn.SiLU(), nn.Dropout(0.1))
        self.gru = nn.GRU(hidden_dim, hidden_dim, gru_layers, batch_first=True)
        self.steer_head = nn.Linear(hidden_dim, action_horizon * 3)
        self.pedal_head = nn.Linear(hidden_dim, action_horizon * pedal_dim)  # throttle, brake
        self.motion_head = nn.Linear(hidden_dim, 6)  # 4 speed bins + acceleration + yaw proxy
        self.path_head = nn.Linear(hidden_dim, 12)  # six future x/y points in normalized map space
        self.risk_head = nn.Linear(hidden_dim, 2)  # stuck/collision and confidence logit

    def forward(
        self,
        scene: Tensor,
        minimap: Tensor,
        previous_action: Tensor,
        hidden: Tensor | None = None,
    ) -> tuple[dict[str, Tensor], Tensor]:
        batch, steps = scene.shape[:2]
        scene_features = self.scene_encoder(scene.flatten(0, 1)).view(batch, steps, -1)
        features = [scene_features]
        if self.map_encoder is not None:
            features.append(self.map_encoder(minimap.flatten(0, 1)).view(batch, steps, -1))
        if self.use_previous_action:
            features.append(previous_action)
        x = torch.cat(features, dim=-1)
        x = self.fusion(x)
        recurrent, hidden = self.gru(x, hidden)
        state = recurrent[:, -1]
        outputs = {
            "steer_logits": self.steer_head(state).view(batch, self.action_horizon, 3),
            "pedal_logits": self.pedal_head(state).view(batch, self.action_horizon, self.pedal_dim),
            "motion": self.motion_head(state),
            "path": self.path_head(state).view(batch, 6, 2),
            "risk": self.risk_head(state),
        }
        return outputs, hidden


GUARD_CLASSES = ("driving", "menu_pause", "loading_cutscene", "on_foot", "frozen_stream", "unknown")


class GuardNet(nn.Module):
    """Independent screen-state classifier for fail-closed control decisions.

    It is kept separate from the policy so that a policy failure cannot silently
    declare its own input safe. Training labels will come from a small manually
    tagged guard dataset plus hard negatives discovered during recording.
    """

    def __init__(self, feature_dim: int = 192, classes: int = len(GUARD_CLASSES)) -> None:
        super().__init__()
        self.encoder = ImageEncoder(feature_dim, base_channels=16)
        self.classifier = nn.Linear(feature_dim, classes)

    def forward(self, frame: Tensor) -> Tensor:
        return self.classifier(self.encoder(frame))
