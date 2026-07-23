"""Checkpoint/runtime configuration contract for policy inference."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import torch

from .model import DualStreamPolicy


_RUNTIME_DATA_KEYS = (
    "image_width",
    "image_height",
    "minimap_box",
    "clip_length",
    "target_mode",
    "target_index",
    "target_horizon",
)


def _canonical(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return tuple(_canonical(item) for item in value)
    if isinstance(value, dict):
        return {key: _canonical(item) for key, item in value.items()}
    return value


def resolve_runtime_config(
    checkpoint_config: dict[str, Any], supplied_config: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Resolve runtime settings while keeping model/data contract in the checkpoint.

    A supplied YAML may configure execution-only values such as device, batch
    size, and worker count. Model parameters and preprocessing values are
    validated against the checkpoint and never silently overridden.
    """
    if not checkpoint_config or "model" not in checkpoint_config or "data" not in checkpoint_config:
        raise ValueError("checkpoint does not contain a complete model/data config")
    if supplied_config is None:
        return deepcopy(checkpoint_config)

    supplied_model = supplied_config.get("model")
    if supplied_model is not None and _canonical(supplied_model) != _canonical(checkpoint_config["model"]):
        raise ValueError("runtime config model does not match checkpoint model config")

    checkpoint_data = checkpoint_config["data"]
    supplied_data = supplied_config.get("data", {})
    for key in _RUNTIME_DATA_KEYS:
        if key not in supplied_data or key not in checkpoint_data:
            continue
        expected = checkpoint_data[key]
        actual = supplied_data[key]
        if key == "target_mode":
            expected = expected or "event"
            actual = actual or "event"
        if _canonical(actual) != _canonical(expected):
            raise ValueError(
                f"runtime config data.{key}={actual!r} does not match "
                f"checkpoint value {expected!r}"
            )

    resolved = deepcopy(checkpoint_config)
    resolved["train"] = {**deepcopy(checkpoint_config.get("train", {})), **supplied_config.get("train", {})}
    return resolved


def read_policy_checkpoint(path: Path) -> dict[str, Any]:
    """Read a trusted local checkpoint without selecting a runtime device."""
    return torch.load(path, map_location="cpu", weights_only=False)


def build_policy_checkpoint(
    checkpoint: dict[str, Any], device: torch.device, supplied_config: dict[str, Any] | None = None
) -> tuple[DualStreamPolicy, dict[str, Any]]:
    """Build a policy after validating the optional external runtime config."""
    config = resolve_runtime_config(checkpoint.get("config", {}), supplied_config)
    model = DualStreamPolicy(**config["model"]).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    return model, config


def load_policy_checkpoint(
    path: Path, device: torch.device, supplied_config: dict[str, Any] | None = None
) -> tuple[DualStreamPolicy, dict[str, Any], dict[str, Any]]:
    """Read and build a policy after validating the optional runtime config."""
    checkpoint = read_policy_checkpoint(path)
    model, config = build_policy_checkpoint(checkpoint, device, supplied_config)
    return model, config, checkpoint
