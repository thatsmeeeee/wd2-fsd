"""Manifest-backed temporal dataset. Invalid frames are excluded by default."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def crop_minimap(image: Image.Image, box: tuple[float, float, float, float]) -> Image.Image:
    width, height = image.size
    left, top, right, bottom = box
    return image.crop((int(left * width), int(top * height), int(right * width), int(bottom * height)))


def image_tensor(image: Image.Image, size: tuple[int, int]) -> Tensor:
    image = image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    values = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    return values.view(size[1], size[0], 3).permute(2, 0, 1).float().div_(255.0)


def action_target(row: dict[str, Any], mode: str = "event") -> dict[str, int]:
    """Combine held state with a short future key-down pulse.

    A/D/S taps can begin and end between visual samples. The manifest stores
    these edges in ``action_pulse_next_window``; making them targets prevents
    turning/braking demonstrations from disappearing into the neutral class.
    """
    if mode not in {"event", "held"}:
        raise ValueError(f"unknown target mode: {mode}")
    action = dict(row["action"])
    if mode == "held":
        if action["brake_reverse"]:
            action["throttle"] = 0
        return action
    pulse = row.get("action_pulse_next_window", {})
    left, right = bool(pulse.get("A", False)), bool(pulse.get("D", False))
    if left != right:
        action["steer"] = -1 if left else 1
    action["throttle"] = int(bool(action["throttle"]) or bool(pulse.get("W", False)))
    action["brake_reverse"] = int(bool(action["brake_reverse"]) or bool(pulse.get("S", False)))
    # Match the eventual ActionGate: a braking target is never simultaneously
    # a throttle target, even when a human overlapped keys during a transition.
    if action["brake_reverse"]:
        action["throttle"] = 0
    return action


class DrivingClipDataset(Dataset[dict[str, Tensor]]):
    def __init__(
        self,
        manifest: Path,
        *,
        clip_length: int = 12,
        stride: int = 1,
        image_size: tuple[int, int] = (384, 216),
        minimap_box: tuple[float, float, float, float] = (0.0, 0.67, 0.16, 1.0),
        valid_only: bool = True,
        target_mode: str = "event",
        history_dropout_prob: float = 0.0,
        target_index: int = -1,
        target_horizon: int = 1,
    ) -> None:
        rows = read_jsonl(manifest)
        self.rows = [row for row in rows if row.get("valid", True) or not valid_only]
        self.clip_length = clip_length
        self.stride = max(stride, 1)
        self.image_size = image_size
        self.minimap_box = minimap_box
        self.target_mode = target_mode
        self.history_dropout_prob = history_dropout_prob
        self.target_index = target_index
        self.target_horizon = int(target_horizon)
        if self.target_horizon < 1:
            raise ValueError("target_horizon must be at least one")
        self.clips, self.future_targets = self._build_clips()
        self.sample_weights = [
            1.0
            + 4.0 * (action_target(self.target_row(clip), self.target_mode)["steer"] != 0)
            + 3.0 * bool(action_target(self.target_row(clip), self.target_mode)["brake_reverse"])
            for clip in self.clips
        ]

    def _build_clips(self) -> tuple[list[list[dict[str, Any]]], list[list[dict[str, Any]]]]:
        by_session: dict[str, list[dict[str, Any]]] = {}
        for row in self.rows:
            by_session.setdefault(row["session_id"], []).append(row)
        clips: list[list[dict[str, Any]]] = []
        future_targets: list[list[dict[str, Any]]] = []
        for rows in by_session.values():
            rows.sort(key=lambda row: row["frame_receipt_ts_ns"])
            first_end = (self.clip_length - 1) * self.stride
            for end in range(first_end, len(rows), self.stride):
                clip = rows[end - first_end : end + 1 : self.stride]
                if all(b["frame_id"] == a["frame_id"] + self.stride for a, b in zip(clip, clip[1:])):
                    target_offset = self.target_index if self.target_index >= 0 else len(clip) - 1
                    first_target = end - first_end + target_offset
                    last_target = first_target + self.target_horizon - 1
                    if last_target >= len(rows):
                        continue
                    targets = rows[first_target : last_target + 1]
                    if all(b["frame_id"] == a["frame_id"] + 1 for a, b in zip(targets, targets[1:])):
                        clips.append(clip)
                        future_targets.append(targets)
        return clips, future_targets

    def __len__(self) -> int:
        return len(self.clips)

    def target_row(self, clip: list[dict[str, Any]]) -> dict[str, Any]:
        """Return the labelled observation inside a temporal input clip.

        The causal default is the final observation. Offline future-frame
        oracles use an earlier target index, making later frames explicit,
        non-deployable lookahead rather than silently changing the label.
        """
        try:
            return clip[self.target_index]
        except IndexError as error:
            raise ValueError(
                f"target_index={self.target_index} is outside clip length {len(clip)}"
            ) from error

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        clip = self.clips[index]
        scene_frames, map_frames, actions = [], [], []
        prior_action = [0.0, 0.0, 0.0, 0.0]
        for row in clip:
            # Explicitly close every JPEG before processing the next temporal
            # frame. Long visual runs otherwise accumulate decoder resources.
            with Image.open(row["absolute_file"]) as image:
                scene_frames.append(image_tensor(image, self.image_size))
                map_frames.append(image_tensor(crop_minimap(image, self.minimap_box), (192, 192)))
            action = action_target(row, self.target_mode)
            # Causal input only: never provide the label being predicted for the
            # current image. This also makes the zero-offset pilot baseline honest.
            actions.append(prior_action)
            prior_action = [
                float(action["throttle"]),
                float(action["steer"] < 0),
                float(action["steer"] > 0),
                float(action["brake_reverse"]),
            ]
        targets = [action_target(row, self.target_mode) for row in self.future_targets[index]]
        previous = torch.tensor(actions, dtype=torch.float32)
        if self.history_dropout_prob and torch.rand(()) < self.history_dropout_prob:
            previous.zero_()
        result = {
            "scene": torch.stack(scene_frames),
            "minimap": torch.stack(map_frames),
            "previous_action": previous,
            "target_steer": torch.tensor([target["steer"] + 1 for target in targets], dtype=torch.long),
            "target_pedals": torch.tensor(
                [[target["throttle"], target["brake_reverse"]] for target in targets], dtype=torch.float32
            ),
        }
        if self.target_horizon == 1:
            result["target_steer"] = result["target_steer"][0]
            result["target_pedals"] = result["target_pedals"][0]
        return result


class ActionHistoryClipDataset(DrivingClipDataset):
    """Temporal action-only dataset used by the required history baseline.

    It shares clip construction and target semantics with the visual dataset
    but never decodes image files, making the baseline cheap to train.
    """

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        clip = self.clips[index]
        actions = []
        prior_action = [0.0, 0.0, 0.0, 0.0]
        for row in clip:
            action = action_target(row, self.target_mode)
            actions.append(prior_action)
            prior_action = [
                float(action["throttle"]),
                float(action["steer"] < 0),
                float(action["steer"] > 0),
                float(action["brake_reverse"]),
            ]
        targets = [action_target(row, self.target_mode) for row in self.future_targets[index]]
        result = {
            "previous_action": torch.tensor(actions, dtype=torch.float32),
            "target_steer": torch.tensor([target["steer"] + 1 for target in targets], dtype=torch.long),
            "target_pedals": torch.tensor(
                [[target["throttle"], target["brake_reverse"]] for target in targets], dtype=torch.float32
            ),
        }
        if self.target_horizon == 1:
            result["target_steer"] = result["target_steer"][0]
            result["target_pedals"] = result["target_pedals"][0]
        return result
