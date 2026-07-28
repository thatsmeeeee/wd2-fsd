#!/usr/bin/env python3
"""Generate offline-only Depth Anything and RAFT targets from a manifest.

The emitted .npz files are teacher derivatives, never live model inputs. This
script deliberately works one frame/pair at a time to keep Apple Silicon memory
bounded and make every sidecar traceable to a source frame.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

from wd2_controller.data import image_tensor, read_jsonl
from wd2_controller.train import choose_device


DEPTH_GRID = (12, 21)
FLOW_SIZE = (384, 216)


def save_index(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def rows_by_session(manifest: Path, limit: int | None) -> dict[str, list[dict]]:
    rows = read_jsonl(manifest)
    if limit is not None:
        rows = rows[:limit]
    sessions: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        sessions[row["session_id"]].append(row)
    for values in sessions.values():
        values.sort(key=lambda row: row["frame_receipt_ts_ns"])
    return sessions


def relative_depth_grid(depth: torch.Tensor) -> np.ndarray:
    grid = functional.interpolate(depth[None, None], size=DEPTH_GRID, mode="bilinear", align_corners=False)[0, 0]
    values = grid.float().cpu().numpy()
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return ((values - median) / max(mad, 1e-6)).astype(np.float16)


def build_depth(rows: list[dict], output: Path, model_root: Path, device: torch.device) -> list[dict[str, object]]:
    try:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    except ImportError as error:
        raise SystemExit("Depth sidecars require `pip install -e '.[foundation]'`") from error
    source = model_root / "depth-anything-v2-small"
    processor = AutoImageProcessor.from_pretrained(source, local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(source, local_files_only=True).to(device).eval()
    records: list[dict[str, object]] = []
    for row in rows:
        target = output / "depth" / row["session_id"] / f"{int(row['frame_id']):06d}.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(row["absolute_file"]) as image, torch.inference_mode():
            inputs = processor(images=image.convert("RGB"), return_tensors="pt").to(device)
            prediction = model(**inputs).predicted_depth[0]
        grid = relative_depth_grid(prediction)
        np.savez_compressed(target, relative_depth=grid)
        records.append(
            {
                "kind": "depth_anything_v2_small",
                "session_id": row["session_id"],
                "frame_id": row["frame_id"],
                "source_file": row["absolute_file"],
                "sidecar": str(target),
                "shape": list(grid.shape),
                "normalization": "per-frame median/MAD",
            }
        )
    return records


def flow_summary(flow: torch.Tensor) -> np.ndarray:
    """Return robust road-ROI motion features without treating flow as speed."""
    _, height, width = flow.shape
    road = flow[:, int(height * 0.50) : int(height * 0.92), int(width * 0.18) : int(width * 0.82)]
    left, right = torch.chunk(road, 2, dim=2)
    magnitude = torch.linalg.vector_norm(road, dim=0)
    values = torch.stack(
        (
            road[0].median(),
            road[1].median(),
            left[0].median() - right[0].median(),
            magnitude.median(),
            torch.quantile(magnitude, 0.90),
            road[1].abs().mean(),
        )
    )
    return values.float().cpu().numpy().astype(np.float16)


def raft_image(row: dict) -> torch.Tensor:
    with Image.open(row["absolute_file"]) as image:
        return image_tensor(image, FLOW_SIZE)


def build_raft(sessions: dict[str, list[dict]], output: Path, model_root: Path, device: torch.device) -> list[dict[str, object]]:
    checkpoint = model_root / "raft-small" / "raft_small_C_T_V2-01064c6d.pth"
    if not checkpoint.exists():
        raise SystemExit(f"missing RAFT checkpoint: {checkpoint}")
    model = raft_small(weights=None).to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    transform = Raft_Small_Weights.DEFAULT.transforms()
    records: list[dict[str, object]] = []
    for session_id, rows in sessions.items():
        previous: torch.Tensor | None = None
        for index, row in enumerate(rows):
            current = raft_image(row)
            target = output / "raft" / session_id / f"{int(row['frame_id']):06d}.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            if previous is None:
                summary = np.zeros(6, dtype=np.float16)
                source_frame_id: int | None = None
            else:
                first, second = transform(previous.unsqueeze(0), current.unsqueeze(0))
                with torch.inference_mode():
                    flow = model(first.to(device), second.to(device))[-1][0]
                summary = flow_summary(flow)
                source_frame_id = int(rows[index - 1]["frame_id"])
            np.savez_compressed(target, motion=summary)
            records.append(
                {
                    "kind": "raft_small_road_roi_summary",
                    "session_id": session_id,
                    "frame_id": row["frame_id"],
                    "previous_frame_id": source_frame_id,
                    "source_file": row["absolute_file"],
                    "sidecar": str(target),
                    "shape": [6],
                    "features": ["median_x", "median_y", "left_right_x", "median_magnitude", "p90_magnitude", "mean_abs_y"],
                }
            )
            previous = current
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=Path("artifacts/pretrained/foundation"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--models", nargs="+", choices=("depth", "raft"), default=("depth", "raft"))
    parser.add_argument("--limit", type=int, help="bounded smoke/audit subset")
    args = parser.parse_args()

    sessions = rows_by_session(args.manifest, args.limit)
    flat_rows = [row for rows in sessions.values() for row in rows]
    device = choose_device(args.device)
    index: list[dict[str, object]] = []
    if "depth" in args.models:
        index.extend(build_depth(flat_rows, args.output, args.model_root, device))
    if "raft" in args.models:
        index.extend(build_raft(sessions, args.output, args.model_root, device))
    save_index(args.output / "teacher_index.jsonl", index)
    print(json.dumps({"rows": len(index), "output": str(args.output), "device": str(device)}))


if __name__ == "__main__":
    main()
