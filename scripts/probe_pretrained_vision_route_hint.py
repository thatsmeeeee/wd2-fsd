#!/usr/bin/env python3
"""Group-clean frozen ImageNet screen features for the vision-first route-hint probe."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

from audit_minimap_ridge_human_geometry import feature_vector, fit_linear_probe, predict_probabilities
from probe_vision_route_hint import CORE_LABELS, score
from wd2_controller.data import read_jsonl
from wd2_controller.minimap_route import MINIMAP_BOX
from wd2_controller.train import choose_device


class MaskedScreenDataset(Dataset):
    def __init__(self, examples: list[dict]) -> None:
        self.examples = examples
        self.mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
        self.std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.examples[index]["absolute_file"]) as source:
            image = source.convert("RGB")
        draw = ImageDraw.Draw(image)
        width, height = image.size
        left, top, right, bottom = MINIMAP_BOX
        draw.rectangle(
            (int(left * width), int(top * height), int(right * width), int(bottom * height)),
            fill="black",
        )
        image = image.resize((224, 224), Image.Resampling.BILINEAR)
        values = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        tensor = values.view(224, 224, 3).permute(2, 0, 1).float().div_(255.0)
        return (tensor - self.mean) / self.std


def join_examples(labels_paths: list[Path], features_path: Path, manifest: Path) -> list[dict]:
    features = {f"{row['session_id']}:{row['frame_id']}": row for row in read_jsonl(features_path)}
    manifest_rows = {
        f"{row['session_id']}:{row['frame_id']}": row
        for row in read_jsonl(manifest)
        if row.get("valid", True)
    }
    seen, examples = set(), []
    for labels_path in labels_paths:
        for label in read_jsonl(labels_path):
            case_id = label["case_id"]
            if case_id in seen:
                raise ValueError(f"duplicate human label case: {case_id}")
            seen.add(case_id)
            if label["human_route_hint"] not in CORE_LABELS:
                continue
            examples.append(
                {
                    "route_id": label["route_id"],
                    "label": CORE_LABELS.index(label["human_route_hint"]),
                    "absolute_file": manifest_rows[case_id]["absolute_file"],
                    "ridge": feature_vector(features[case_id], "top1_geometry"),
                }
            )
    return examples


def screen_embeddings(examples: list[dict], device: torch.device, batch_size: int) -> np.ndarray:
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.fc = nn.Identity()
    model = model.to(device).eval()
    loader = DataLoader(MaskedScreenDataset(examples), batch_size=batch_size, shuffle=False, num_workers=0)
    chunks = []
    with torch.no_grad():
        for batch in loader:
            chunks.append(model(batch.to(device)).cpu().numpy())
    return np.concatenate(chunks)


def grouped_probe(features: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> dict[str, object]:
    probabilities = np.zeros((len(labels), len(CORE_LABELS)), dtype=np.float64)
    by_route = {}
    for route_id in sorted(set(groups)):
        test = groups == route_id
        parameters = fit_linear_probe(features[~test], labels[~test])
        probabilities[test] = predict_probabilities(features[test], parameters)
        by_route[route_id] = score(labels[test], probabilities[test])
    return {"leave_one_route_group_out": score(labels, probabilities), "by_held_out_route": by_route}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, action="append", required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    examples = join_examples(args.labels, args.features, args.manifest)
    device = choose_device(args.device)
    screen = screen_embeddings(examples, device, args.batch_size)
    ridge = np.stack([row["ridge"] for row in examples])
    labels = np.asarray([row["label"] for row in examples])
    groups = np.asarray([row["route_id"] for row in examples])
    result = {
        "status": "train_only_frozen_imagenet_vision_route_hint_probe",
        "encoder": "ImageNet-pretrained ResNet-18; frozen and external to all WD2 route data",
        "screen_only_contract": "Current full screen with minimap rectangle blacked out.",
        "fusion_contract": "Same frozen masked-screen embedding concatenated with current top-1 ridge features.",
        "grouping": "leave-one-route_id-out over development-train",
        "device": str(device),
        "label_distribution": dict(collections.Counter(CORE_LABELS[row["label"]] for row in examples)),
        "excluded_rare_states": {"turnaround": 30, "uncertain": 2},
        "probes": {
            "frozen_screen_only": grouped_probe(screen, labels, groups),
            "frozen_screen_plus_ridge": grouped_probe(np.concatenate([screen, ridge], axis=1), labels, groups),
        },
        "promotion_rule": (
            "A screen representation is useful only if fusion improves route-balanced seek_right over the "
            "minimap-only top-1 reference; otherwise retain vision for branch confirmation rather than hint classification."
        ),
        "development_validation_read": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
