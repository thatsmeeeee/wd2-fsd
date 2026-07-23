#!/usr/bin/env python3
"""Compare masked-screen vision with vision plus current minimap ridge features.

This is a train-only representation probe. It uses direct high-level route-hint
labels, never A/D events, action history, or future frames. Screen-only inputs
have the minimap rectangle blacked out so the comparison cannot read the route
from HUD pixels accidentally.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.utils.data import DataLoader, Dataset

from audit_minimap_ridge_human_geometry import feature_vector
from wd2_controller.data import image_tensor, read_jsonl
from wd2_controller.minimap_route import MINIMAP_BOX
from wd2_controller.model import ImageEncoder
from wd2_controller.train import choose_device


CORE_LABELS = ("arrived", "keep_road", "seek_left", "seek_right")
IMAGE_SIZE = (256, 144)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def join_examples(labels_paths: list[Path], features_path: Path, manifest: Path) -> list[dict]:
    features = {
        f"{row['session_id']}:{row['frame_id']}": row for row in read_jsonl(features_path)
    }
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
                    "case_id": case_id,
                    "route_id": label["route_id"],
                    "label": CORE_LABELS.index(label["human_route_hint"]),
                    "absolute_file": manifest_rows[case_id]["absolute_file"],
                    "ridge": feature_vector(features[case_id], "top1_geometry"),
                }
            )
    return examples


class RouteHintDataset(Dataset):
    def __init__(self, examples: list[dict]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.examples[index]
        with Image.open(row["absolute_file"]) as source:
            image = source.convert("RGB")
        draw = ImageDraw.Draw(image)
        width, height = image.size
        left, top, right, bottom = MINIMAP_BOX
        draw.rectangle(
            (int(left * width), int(top * height), int(right * width), int(bottom * height)),
            fill="black",
        )
        return {
            "scene": image_tensor(image, IMAGE_SIZE),
            "ridge": torch.tensor(row["ridge"], dtype=torch.float32),
            "label": torch.tensor(row["label"], dtype=torch.long),
        }


class RouteHintProbe(nn.Module):
    def __init__(self, ridge_dim: int, *, use_ridge: bool) -> None:
        super().__init__()
        self.use_ridge = use_ridge
        self.scene_encoder = ImageEncoder(96, base_channels=16)
        if use_ridge:
            self.ridge_encoder = nn.Sequential(
                nn.Linear(ridge_dim, 64), nn.SiLU(), nn.Dropout(0.10)
            )
            classifier_input = 160
        else:
            self.ridge_encoder = None
            classifier_input = 96
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input, 96), nn.SiLU(), nn.Dropout(0.15), nn.Linear(96, len(CORE_LABELS))
        )

    def forward(self, scene: torch.Tensor, ridge: torch.Tensor) -> torch.Tensor:
        features = [self.scene_encoder(scene)]
        if self.ridge_encoder is not None:
            features.append(self.ridge_encoder(ridge))
        return self.classifier(torch.cat(features, dim=1))


def per_class_f1(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    result = {}
    for label, name in enumerate(CORE_LABELS):
        tp = np.sum((truth == label) & (prediction == label))
        fp = np.sum((truth != label) & (prediction == label))
        fn = np.sum((truth == label) & (prediction != label))
        result[name] = 0.0 if not 2 * tp + fp + fn else float(2 * tp / (2 * tp + fp + fn))
    return result


def score(truth: np.ndarray, probabilities: np.ndarray) -> dict[str, object]:
    prediction = probabilities.argmax(axis=1)
    per_class = per_class_f1(truth, prediction)
    return {
        "examples": int(len(truth)),
        "accuracy": float(np.mean(truth == prediction)),
        "macro_f1": float(np.mean(list(per_class.values()))),
        "per_class_f1": per_class,
        "confusion_rows_true_cols_pred": [
            [
                int(np.sum((truth == actual) & (prediction == predicted)))
                for predicted in range(len(CORE_LABELS))
            ]
            for actual in range(len(CORE_LABELS))
        ],
    }


def train_fold(
    train_examples: list[dict], test_examples: list[dict], *, use_ridge: bool, seed: int, device: torch.device,
    epochs: int, batch_size: int,
) -> np.ndarray:
    seed_everything(seed)
    train_dataset, test_dataset = RouteHintDataset(train_examples), RouteHintDataset(test_examples)
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    counts = np.bincount([row["label"] for row in train_examples], minlength=len(CORE_LABELS))
    weights = len(train_examples) / (len(CORE_LABELS) * np.maximum(counts, 1))
    model = RouteHintProbe(len(train_examples[0]["ridge"]), use_ridge=use_ridge).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    for _ in range(epochs):
        model.train()
        for batch in loader:
            logits = model(batch["scene"].to(device), batch["ridge"].to(device))
            loss = loss_fn(logits, batch["label"].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    probabilities = []
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            logits = model(batch["scene"].to(device), batch["ridge"].to(device))
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probabilities)


def grouped_probe(
    examples: list[dict], *, use_ridge: bool, seed: int, device: torch.device, epochs: int, batch_size: int
) -> dict[str, object]:
    groups = sorted({row["route_id"] for row in examples})
    probabilities = np.zeros((len(examples), len(CORE_LABELS)), dtype=np.float64)
    truth = np.asarray([row["label"] for row in examples])
    group_values = np.asarray([row["route_id"] for row in examples])
    by_route = {}
    for fold, route in enumerate(groups):
        test = group_values == route
        test_examples = [row for row, selected in zip(examples, test) if selected]
        train_examples = [row for row, selected in zip(examples, test) if not selected]
        probabilities[test] = train_fold(
            train_examples,
            test_examples,
            use_ridge=use_ridge,
            seed=seed + fold,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
        )
        by_route[route] = score(truth[test], probabilities[test])
    return {"leave_one_route_group_out": score(truth, probabilities), "by_held_out_route": by_route}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, action="append", required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    examples = join_examples(args.labels, args.features, args.manifest)
    device = choose_device(args.device)
    result = {
        "status": "train_only_vision_first_route_hint_representation_probe",
        "target_contract": "Direct human route hints; no actions, action history, or future frames.",
        "screen_only_contract": "Full current screen with minimap rectangle blacked out.",
        "fusion_contract": "Same masked current screen plus current top-1 minimap ridge feature.",
        "grouping": "leave-one-route_id-out over development-train",
        "device": str(device),
        "seed": args.seed,
        "epochs_fixed_before_evaluation": args.epochs,
        "label_distribution": dict(collections.Counter(CORE_LABELS[row["label"]] for row in examples)),
        "excluded_rare_states": {"turnaround": 30, "uncertain": 2},
        "probes": {
            "screen_only": grouped_probe(
                examples, use_ridge=False, seed=args.seed, device=device, epochs=args.epochs, batch_size=args.batch_size
            ),
            "screen_plus_ridge": grouped_probe(
                examples, use_ridge=True, seed=args.seed, device=device, epochs=args.epochs, batch_size=args.batch_size
            ),
        },
        "promotion_rule": (
            "Screen-plus-ridge must improve route-balanced branch-label performance, especially seek_right, "
            "before it is considered as a route-conditioned visual branch selector."
        ),
        "development_validation_read": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
