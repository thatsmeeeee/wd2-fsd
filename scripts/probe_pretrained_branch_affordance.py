#!/usr/bin/env python3
"""Group-clean frozen screen probe for currently visible road branches."""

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

from wd2_controller.data import read_jsonl
from wd2_controller.minimap_route import MINIMAP_BOX
from wd2_controller.train import choose_device


LABELS = ("follow_current", "left_branch", "right_branch")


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
            (int(left * width), int(top * height), int(right * width), int(bottom * height)), fill="black"
        )
        image = image.resize((224, 224), Image.Resampling.BILINEAR)
        values = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        tensor = values.view(224, 224, 3).permute(2, 0, 1).float().div_(255.0)
        return (tensor - self.mean) / self.std


def join_examples(labels_paths: list[Path], manifests: list[Path]) -> tuple[list[dict], collections.Counter]:
    manifest_rows = {}
    for manifest in manifests:
        for row in read_jsonl(manifest):
            if row.get("valid", True):
                case_id = f"{row['session_id']}:{row['frame_id']}"
                if case_id in manifest_rows:
                    raise ValueError(f"duplicate manifest case: {case_id}")
                manifest_rows[case_id] = row
    seen, examples, excluded = set(), [], collections.Counter()
    for labels_path in labels_paths:
        for row in read_jsonl(labels_path):
            case_id = row["case_id"]
            if case_id in seen:
                raise ValueError(f"duplicate human label case: {case_id}")
            seen.add(case_id)
            label = row["human_branch_affordance"]
            if label not in LABELS:
                excluded[label] += 1
                continue
            examples.append(
                {
                    "route_id": row["route_id"],
                    "label": LABELS.index(label),
                    "absolute_file": manifest_rows[case_id]["absolute_file"],
                }
            )
    return examples, excluded


def screen_embeddings(examples: list[dict], device: torch.device, batch_size: int) -> np.ndarray:
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Identity()
    model = model.to(device).eval()
    loader = DataLoader(MaskedScreenDataset(examples), batch_size=batch_size, shuffle=False, num_workers=0)
    chunks = []
    with torch.no_grad():
        for batch in loader:
            chunks.append(model(batch.to(device)).cpu().numpy())
    return np.concatenate(chunks)


def fit_probe(features: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean, scale = features.mean(axis=0), features.std(axis=0).clip(min=1e-6)
    normalized = (features - mean) / scale
    class_count = len(LABELS)
    class_weights = len(labels) / (class_count * np.maximum(np.bincount(labels, minlength=class_count), 1))
    weights, bias = np.zeros((features.shape[1], class_count)), np.zeros(class_count)
    targets = np.eye(class_count)[labels]
    for _ in range(2000):
        logits = normalized @ weights + bias
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        residual = (probabilities - targets) * class_weights[labels, None]
        weights -= 0.04 * (normalized.T @ residual / len(labels) + 1e-3 * weights)
        bias -= 0.04 * residual.mean(axis=0)
    return weights, bias, mean, scale


def predict(features: np.ndarray, parameters: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    weights, bias, mean, scale = parameters
    logits = (features - mean) / scale @ weights + bias
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def metric(truth: np.ndarray, prediction: np.ndarray, label: int) -> dict[str, float]:
    tp = int(np.sum((truth == label) & (prediction == label)))
    fp = int(np.sum((truth != label) & (prediction == label)))
    fn = int(np.sum((truth == label) & (prediction != label)))
    precision = 0.0 if tp + fp == 0 else tp / (tp + fp)
    recall = 0.0 if tp + fn == 0 else tp / (tp + fn)
    return {"precision": precision, "recall": recall, "f1": 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)}


def score(truth: np.ndarray, probabilities: np.ndarray) -> dict[str, object]:
    prediction = probabilities.argmax(axis=1)
    per_class = {name: metric(truth, prediction, index) for index, name in enumerate(LABELS)}
    thresholds = {}
    for threshold in (0.50, 0.65, 0.80, 0.90):
        thresholds[str(threshold)] = {}
        for index, name in enumerate(LABELS[1:], start=1):
            accepted = probabilities[:, index] >= threshold
            correct = (truth == index) & accepted
            thresholds[str(threshold)][name] = {
                "accepted": int(accepted.sum()),
                "precision": 0.0 if not accepted.any() else float(correct.sum() / accepted.sum()),
                "recall": float(correct.sum() / max(1, (truth == index).sum())),
            }
    return {
        "examples": int(len(truth)),
        "accuracy": float(np.mean(truth == prediction)),
        "macro_f1": float(np.mean([result["f1"] for result in per_class.values()])),
        "per_class": per_class,
        "branch_thresholds": thresholds,
        "confusion_rows_true_cols_pred": [
            [int(np.sum((truth == actual) & (prediction == predicted))) for predicted in range(len(LABELS))]
            for actual in range(len(LABELS))
        ],
    }


def grouped_probe(features: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> dict[str, object]:
    probabilities = np.zeros((len(labels), len(LABELS)), dtype=np.float64)
    by_route = {}
    for route_id in sorted(set(groups)):
        test = groups == route_id
        probabilities[test] = predict(features[test], fit_probe(features[~test], labels[~test]))
        by_route[route_id] = score(labels[test], probabilities[test])
    return {"leave_one_route_group_out": score(labels, probabilities), "by_held_out_route": by_route}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, action="append", required=True)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    examples, excluded = join_examples(args.labels, args.manifest)
    device = choose_device(args.device)
    embeddings = screen_embeddings(examples, device, args.batch_size)
    labels = np.asarray([row["label"] for row in examples])
    groups = np.asarray([row["route_id"] for row in examples])
    result = {
        "status": "train_only_frozen_imagenet_screen_branch_affordance_probe",
        "encoder": "ImageNet-pretrained ResNet-18, frozen and external to WD2 route data",
        "input_contract": "Current screen only; minimap rectangle blacked out; no actions or future frames.",
        "labels": list(LABELS),
        "label_distribution": dict(collections.Counter(LABELS[row["label"]] for row in examples)),
        "excluded_rare_or_ambiguous_states": dict(excluded),
        "grouping": "leave-one-route_id-out over development-train",
        "device": str(device),
        "probe": grouped_probe(embeddings, labels, groups),
        "promotion_rule": "No controller use unless both branch classes have strong held-out precision at a conservative threshold; vision remains a confirmation signal, never an unconditional steering command.",
        "development_validation_read": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
