#!/usr/bin/env python3
"""Causal screen-context probe for human branch-affordance labels.

The probe is deliberately a frozen-encoder diagnostic, not a controller.  It
uses only frames at or before the labelled frame, blacks out the minimap, and
evaluates leave-one-route-group-out.  The temporal variants are intentionally
small: pooling, a causal fixed-kernel convolutional feature, and the same
convolutional feature after per-example temporal shuffling.
"""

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
EXCLUDED = {"multiple_complex", "uncertain"}


def mask_screen(path: str) -> torch.Tensor:
    with Image.open(path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    left, top, right, bottom = MINIMAP_BOX
    draw.rectangle((int(left * width), int(top * height), int(right * width), int(bottom * height)), fill="black")
    image = image.resize((224, 224), Image.Resampling.BILINEAR)
    values = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    tensor = values.view(224, 224, 3).permute(2, 0, 1).float().div_(255.0)
    mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    return (tensor - mean) / std


class FrameDataset(Dataset[torch.Tensor]):
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> torch.Tensor:
        return mask_screen(self.rows[index]["absolute_file"])


def audit_labels(label_paths: list[Path], manifests: list[Path]) -> tuple[list[dict], dict[str, object]]:
    manifest_rows = {}
    for manifest in manifests:
        for row in read_jsonl(manifest):
            key = f"{row['session_id']}:{row['frame_id']}"
            if key in manifest_rows:
                raise ValueError(f"duplicate manifest case: {key}")
            manifest_rows[key] = row
    cases, seen = [], set()
    contract_errors, route_mismatches, missing_manifest = [], [], []
    for path in label_paths:
        for label in read_jsonl(path):
            case_id = label["case_id"]
            if case_id in seen:
                raise ValueError(f"duplicate human label case: {case_id}")
            seen.add(case_id)
            if label.get("label_contract") != "screen_only_branch_affordance_v1":
                contract_errors.append(case_id)
            if label.get("human_branch_affordance") in EXCLUDED:
                continue
            row = manifest_rows.get(case_id)
            if row is None:
                # Some historical cards were selected before materialization
                # dropped invalid/duplicate frames.  Keep this as an explicit
                # audit count instead of silently treating it as a negative.
                missing_manifest.append(case_id)
                continue
            if label.get("route_id") and row.get("route_id") and label.get("route_id") != row.get("route_id"):
                route_mismatches.append(case_id)
            cases.append({
                "case_id": case_id,
                "session_id": label["session_id"],
                "route_id": label.get("route_id") or row.get("route_id"),
                "frame_id": int(label["frame_id"]),
                "timestamp_ns": int(label["observation_timestamp_ns"]),
                "label": LABELS.index(label["human_branch_affordance"]),
            })
    if contract_errors or route_mismatches:
        raise ValueError(f"label contract errors={len(contract_errors)}, route mismatches={len(route_mismatches)}")
    return cases, {
        "label_contract": "screen_only_branch_affordance_v1",
        "unique_label_cases": len(seen),
        "used_cases": len(cases),
        "excluded_labels": dict(collections.Counter(
            row["human_branch_affordance"]
            for path in label_paths for row in read_jsonl(path) if row.get("human_branch_affordance") in EXCLUDED
        )),
        "label_distribution": dict(collections.Counter(LABELS[row["label"]] for row in cases)),
        "contract_errors": 0,
        "route_mismatches": 0,
        "missing_from_valid_manifests": len(missing_manifest),
        "branch_label_note": "No route branch label exists in the frame manifest; human affordance labels are the audited branch labels.",
    }


def load_embeddings(rows: list[dict], device: torch.device, batch_size: int) -> dict[str, np.ndarray]:
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Identity()
    model = model.to(device).eval()
    loader = DataLoader(FrameDataset(rows), batch_size=batch_size, shuffle=False, num_workers=0)
    result = {}
    with torch.no_grad():
        for batch, batch_rows in zip(loader, range(0, len(rows), batch_size)):
            values = model(batch.to(device)).cpu().numpy()
            for offset, value in enumerate(values):
                result[rows[batch_rows + offset]["key"]] = value.astype(np.float64)
    return result


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=1, keepdims=True)
    values = np.exp(logits)
    return values / values.sum(axis=1, keepdims=True)


def fit_linear(features: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = features.mean(axis=0)
    scale = features.std(axis=0).clip(min=1e-6)
    x = (features - mean) / scale
    classes = len(LABELS)
    weights = np.zeros((x.shape[1], classes))
    bias = np.zeros(classes)
    counts = np.maximum(np.bincount(labels, minlength=classes), 1)
    class_weight = len(labels) / (classes * counts)
    target = np.eye(classes)[labels]
    for _ in range(1400):
        probabilities = softmax(x @ weights + bias)
        residual = (probabilities - target) * class_weight[labels, None]
        weights -= 0.035 * (x.T @ residual / len(labels) + 1e-3 * weights)
        bias -= 0.035 * residual.mean(axis=0)
    return weights, bias, mean, scale


def predict(features: np.ndarray, params: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    weights, bias, mean, scale = params
    return softmax((features - mean) / scale @ weights + bias)


def f1_score(truth: np.ndarray, prediction: np.ndarray) -> tuple[float, dict[str, float]]:
    values = {}
    for index, name in enumerate(LABELS):
        tp = np.sum((truth == index) & (prediction == index))
        fp = np.sum((truth != index) & (prediction == index))
        fn = np.sum((truth == index) & (prediction != index))
        values[name] = float(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(list(values.values()))), values


def ece(truth: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    confidence = probabilities.max(axis=1)
    correctness = (probabilities.argmax(axis=1) == truth).astype(float)
    total = 0.0
    for left, right in zip(np.linspace(0, 1, bins, endpoint=False), np.linspace(0, 1, bins + 1)[1:]):
        selected = (confidence >= left) & (confidence < right if right < 1 else confidence <= right)
        if selected.any():
            total += selected.mean() * abs(correctness[selected].mean() - confidence[selected].mean())
    return float(total)


def build_sequences(cases: list[dict], manifest_rows: list[dict], embeddings: dict[str, np.ndarray], steps: int) -> tuple[np.ndarray, np.ndarray]:
    by_session = collections.defaultdict(list)
    for row in manifest_rows:
        by_session[row["session_id"]].append(row)
    sequences = []
    for case in cases:
        rows = sorted(by_session[case["session_id"]], key=lambda row: int(row["frame_id"]))
        positions = {int(row["frame_id"]): index for index, row in enumerate(rows)}
        end = positions[case["frame_id"]]
        selected = rows[max(0, end - steps + 1):end + 1]
        if len(selected) < steps:
            selected = [selected[0]] * (steps - len(selected)) + selected
        sequences.append(np.stack([embeddings[f"{row['session_id']}:{row['frame_id']}"] for row in selected]))
    return np.stack(sequences), np.asarray([case["label"] for case in cases], dtype=np.int64)


def features_for(sequences: np.ndarray, variant: str, seed: int) -> np.ndarray:
    sequence = sequences.copy()
    if variant == "temporal_shuffle":
        rng = np.random.default_rng(seed)
        for row in sequence:
            rng.shuffle(row, axis=0)
    if variant == "single_frame":
        return sequence[:, -1]
    if variant == "temporal_pool":
        return np.concatenate((sequence[:, -1], sequence.mean(axis=1), sequence.std(axis=1)), axis=1)
    # A causal, fixed-kernel TCN-style feature: first derivative and local
    # smoothing are computed only over the past sequence.
    smooth = (sequence[:, :-2] + 2 * sequence[:, 1:-1] + sequence[:, 2:]) / 4.0
    derivative = sequence[:, 1:] - sequence[:, :-1]
    return np.concatenate((sequence[:, -1], smooth[:, -1], derivative[:, -1], derivative.mean(axis=1)), axis=1)


def score_variant(sequences: np.ndarray, labels: np.ndarray, groups: np.ndarray, variant: str, seed: int) -> dict[str, object]:
    features = features_for(sequences, variant, seed)
    probabilities = np.zeros((len(labels), len(LABELS)))
    by_group = {}
    for group in sorted(set(groups)):
        test = groups == group
        probabilities[test] = predict(features[test], fit_linear(features[~test], labels[~test]))
        macro, per_class = f1_score(labels[test], probabilities[test].argmax(axis=1))
        by_group[group] = {"n": int(test.sum()), "macro_f1": macro, "per_class_f1": per_class, "ece": ece(labels[test], probabilities[test])}
    macro, per_class = f1_score(labels, probabilities.argmax(axis=1))
    return {
        "variant": variant,
        "grouped_macro_f1": macro,
        "per_class_f1": per_class,
        "ece": ece(labels, probabilities),
        "worst_group_macro_f1": min(row["macro_f1"] for row in by_group.values()),
        "by_held_out_group": by_group,
        "probabilities": probabilities,
    }


def onset_diagnostic(*_args: object, threshold: float = 0.65) -> dict[str, object]:
    """Declare onset timing unavailable rather than inventing prefix labels."""
    return {
        "status": "not_estimable",
        "threshold": threshold,
        "caveat": "Human branch labels are sparse single frames; contiguous branch-onset and non-onset labels were not collected.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, action="append", required=True)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=15, help="Past context length at 7.5 Hz; 15 ~= 2 seconds.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    cases, label_audit = audit_labels(args.labels, args.manifest)
    manifest_rows = [row for path in args.manifest for row in read_jsonl(path) if row.get("valid", True)]
    needed = {}
    by_session = collections.defaultdict(list)
    for row in manifest_rows:
        by_session[row["session_id"]].append(row)
    for case in cases:
        rows = sorted(by_session[case["session_id"]], key=lambda row: int(row["frame_id"]))
        end = next(index for index, row in enumerate(rows) if int(row["frame_id"]) == case["frame_id"])
        for row in rows[max(0, end - args.steps + 1):end + 1]:
            needed[f"{row['session_id']}:{row['frame_id']}"] = {**row, "key": f"{row['session_id']}:{row['frame_id']}"}
    device = choose_device(args.device)
    embeddings = load_embeddings(list(needed.values()), device, args.batch_size)
    sequences, labels = build_sequences(cases, manifest_rows, embeddings, args.steps)
    groups = np.asarray([case["route_id"] for case in cases])
    results = {}
    for index, variant in enumerate(("single_frame", "temporal_pool", "temporal_tcn", "temporal_shuffle")):
        row = score_variant(sequences, labels, groups, variant, 23 + index)
        probabilities = row.pop("probabilities")
        row["onset_timing"] = onset_diagnostic(sequences, cases, probabilities)
        results[variant] = row
    output = {"status": "complete_causal_screen_context_probe", "device": str(device), "context_steps": args.steps, "context_seconds": args.steps / 7.5, "input_contract": "causal frames t-(N-1)..t only; minimap blacked out; no action history; no future frames", "grouping": "leave-one-route_id-out", "label_audit": label_audit, "variants": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: {metric: value for metric, value in row.items() if metric in {"grouped_macro_f1", "worst_group_macro_f1", "ece"}} for key, row in results.items()}, indent=2))


if __name__ == "__main__":
    main()
