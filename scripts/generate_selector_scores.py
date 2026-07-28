#!/usr/bin/env python3
"""Generate grouped held-out route/screen probabilities for the offline selector."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from audit_minimap_ridge_human_geometry import feature_vector
from probe_causal_screen_context import fit_linear, load_embeddings, predict
from wd2_controller.data import read_jsonl
from wd2_controller.train import choose_device


ROUTE_CLASSES = ("arrived", "keep_road", "seek_left", "seek_right")
BRANCH_CLASSES = ("follow_current", "left_branch", "right_branch")


def fit_multiclass(features: np.ndarray, labels: np.ndarray, classes: int):
    mean = features.mean(axis=0)
    scale = features.std(axis=0).clip(min=1e-6)
    normalized = (features - mean) / scale
    weights = np.zeros((features.shape[1], classes))
    bias = np.zeros(classes)
    counts = np.maximum(np.bincount(labels, minlength=classes), 1)
    class_weight = len(labels) / (classes * counts)
    target = np.eye(classes)[labels]
    for _ in range(1200):
        logits = normalized @ weights + bias
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        residual = (probabilities - target) * class_weight[labels, None]
        weights -= 0.035 * (normalized.T @ residual / len(labels) + 1e-3 * weights)
        bias -= 0.035 * residual.mean(axis=0)
    return weights, bias, mean, scale


def predict_multiclass(features: np.ndarray, parameters) -> np.ndarray:
    weights, bias, mean, scale = parameters
    logits = (features - mean) / scale @ weights + bias
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def causal_rows(item: dict, by_session: dict[str, list[dict]], steps: int) -> list[dict]:
    """Return only current and preceding valid frames for one labelled case."""
    row = item["row"]
    candidates = [candidate for candidate in by_session.get(row["session_id"], []) if candidate["frame_id"] <= row["frame_id"]]
    if not candidates:
        candidates = [row]
    return candidates[-steps:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-labels", type=Path, required=True)
    parser.add_argument("--route-labels", type=Path, action="append", required=True)
    parser.add_argument("--branch-labels", type=Path, action="append", required=True)
    parser.add_argument("--route-features", type=Path, required=True)
    parser.add_argument("--target-features", type=Path, required=True)
    parser.add_argument("--route-feature-set", choices=("quality", "top1_geometry", "top2_geometry"), default="top1_geometry")
    parser.add_argument("--branch-mode", choices=("single_frame", "temporal_pool"), default="single_frame")
    parser.add_argument("--context-steps", type=int, default=15)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.context_steps < 1:
        raise ValueError("context-steps must be positive")

    target_labels = read_jsonl(args.target_labels)
    target_by_id = {row["case_id"]: row for row in target_labels}
    if len(target_by_id) != len(target_labels):
        raise ValueError("target labels contain duplicate case_id values")
    groups = {row["case_id"]: row["route_id"] for row in target_labels}
    manifest = {
        f"{row['session_id']}:{row['frame_id']}": row
        for path in args.manifest for row in read_jsonl(path) if row.get("valid", True)
    }

    target_feature_rows = {f"{row['session_id']}:{row['frame_id']}": row for row in read_jsonl(args.target_features)}
    route_feature_rows = {
        row.get("case_id", f"{row['session_id']}:{row['frame_id']}"): row
        for row in read_jsonl(args.route_features)
    }
    # The dense train-feature export contains the labelled route cards; the
    # smaller route-feature export is retained as an optional fast-path.
    route_feature_rows.update(target_feature_rows)
    route_train = []
    for path in args.route_labels:
        for label in read_jsonl(path):
            if label.get("human_route_hint") not in ROUTE_CLASSES:
                continue
            feature_row = route_feature_rows.get(label["case_id"])
            if feature_row is not None:
                route_train.append({"case_id": label["case_id"], "route_id": label["route_id"], "label": ROUTE_CLASSES.index(label["human_route_hint"]), "features": feature_vector(feature_row, args.route_feature_set)})
    target_route = []
    for case_id, label in target_by_id.items():
        feature_row = target_feature_rows.get(case_id)
        if feature_row is None:
            raise ValueError(f"missing route feature for target case: {case_id}")
        target_route.append({"case_id": case_id, "route_id": label["route_id"], "features": feature_vector(feature_row, args.route_feature_set)})

    branch_train = []
    branch_files_seen = set()
    for path in args.branch_labels:
        for label in read_jsonl(path):
            case_id = label["case_id"]
            if case_id in branch_files_seen or label.get("human_branch_affordance") not in BRANCH_CLASSES:
                continue
            branch_files_seen.add(case_id)
            row = manifest.get(case_id)
            if row is not None:
                branch_train.append({"case_id": case_id, "route_id": label.get("route_id") or row.get("route_id"), "label": BRANCH_CLASSES.index(label["human_branch_affordance"]), "row": {**row, "key": case_id}})
    target_branch = []
    for case_id, label in target_by_id.items():
        row = manifest.get(case_id)
        if row is None:
            feature_row = target_feature_rows.get(case_id)
            if feature_row is None:
                raise ValueError(f"missing manifest and feature row for target case: {case_id}")
            session_dir = feature_row.get("session_dir")
            frame_id = feature_row.get("frame_id")
            if not session_dir or frame_id is None:
                raise ValueError(f"target feature row cannot materialize image: {case_id}")
            row = {
                "session_id": label["session_id"],
                "route_id": label["route_id"],
                "frame_id": int(frame_id),
                "absolute_file": str(Path(session_dir) / "frames" / f"frame_{int(frame_id):06d}.jpg"),
                "valid": True,
            }
        target_branch.append({"case_id": case_id, "route_id": label["route_id"], "row": {**row, "key": case_id}})

    device = choose_device(args.device)
    manifest_by_session = collections.defaultdict(list)
    for row in manifest.values():
        manifest_by_session[row["session_id"]].append(row)
    for rows in manifest_by_session.values():
        rows.sort(key=lambda row: row["frame_id"])
    all_image_rows = {}
    for item in branch_train + target_branch:
        for row in causal_rows(item, manifest_by_session, args.context_steps):
            key = f"{row['session_id']}:{row['frame_id']}"
            all_image_rows[key] = {**row, "key": key}
    embeddings = load_embeddings(list(all_image_rows.values()), device, args.batch_size)

    def branch_feature(item: dict) -> np.ndarray:
        rows = causal_rows(item, manifest_by_session, args.context_steps)
        values = [embeddings[f"{row['session_id']}:{row['frame_id']}"] for row in rows]
        if args.branch_mode == "single_frame":
            return values[-1]
        return np.mean(np.stack(values), axis=0)

    branch_features = {item["case_id"]: branch_feature(item) for item in branch_train + target_branch}
    output = []
    for group in sorted(set(groups.values())):
        target_cases = [item for item in target_route if item["route_id"] == group]
        route_train_fold = [item for item in route_train if item["route_id"] != group]
        if len(route_train_fold) < 8 or len({item["label"] for item in route_train_fold}) < 2:
            raise ValueError(f"insufficient route training data for held-out group {group}")
        route_parameters = fit_multiclass(np.stack([item["features"] for item in route_train_fold]), np.asarray([item["label"] for item in route_train_fold]), len(ROUTE_CLASSES))
        route_probabilities = predict_multiclass(np.stack([item["features"] for item in target_cases]), route_parameters)
        branch_train_fold = [item for item in branch_train if item["route_id"] != group]
        if len(branch_train_fold) < 8 or len({item["label"] for item in branch_train_fold}) < 2:
            raise ValueError(f"insufficient branch training data for held-out group {group}")
        branch_parameters = fit_linear(np.stack([branch_features[item["case_id"]] for item in branch_train_fold]), np.asarray([item["label"] for item in branch_train_fold]))
        branch_targets = [item for item in target_branch if item["route_id"] == group]
        branch_probabilities = predict(np.stack([branch_features[item["case_id"]] for item in branch_targets]), branch_parameters)
        branch_by_id = {item["case_id"]: probability for item, probability in zip(branch_targets, branch_probabilities)}
        for item, probability in zip(target_cases, route_probabilities):
            branch_probability = branch_by_id[item["case_id"]]
            output.append({"case_id": item["case_id"], "route_scores": {name: float(probability[index]) for index, name in enumerate(ROUTE_CLASSES) if name in ("seek_left", "seek_right")}, "branch_scores": {name: float(branch_probability[index]) for index, name in enumerate(BRANCH_CLASSES)}, "held_out_route_group": group})
    output.sort(key=lambda row: row["case_id"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(row) for row in output) + "\n", encoding="utf-8")
    print(json.dumps({"scores": len(output), "groups": dict(collections.Counter(row["held_out_route_group"] for row in output)), "device": str(device)}))


if __name__ == "__main__":
    main()
