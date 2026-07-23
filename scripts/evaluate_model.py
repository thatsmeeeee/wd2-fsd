#!/usr/bin/env python3
"""Evaluate a trained policy on a held-out session-level manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def macro_f1(truth: list[int], prediction: list[int], labels: list[int]) -> float:
    scores = []
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(truth, prediction))
        fp = sum(t != label and p == label for t, p in zip(truth, prediction))
        fn = sum(t == label and p != label for t, p in zip(truth, prediction))
        scores.append(0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(scores) / len(scores)


def binary_f1(truth: list[int], prediction: list[int]) -> float:
    tp = sum(t and p for t, p in zip(truth, prediction))
    fp = sum(not t and p for t, p in zip(truth, prediction))
    fn = sum(t and not p for t, p in zip(truth, prediction))
    return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def per_class_f1(truth: list[int], prediction: list[int], labels: list[int]) -> dict[str, float]:
    names = {0: "left", 1: "straight", 2: "right"}
    result = {}
    for label in labels:
        binary_truth = [int(value == label) for value in truth]
        binary_prediction = [int(value == label) for value in prediction]
        result[names[label]] = binary_f1(binary_truth, binary_prediction)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/v1.yaml"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    import torch
    import yaml
    from torch.utils.data import DataLoader
    from wd2_controller.checkpoint_runtime import build_policy_checkpoint, read_policy_checkpoint
    from wd2_controller.data import DrivingClipDataset
    from wd2_controller.train import choose_device

    supplied_config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    checkpoint = read_policy_checkpoint(args.checkpoint)
    device = choose_device(supplied_config.get("train", {}).get("device", "auto"))
    model, config = build_policy_checkpoint(checkpoint, device, supplied_config)
    data_cfg = config["data"]
    dataset = DrivingClipDataset(
        args.manifest,
        clip_length=data_cfg["clip_length"],
        stride=data_cfg["stride"],
        image_size=(data_cfg["image_width"], data_cfg["image_height"]),
        minimap_box=tuple(data_cfg["minimap_box"]),
        valid_only=data_cfg["valid_only"],
        target_mode=data_cfg.get("target_mode", "event"),
    )
    loader = DataLoader(dataset, batch_size=config["train"]["batch_size"], shuffle=False, num_workers=0)
    truth, prediction, repeat_prediction = [], [], []
    pedal_names = ("throttle", "brake")
    pedal_truth = [[] for _ in pedal_names]
    pedal_prediction = [[] for _ in pedal_names]
    with torch.no_grad():
        for batch in loader:
            outputs, _ = model(
                batch["scene"].to(device), batch["minimap"].to(device), batch["previous_action"].to(device)
            )
            predicted = outputs["steer_logits"][:, 0].argmax(dim=-1).cpu().tolist()
            target = batch["target_steer"].tolist()
            truth.extend(target)
            prediction.extend(predicted)
            previous = batch["previous_action"][:, -1]
            repeat_prediction.extend(
                (previous[:, 2] > 0.5).long().sub((previous[:, 1] > 0.5).long()).add(1).tolist()
            )
            pedal_logits = torch.sigmoid(outputs["pedal_logits"][:, 0]).cpu() >= 0.5
            for index in range(len(pedal_names)):
                pedal_truth[index].extend(batch["target_pedals"][:, index].int().tolist())
                pedal_prediction[index].extend(pedal_logits[:, index].int().tolist())
    confusion = [[sum(t == true_label and p == pred_label for t, p in zip(truth, prediction)) for pred_label in range(3)] for true_label in range(3)]
    steer_f1 = macro_f1(truth, prediction, [0, 1, 2])
    repeat_f1 = macro_f1(truth, repeat_prediction, [0, 1, 2])
    transition_truth = [int(target != previous) for target, previous in zip(truth, repeat_prediction)]
    transition_prediction = [int(predicted != previous) for predicted, previous in zip(prediction, repeat_prediction)]
    target_distribution = {name: truth.count(index) for index, name in enumerate(("left", "straight", "right"))}
    predicted_distribution = {
        name: prediction.count(index) for index, name in enumerate(("left", "straight", "right"))
    }
    straight_count = max(target_distribution["straight"], 1)
    false_turns_on_straight = sum(
        target == 1 and predicted != 1 for target, predicted in zip(truth, prediction)
    )
    result = {
        "clips": len(dataset),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "steer_accuracy": sum(t == p for t, p in zip(truth, prediction)) / len(truth),
        "steer_macro_f1": steer_f1,
        "steer_per_class_f1": per_class_f1(truth, prediction, [0, 1, 2]),
        "repeat_last_macro_f1": repeat_f1,
        "macro_f1_gain_over_repeat": steer_f1 - repeat_f1,
        "transition_f1": binary_f1(transition_truth, transition_prediction),
        "false_turn_rate_on_straight": false_turns_on_straight / straight_count,
        "target_distribution": target_distribution,
        "predicted_distribution": predicted_distribution,
        "confusion_rows_true_cols_pred": confusion,
        "pedal_f1": {name: binary_f1(pedal_truth[index], pedal_prediction[index]) for index, name in enumerate(pedal_names)},
    }
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
