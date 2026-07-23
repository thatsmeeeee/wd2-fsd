#!/usr/bin/env python3
"""Train the required action-history-only baseline on a fixed manifest split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from wd2_controller.data import ActionHistoryClipDataset
from wd2_controller.history_model import HistoryOnlyPolicy
from wd2_controller.train import choose_device


def macro_f1(truth: list[int], prediction: list[int]) -> float:
    scores = []
    for label in range(3):
        tp = sum(t == label and p == label for t, p in zip(truth, prediction))
        fp = sum(t != label and p == label for t, p in zip(truth, prediction))
        fn = sum(t == label and p != label for t, p in zip(truth, prediction))
        scores.append(0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(scores) / len(scores)


def dataset(path: Path, data_config: dict) -> ActionHistoryClipDataset:
    return ActionHistoryClipDataset(
        path,
        clip_length=data_config["clip_length"],
        stride=data_config["stride"],
        image_size=(data_config["image_width"], data_config["image_height"]),
        minimap_box=tuple(data_config["minimap_box"]),
        valid_only=data_config["valid_only"],
        target_mode=data_config.get("target_mode", "event"),
    )


def evaluate(model: HistoryOnlyPolicy, loader: DataLoader, device: torch.device) -> dict:
    truth, prediction = [], []
    with torch.no_grad():
        for batch in loader:
            steer_logits, _ = model(batch["previous_action"].to(device))
            truth.extend(batch["target_steer"].tolist())
            prediction.extend(steer_logits.argmax(dim=-1).cpu().tolist())
    return {"steer_macro_f1": macro_f1(truth, prediction), "clips": len(truth)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_config, train_config = config["data"], config["train"]
    device = choose_device(train_config["device"])
    train_data, val_data = dataset(args.train_manifest, data_config), dataset(args.val_manifest, data_config)
    train_loader = DataLoader(train_data, batch_size=train_config["batch_size"], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=train_config["batch_size"], shuffle=False, num_workers=0)
    model = HistoryOnlyPolicy(args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    steer_loss, pedal_loss = nn.CrossEntropyLoss(), nn.BCEWithLogitsLoss()
    args.output.mkdir(parents=True, exist_ok=True)
    history = []
    best_score = float("-inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            optimizer.zero_grad()
            steer_logits, pedal_logits = model(batch["previous_action"].to(device))
            loss = steer_loss(steer_logits, batch["target_steer"].to(device)) + pedal_loss(
                pedal_logits, batch["target_pedals"].to(device)
            )
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        metrics = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": sum(losses) / max(len(losses), 1), **metrics}
        history.append(row)
        if metrics["steer_macro_f1"] > best_score:
            best_score = metrics["steer_macro_f1"]
            torch.save({"model": model.state_dict(), "hidden_dim": args.hidden_dim, "epoch": epoch}, args.output / "best.pt")
    (args.output / "metrics.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "best_val_steer_macro_f1": best_score}, indent=2))


if __name__ == "__main__":
    main()
