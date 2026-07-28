"""Train the first temporal behavior-cloning baseline from a manifest split."""

from __future__ import annotations

import argparse
import collections
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler, SubsetRandomSampler

from .data import DrivingClipDataset, action_target
from .model import DualStreamPolicy


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def macro_f1(truth: list[int], prediction: list[int], labels: list[int]) -> float:
    scores = []
    for label in labels:
        true_positive = sum(t == label and p == label for t, p in zip(truth, prediction))
        false_positive = sum(t != label and p == label for t, p in zip(truth, prediction))
        false_negative = sum(t == label and p != label for t, p in zip(truth, prediction))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return sum(scores) / len(scores)


def binary_f1(truth: list[int], prediction: list[int]) -> float:
    true_positive = sum(bool(t) and bool(p) for t, p in zip(truth, prediction))
    false_positive = sum(not t and p for t, p in zip(truth, prediction))
    false_negative = sum(t and not p for t, p in zip(truth, prediction))
    denominator = 2 * true_positive + false_positive + false_negative
    return 0.0 if denominator == 0 else 2 * true_positive / denominator


def event_f1_by_session(
    truth: list[int], prediction: list[int], sessions: list[str], *, event: str
) -> float:
    actual, predicted = [], []
    previous_session = None
    for index in range(1, len(truth)):
        if sessions[index] != previous_session and sessions[index] != sessions[index - 1]:
            previous_session = sessions[index]
            continue
        before_truth, before_prediction = truth[index - 1], prediction[index - 1]
        current_truth, current_prediction = truth[index], prediction[index]
        if event == "steer_onset":
            actual.append(int(before_truth == 0 and current_truth != 0))
            predicted.append(int(before_prediction == 0 and current_prediction != 0))
        elif event == "steer_release":
            actual.append(int(before_truth != 0 and current_truth == 0))
            predicted.append(int(before_prediction != 0 and current_prediction == 0))
        elif event == "brake_onset":
            actual.append(int(not before_truth and current_truth))
            predicted.append(int(not before_prediction and current_prediction))
        else:
            raise ValueError(f"unknown event: {event}")
        previous_session = sessions[index]
    return binary_f1(actual, predicted)


def safety_selection_score(metrics: dict[str, float], selection: dict) -> float:
    """Score a checkpoint for causal behavior, not just frame-level steering."""
    weights = {
        "steer_macro_f1": 1.0,
        "steer_onset_f1": 0.25,
        "steer_release_f1": 0.15,
        "brake_f1": 0.20,
        "brake_onset_f1": 0.25,
        "false_turn_rate": -0.25,
        "neutral_rate": -0.10,
    }
    weights.update(selection.get("weights", {}))
    return sum(float(weights[key]) * float(metrics[key]) for key in weights)


def class_balance_weights(
    counts: list[float], mode: str, *, maximum: float | None = None, beta: float = 0.999
) -> torch.Tensor:
    """Return mean-normalized class weights without silently combining strategies."""
    values = torch.tensor(counts, dtype=torch.float32).clamp_min(1)
    if mode == "none":
        weights = torch.ones_like(values)
    elif mode == "sqrt_inverse":
        weights = values.rsqrt()
    elif mode == "inverse":
        weights = values.reciprocal()
    elif mode == "effective_number":
        beta_tensor = torch.tensor(beta, dtype=torch.float32)
        weights = (1 - beta_tensor) / (1 - beta_tensor.pow(values))
    else:
        raise ValueError(f"unknown balance mode: {mode}")
    weights = weights / weights.mean()
    if maximum is not None:
        weights = weights.clamp_max(float(maximum))
        weights = weights / weights.mean()
    return weights


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/baseline"))
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--history-dropout", type=float, default=0.0)
    parser.add_argument("--launch-events", type=Path)
    parser.add_argument("--non-launch-events", type=Path)
    parser.add_argument("--event-mix", action="store_true")
    parser.add_argument("--encoder-lr", type=float)
    parser.add_argument("--head-lr", type=float)
    parser.add_argument("--freeze-bn", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed_everything(config["seed"])
    device = choose_device(config["train"]["device"])
    args.output.mkdir(parents=True, exist_ok=True)

    data_cfg = config["data"]
    common = {
        "clip_length": data_cfg["clip_length"],
        "stride": data_cfg.get("stride", 1),
        "image_size": (data_cfg["image_width"], data_cfg["image_height"]),
        "minimap_box": tuple(data_cfg["minimap_box"]),
        "valid_only": data_cfg["valid_only"],
        "target_mode": data_cfg.get("target_mode", "event"),
        "target_index": int(data_cfg.get("target_index", -1)),
        "target_horizon": int(data_cfg.get("target_horizon", 1)),
    }
    train_set = DrivingClipDataset(
        args.train_manifest, history_dropout_prob=args.history_dropout, **common
    )
    val_set = DrivingClipDataset(args.val_manifest, **common)
    if not train_set or not val_set:
        raise SystemExit(
            "Both train and validation manifests need at least one complete temporal clip."
        )
    target_horizon = common["target_horizon"]
    if int(config["model"].get("action_horizon", 1)) != target_horizon:
        raise SystemExit("model.action_horizon must match data.target_horizon")
    train_cfg = config["train"]
    sampling_cfg = train_cfg.get("sampling", {})
    turn_multiplier = float(sampling_cfg.get("turn_multiplier", 1.0))
    brake_multiplier = float(sampling_cfg.get("brake_multiplier", 1.0))
    if train_cfg.get("oversample_turn_brake", False) and not sampling_cfg:
        turn_multiplier, brake_multiplier = 5.0, 4.0
    sampler = None
    event_ids = {"launch": set(), "non_launch": set()}
    for kind, event_path in (
        ("launch", args.launch_events),
        ("non_launch", args.non_launch_events),
    ):
        if event_path:
            for line in event_path.read_text().splitlines():
                row = json.loads(line)
                event_ids[kind].add(
                    (row["session_id"], row.get("launch_frame_id", row.get("frame_id")))
                )
    if args.event_mix and (not event_ids["launch"] or not event_ids["non_launch"]):
        raise SystemExit("--event-mix needs both event files")
    if args.event_mix:
        launch, nonlaunch, ordinary = [], [], []
        for index, clip in enumerate(train_set.clips):
            target_row = train_set.target_row(clip)
            key = (target_row["session_id"], target_row["frame_id"])
            (
                launch
                if key in event_ids["launch"]
                else nonlaunch
                if key in event_ids["non_launch"]
                else ordinary
            ).append(index)
        n = len(train_set)
        generator = torch.Generator().manual_seed(config["seed"])
        picks = (
            torch.randint(len(launch), (round(0.15 * n),), generator=generator).tolist()
            + torch.randint(len(nonlaunch), (round(0.15 * n),), generator=generator).tolist()
        )
        picks = (
            [launch[x] for x in picks[: round(0.15 * n)]]
            + [nonlaunch[x] for x in picks[round(0.15 * n) :]]
            + ordinary[: n - round(0.30 * n)]
        )
        sampler = SubsetRandomSampler(picks, generator=generator)
    elif turn_multiplier != 1.0 or brake_multiplier != 1.0:
        sample_weights = []
        for clip in train_set.clips:
            target = action_target(train_set.target_row(clip), train_set.target_mode)
            weight = 1.0
            if target["steer"] != 0:
                weight *= turn_multiplier
            if target["brake_reverse"]:
                weight *= brake_multiplier
            sample_weights.append(weight)
        sampler = WeightedRandomSampler(
            sample_weights, num_samples=len(train_set), replacement=True
        )
    loader = DataLoader(
        train_set,
        batch_size=config["train"]["batch_size"],
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=config["train"]["num_workers"],
    )
    val_loader = DataLoader(
        val_set,
        batch_size=config["train"]["batch_size"],
        shuffle=False,
        num_workers=config["train"]["num_workers"],
    )

    model = DualStreamPolicy(**config["model"]).to(device)
    if args.init_checkpoint:
        model.load_state_dict(
            torch.load(args.init_checkpoint, map_location=device, weights_only=False)["model"]
        )
    if args.encoder_lr and args.head_lr:
        enc = list(model.scene_encoder.parameters()) + list(model.map_encoder.parameters())
        enc_ids = {id(x) for x in enc}
        optimizer = torch.optim.AdamW(
            [
                {"params": enc, "lr": args.encoder_lr},
                {
                    "params": [x for x in model.parameters() if id(x) not in enc_ids],
                    "lr": args.head_lr,
                },
            ],
            weight_decay=1e-4,
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=train_cfg["learning_rate"], weight_decay=1e-4
        )
    steer_targets = [
        action_target(train_set.target_row(clip), train_set.target_mode)["steer"] + 1
        for clip in train_set.clips
    ]
    steer_counts = collections.Counter(steer_targets)
    steer_balance = train_cfg.get("steer_balance", {})
    steer_mode = steer_balance.get("mode", "inverse")
    class_weights = class_balance_weights(
        [steer_counts.get(label, 0) for label in range(3)],
        steer_mode,
        maximum=steer_balance.get("max_weight"),
        beta=float(steer_balance.get("beta", 0.999)),
    ).to(device)
    pedal_targets = torch.tensor(
        [
            [
                action_target(train_set.target_row(clip), train_set.target_mode)[key]
                for key in ("throttle", "brake_reverse")
            ]
            for clip in train_set.clips
        ],
        dtype=torch.float32,
    )
    positives = pedal_targets.sum(dim=0)
    negative_positive_ratio = (len(train_set) - positives) / positives.clamp_min(1)
    pedal_balance = train_cfg.get("pedal_balance", {})
    pedal_mode = pedal_balance.get("mode", "inverse")
    if pedal_mode == "none":
        pedal_pos_weight = torch.ones_like(negative_positive_ratio)
    elif pedal_mode == "sqrt_inverse":
        pedal_pos_weight = negative_positive_ratio.sqrt()
    elif pedal_mode == "inverse":
        pedal_pos_weight = negative_positive_ratio
    else:
        raise ValueError(f"unknown pedal balance mode: {pedal_mode}")
    if pedal_balance.get("max_pos_weight") is not None:
        pedal_pos_weight = pedal_pos_weight.clamp_max(float(pedal_balance["max_pos_weight"]))
    pedal_pos_weight = pedal_pos_weight.to(device)
    steer_loss = nn.CrossEntropyLoss(weight=class_weights)
    pedal_loss = nn.BCEWithLogitsLoss(pos_weight=pedal_pos_weight)
    print(
        json.dumps(
            {
                "device": str(device),
                "steer_class_weights": class_weights.cpu().tolist(),
                "pedal_pos_weight": pedal_pos_weight.cpu().tolist(),
                "steer_balance": steer_mode,
                "pedal_balance": pedal_mode,
                "sampling": {
                    "turn_multiplier": turn_multiplier,
                    "brake_multiplier": brake_multiplier,
                },
            }
        )
    )

    best_val = float("inf")
    best_macro_f1 = -1.0
    best_selection = -float("inf")
    history: list[dict[str, float]] = []
    total_steps = len(loader) * train_cfg["epochs"]
    completed_steps = 0
    started_at = time.monotonic()

    def write_progress(**values: object) -> None:
        payload = {
            "status": "training",
            "total_epochs": train_cfg["epochs"],
            "total_batches": total_steps,
            "completed_batches": completed_steps,
            "elapsed_seconds": time.monotonic() - started_at,
            **values,
        }
        if completed_steps:
            payload["percent"] = 100 * completed_steps / total_steps
            payload["eta_seconds"] = (
                payload["elapsed_seconds"] / completed_steps * (total_steps - completed_steps)
            )
        (args.output / "progress.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    write_progress(epoch=0, batch=0, batches_in_epoch=len(loader))
    epochs_without_improvement = 0
    early_stopping_patience = int(train_cfg.get("early_stopping_patience", 0))
    completed_epoch = 0
    for epoch in range(1, train_cfg["epochs"] + 1):
        completed_epoch = epoch
        model.train()
        if args.freeze_bn:
            for module in model.modules():
                if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                    module.eval()
        train_losses = []
        for batch_index, batch in enumerate(loader, start=1):
            scene = batch["scene"].to(device)
            minimap = batch["minimap"].to(device)
            previous = batch["previous_action"].to(device)
            target_steer = batch["target_steer"].to(device)
            target_pedals = batch["target_pedals"].to(device)
            outputs, _ = model(scene, minimap, previous)
            if target_horizon == 1:
                target_steer = target_steer.unsqueeze(1)
                target_pedals = target_pedals.unsqueeze(1)
            loss = steer_loss(outputs["steer_logits"].flatten(0, 1), target_steer.flatten())
            loss = loss + pedal_loss(
                outputs["pedal_logits"].flatten(0, 1), target_pedals.flatten(0, 1)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
            completed_steps += 1
            if batch_index == 1 or batch_index % 25 == 0 or batch_index == len(loader):
                write_progress(epoch=epoch, batch=batch_index, batches_in_epoch=len(loader))

        model.eval()
        write_progress(
            status="validating", epoch=epoch, batch=len(loader), batches_in_epoch=len(loader)
        )
        val_losses, correct, total = [], 0, 0
        validation_steer_truth: list[int] = []
        validation_steer_prediction: list[int] = []
        validation_brake_truth: list[int] = []
        validation_brake_prediction: list[int] = []
        steer_truth, steer_prediction = (
            [[] for _ in range(target_horizon)],
            [[] for _ in range(target_horizon)],
        )
        with torch.no_grad():
            for batch in val_loader:
                outputs, _ = model(
                    batch["scene"].to(device),
                    batch["minimap"].to(device),
                    batch["previous_action"].to(device),
                )
                target_steer = batch["target_steer"].to(device)
                target_pedals = batch["target_pedals"].to(device)
                if target_horizon == 1:
                    target_steer = target_steer.unsqueeze(1)
                    target_pedals = target_pedals.unsqueeze(1)
                loss = steer_loss(outputs["steer_logits"].flatten(0, 1), target_steer.flatten())
                loss = loss + pedal_loss(
                    outputs["pedal_logits"].flatten(0, 1), target_pedals.flatten(0, 1)
                )
                val_losses.append(float(loss.cpu()))
                predicted = outputs["steer_logits"].argmax(dim=-1).cpu()
                correct += int((predicted == target_steer.cpu()).sum())
                total += predicted.numel()
                # Validation class IDs are 0/1/2; event metrics use the
                # semantic steering values -1/0/+1 used by deployment replay.
                validation_steer_truth.extend((target_steer[:, 0].cpu() - 1).tolist())
                validation_steer_prediction.extend((predicted[:, 0] - 1).tolist())
                validation_brake_truth.extend(target_pedals[:, 0, 1].cpu().int().tolist())
                validation_brake_prediction.extend(
                    (torch.sigmoid(outputs["pedal_logits"][:, 0, 1]) >= 0.5).cpu().int().tolist()
                )
                for horizon in range(target_horizon):
                    steer_prediction[horizon].extend(predicted[:, horizon].tolist())
                    steer_truth[horizon].extend(target_steer[:, horizon].cpu().tolist())
        train_mean = float(np.mean(train_losses))
        val_mean = float(np.mean(val_losses))
        validation_sessions = [val_set.target_row(clip)["session_id"] for clip in val_set.clips]
        event_metrics = {
            f"{event}_f1": event_f1_by_session(
                validation_steer_truth if event != "brake_onset" else validation_brake_truth,
                validation_steer_prediction if event != "brake_onset" else validation_brake_prediction,
                validation_sessions,
                event=event,
            )
            for event in ("steer_onset", "steer_release", "brake_onset")
        }
        false_turn_rate = sum(
            target == 0 and predicted != 0
            for target, predicted in zip(validation_steer_truth, validation_steer_prediction)
        ) / max(sum(target == 0 for target in validation_steer_truth), 1)
        brake_f1 = binary_f1(validation_brake_truth, validation_brake_prediction)
        neutral_rate = sum(
            steer == 0 and not brake
            for steer, brake in zip(validation_steer_prediction, validation_brake_prediction)
        ) / max(len(validation_steer_prediction), 1)
        row = {
            "epoch": epoch,
            "train_loss": train_mean,
            "val_loss": val_mean,
            "steer_accuracy": correct / total,
            "steer_macro_f1": macro_f1(steer_truth[0], steer_prediction[0], [0, 1, 2]),
            "steer_macro_f1_by_horizon": [
                macro_f1(truth, prediction, [0, 1, 2])
                for truth, prediction in zip(steer_truth, steer_prediction)
            ],
            "brake_f1": brake_f1,
            "false_turn_rate": false_turn_rate,
            "neutral_rate": neutral_rate,
            **event_metrics,
        }
        row["safety_selection_score"] = safety_selection_score(
            row, train_cfg.get("checkpoint_selection", {})
        )
        history.append(row)
        (args.output / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(json.dumps(row), flush=True)
        if val_mean < best_val:
            best_val = val_mean
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "val_loss": val_mean,
                    "steer_macro_f1": row["steer_macro_f1"],
                },
                args.output / "best_val_loss.pt",
            )
        if row["steer_macro_f1"] > best_macro_f1:
            best_macro_f1 = row["steer_macro_f1"]
            epochs_without_improvement = 0
            checkpoint = {
                "model": model.state_dict(),
                "config": config,
                "epoch": epoch,
                "val_loss": val_mean,
                "steer_macro_f1": row["steer_macro_f1"],
            }
            torch.save(checkpoint, args.output / "best.pt")
            torch.save(checkpoint, args.output / "best_macro_f1.pt")
        if row["safety_selection_score"] > best_selection:
            best_selection = row["safety_selection_score"]
            checkpoint = {
                "model": model.state_dict(),
                "config": config,
                "epoch": epoch,
                "val_loss": val_mean,
                "steer_macro_f1": row["steer_macro_f1"],
                "safety_selection_score": row["safety_selection_score"],
                "selection_metrics": {
                    key: row[key]
                    for key in (
                        "brake_f1",
                        "false_turn_rate",
                        "neutral_rate",
                        "steer_onset_f1",
                        "steer_release_f1",
                        "brake_onset_f1",
                    )
                },
            }
            torch.save(checkpoint, args.output / "best_safety.pt")
        else:
            epochs_without_improvement += 1
        if early_stopping_patience and epochs_without_improvement >= early_stopping_patience:
            print(json.dumps({"early_stopping": True, "epoch": epoch}), flush=True)
            break
    write_progress(
        status="complete", epoch=completed_epoch, batch=len(loader), batches_in_epoch=len(loader)
    )


if __name__ == "__main__":
    main()
