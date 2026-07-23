#!/usr/bin/env python3
"""Minimal deterministic inference check for the timegrid codepath."""

import argparse
import json
from pathlib import Path
import torch
import yaml
from wd2_controller.data import DrivingClipDataset
from wd2_controller.model import DualStreamPolicy
from wd2_controller.train import choose_device

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", type=Path, required=True)
p.add_argument("--manifest", type=Path, required=True)
p.add_argument("--config", type=Path, required=True)
p.add_argument("--count", type=int, default=32)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
c = yaml.safe_load(a.config.read_text())
d = c["data"]
ds = DrivingClipDataset(
    a.manifest,
    clip_length=d["clip_length"],
    stride=d["stride"],
    image_size=(d["image_width"], d["image_height"]),
    minimap_box=tuple(d["minimap_box"]),
    valid_only=True,
    target_mode=d["target_mode"],
)
dev = choose_device(c["train"]["device"])
ck = torch.load(a.checkpoint, map_location=dev, weights_only=False)
m = DualStreamPolicy(**ck["config"]["model"]).to(dev).eval()
m.load_state_dict(ck["model"])
batch = [ds[i] for i in range(min(a.count, len(ds)))]
scene = torch.stack([x["scene"] for x in batch]).to(dev)
mini = torch.stack([x["minimap"] for x in batch]).to(dev)
hist = torch.stack([x["previous_action"] for x in batch]).to(dev)
with torch.no_grad():
    x, _ = m(scene, mini, hist)
    y, _ = m(scene, mini, hist)
diff = max((x[k] - y[k]).abs().max().item() for k in x)
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(
    json.dumps({"clips": len(batch), "max_abs_logit_diff": diff, "pass": diff <= 1e-6}, indent=2)
)
print(a.output)
