#!/usr/bin/env python3
"""Verify the cached foundation-model files against MODEL_LOCK.json."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/pretrained/foundation"))
    parser.add_argument("--require", nargs="+", default=("dino", "depth", "raft"))
    args = parser.parse_args()
    lock_path = args.root / "MODEL_LOCK.json"
    if not lock_path.exists():
        raise SystemExit(f"missing lock file: {lock_path}")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    models = lock.get("models", {})
    aliases = {
        "dino": "dinov3_convnext_tiny",
        "depth": "depth_anything_v2_small",
        "raft": "raft_small",
    }
    failures: list[str] = []
    checked = 0
    for alias in args.require:
        name = aliases.get(alias, alias)
        record = models.get(name)
        if not record:
            failures.append(f"missing model lock entry: {name}")
            continue
        for item in record.get("files", []):
            path = args.root / item["path"]
            if not path.exists():
                failures.append(f"missing file: {path}")
            elif sha256(path) != item["sha256"]:
                failures.append(f"checksum mismatch: {path}")
            else:
                checked += 1
    if failures:
        raise SystemExit("\n".join(failures))
    print(json.dumps({"status": "ok", "checked_files": checked, "models": list(args.require)}))


if __name__ == "__main__":
    main()
