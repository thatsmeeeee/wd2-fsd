#!/usr/bin/env python3
"""Seal a future release holdout and reject accidental train/holdout leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--development-manifest", type=Path, required=True)
    parser.add_argument("--holdout-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise SystemExit(f"Refusing to overwrite existing sealed directory: {args.output_dir}")
    development_rows = rows(args.development_manifest)
    development_sessions = {row["session_id"] for row in development_rows}
    development_groups = {
        row.get("split_group_id") or row.get("scenario_id") or row.get("route_id")
        or row.get("source_capture_id") or row["session_id"]
        for row in development_rows
    }
    holdout_rows = rows(args.holdout_manifest)
    holdout_sessions = {row["session_id"] for row in holdout_rows}
    holdout_groups = {
        row.get("split_group_id") or row.get("scenario_id") or row.get("route_id")
        or row.get("source_capture_id") or row["session_id"]
        for row in holdout_rows
    }
    session_overlap = sorted(development_sessions & holdout_sessions)
    group_overlap = sorted(development_groups & holdout_groups)
    if session_overlap or group_overlap:
        details = []
        if session_overlap:
            details.append("session overlap: " + ", ".join(session_overlap))
        if group_overlap:
            details.append("lineage/route/scenario overlap: " + ", ".join(group_overlap))
        raise SystemExit("Development/holdout leakage: " + "; ".join(details))
    if not holdout_rows:
        raise SystemExit("Holdout manifest has no rows")

    args.output_dir.mkdir(parents=True)
    sealed_manifest = args.output_dir / "manifest.jsonl"
    sealed_manifest.write_bytes(args.holdout_manifest.read_bytes())
    metadata = {
        "schema_version": 1,
        "purpose": "single-use release holdout",
        "development_manifest": str(args.development_manifest.resolve()),
        "development_sessions": sorted(development_sessions),
        "development_split_groups": sorted(development_groups),
        "holdout_sessions": sorted(holdout_sessions),
        "holdout_split_groups": sorted(holdout_groups),
        "holdout_frames": len(holdout_rows),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": digest(args.checkpoint),
        "config": str(args.config.resolve()),
        "config_sha256": digest(args.config),
        "manifest_sha256": digest(sealed_manifest),
        "evaluation": "pending; evaluate exactly once, then retain metrics alongside this file",
    }
    (args.output_dir / "seal.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
