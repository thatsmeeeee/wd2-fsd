#!/usr/bin/env python3
"""Decode a recorder HEVC-chunk session into the JPEG layout used by training.

The source session is never modified.  The derived session preserves its
labels, timestamps and key events while replacing each chunk/frame reference
with an ordinary ``frames/frame_XXXXXX.jpg`` path.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()

    source = args.session.resolve()
    metadata = json.loads((source / "session.json").read_text(encoding="utf-8"))
    if metadata.get("image_format") != "hevc":
        raise SystemExit("Source session is not an HEVC chunk session")
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite output session: {args.output}")
    labels = read_jsonl(source / "labels.jsonl")
    if any(label.get("storage") != "hevc" for label in labels):
        raise SystemExit("Every HEVC label must have storage=hevc")

    by_chunk: dict[str, list[dict]] = defaultdict(list)
    for label in labels:
        if label.get("chunk_frame_index") is None:
            raise SystemExit("HEVC label is missing chunk_frame_index")
        by_chunk[label["file"]].append(label)

    output = args.output.resolve()
    frames_dir = output / "frames"
    frames_dir.mkdir(parents=True)
    (output / "diagnostics").mkdir()
    with tempfile.TemporaryDirectory(prefix="wd2-hevc-materialize-") as temporary:
        temporary_dir = Path(temporary)
        for chunk_file, chunk_labels in sorted(by_chunk.items()):
            chunk_path = source / chunk_file
            if not chunk_path.exists():
                raise SystemExit(f"Missing HEVC chunk: {chunk_path}")
            decoded = temporary_dir / f"decoded-{len(list(temporary_dir.iterdir()))}"
            decoded.mkdir()
            result = subprocess.run(
                [args.ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(chunk_path),
                 "-vsync", "0", str(decoded / "frame_%06d.jpg")],
                text=True,
                capture_output=True,
            )
            if result.returncode:
                raise SystemExit(result.stderr.strip() or f"ffmpeg failed for {chunk_path}")
            for label in chunk_labels:
                decoded_path = decoded / f"frame_{int(label['chunk_frame_index']) + 1:06d}.jpg"
                if not decoded_path.exists():
                    raise SystemExit(
                        f"Chunk {chunk_file} has no decoded frame {label['chunk_frame_index']}"
                    )
                target_name = f"frame_{int(label['frame_id']):06d}.jpg"
                shutil.copyfile(decoded_path, frames_dir / target_name)
                label["source_storage"] = "hevc"
                label["source_chunk_file"] = label["file"]
                label["source_chunk_frame_index"] = label["chunk_frame_index"]
                label["storage"] = "jpeg"
                label["file"] = f"frames/{target_name}"
                label["chunk_frame_index"] = None

    metadata["image_format"] = "jpeg"
    metadata["materialized_from_session"] = str(source)
    metadata["materialized_from_format"] = "hevc"
    (output / "session.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(source / "key_events.jsonl", output / "key_events.jsonl")
    if (source / "session_end.json").exists():
        shutil.copyfile(source / "session_end.json", output / "session_end.json")
    with (output / "labels.jsonl").open("w", encoding="utf-8") as handle:
        for label in labels:
            handle.write(json.dumps(label, sort_keys=True) + "\n")
    print(json.dumps({"source": str(source), "output": str(output), "frames": len(labels)}))


if __name__ == "__main__":
    main()
