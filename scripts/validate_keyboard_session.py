#!/usr/bin/env python3
import argparse
import bisect
import collections
import json
import statistics
from pathlib import Path


def read_jsonl(path):
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Validate a WD2 keyboard recorder session.")
    parser.add_argument("session", type=Path)
    parser.add_argument("--strict", action="store_true", help="Exit non-zero for data-quality failures.")
    args = parser.parse_args()

    session = args.session
    labels = read_jsonl(session / "labels.jsonl")
    key_events = read_jsonl(session / "key_events.jsonl")
    session_metadata = json.loads((session / "session.json").read_text(encoding="utf-8")) if (session / "session.json").exists() else {}
    frames = sorted((session / "frames").glob("frame_*.jpg"))
    is_hevc = session_metadata.get("image_format") == "hevc"

    print(f"session={session}")
    print(f"storage={'hevc_chunks' if is_hevc else 'jpeg_frames'} frames={len(frames)} labels={len(labels)} key_events={len(key_events)}")
    failures = []
    if not (session / "session.json").exists():
        failures.append("missing_session_json")
    if not is_hevc and len(frames) != len(labels):
        failures.append("frame_label_count_mismatch")

    missing = [
        label["file"]
        for label in labels
        if not (session / label["file"]).exists()
    ]
    print(f"missing_frame_files={len(missing)}")
    if missing[:5]:
        print("missing_examples=" + ", ".join(missing[:5]))

    action_counts = collections.Counter()
    key_counts = collections.Counter()
    steer_conflicts = 0
    frame_receipts = []
    invalid_focus = 0
    invalid_window = 0
    duplicates = 0
    burst_captures = 0
    hashes = collections.Counter()
    non_contiguous_ids = 0
    source_sizes = collections.Counter()

    previous_id = None
    for label in labels:
        action = label["action"]
        action_counts.update({
            f"steer={action['steer']}": 1,
            f"throttle={action['throttle']}": 1,
            f"brake_reverse={action['brake_reverse']}": 1,
            f"handbrake={action['handbrake']}": 1,
        })
        for key, pressed in label["keys"].items():
            if pressed:
                key_counts[key] += 1
        if label["flags"].get("steer_conflict"):
            steer_conflicts += 1
        if not label["flags"].get("focus_valid", True):
            invalid_focus += 1
        if not label["flags"].get("window_valid", True):
            invalid_window += 1
        if label["flags"].get("duplicate_candidate", False):
            duplicates += 1
        if label["flags"].get("burst_capture", False):
            burst_captures += 1
        if label.get("visual_hash"):
            hashes[label["visual_hash"]] += 1
        if "source_width" in label and "source_height" in label:
            source_sizes[(label["source_width"], label["source_height"])] += 1
        if previous_id is not None and label["frame_id"] != previous_id + 1:
            non_contiguous_ids += 1
        previous_id = label["frame_id"]
        frame_receipts.append(label["frame_receipt_ts_ns"])

    print("action_counts=" + json.dumps(dict(sorted(action_counts.items())), sort_keys=True))
    print("pressed_key_frame_counts=" + json.dumps(dict(sorted(key_counts.items())), sort_keys=True))
    print(f"steer_conflict_frames={steer_conflicts}")
    print(f"invalid_focus_frames={invalid_focus}")
    print(f"invalid_window_frames={invalid_window}")
    print(f"duplicate_candidate_frames={duplicates}")
    print(f"burst_capture_frames={burst_captures}")
    print(f"repeated_visual_hashes={sum(count - 1 for count in hashes.values() if count > 1)}")
    print(f"non_contiguous_frame_ids={non_contiguous_ids}")
    if source_sizes:
        print("source_sizes=" + json.dumps({f"{w}x{h}": count for (w, h), count in source_sizes.items()}, sort_keys=True))

    if len(frame_receipts) >= 2:
        gaps_ms = [
            (b - a) / 1_000_000
            for a, b in zip(frame_receipts, frame_receipts[1:])
            if b >= a
        ]
        if gaps_ms:
            p95_gap = statistics.quantiles(gaps_ms, n=20)[18] if len(gaps_ms) >= 20 else max(gaps_ms)
            print(
                "frame_gap_ms="
                f"min={min(gaps_ms):.1f} "
                f"avg={sum(gaps_ms) / len(gaps_ms):.1f} "
                f"p95={p95_gap:.1f} "
                f"max={max(gaps_ms):.1f}"
            )
            target_fps = session_metadata.get("target_fps", 20)
            p95_limit_ms = max(75.0, 1_750.0 / target_fps)
            print(f"p95_frame_gap_limit_ms={p95_limit_ms:.1f}")
            if p95_gap > p95_limit_ms:
                failures.append("p95_frame_gap_above_target_limit")

    # Complete taps shorter than the frame interval are present in raw key events
    # but never appear as a pressed frame label. They need action-horizon labels,
    # not a higher raw-accuracy score.
    observed_by_key = {"W": [], "A": [], "S": [], "D": [], "SPACE": []}
    for label in labels:
        for event_key, label_key in (("W", "w"), ("A", "a"), ("S", "s"), ("D", "d"), ("SPACE", "space")):
            if label["keys"].get(label_key, False):
                observed_by_key[event_key].append(label["frame_receipt_ts_ns"])
    pending_down = {}
    missed_taps = collections.Counter()
    missed_tap_ms = []
    for event in key_events:
        key = event.get("key")
        if key not in observed_by_key:
            continue
        timestamp = event["receipt_ts_ns"]
        if event.get("event") == "down" and not event.get("repeat", False):
            pending_down[key] = timestamp
        elif event.get("event") == "up" and key in pending_down:
            down = pending_down.pop(key)
            times = observed_by_key[key]
            start = bisect.bisect_left(times, down)
            if start == len(times) or times[start] > timestamp:
                missed_taps[key] += 1
                missed_tap_ms.append((timestamp - down) / 1_000_000)
    print("unobserved_complete_taps=" + json.dumps(dict(sorted(missed_taps.items())), sort_keys=True))
    if missed_tap_ms:
        print(f"unobserved_tap_duration_ms=avg={sum(missed_tap_ms)/len(missed_tap_ms):.1f} max={max(missed_tap_ms):.1f}")

    end_path = session / "session_end.json"
    if end_path.exists():
        end = json.loads(end_path.read_text(encoding="utf-8"))
        print("session_end=" + json.dumps(end, sort_keys=True))
        if end.get("failed_frames", 0):
            failures.append("capture_write_failures")
    else:
        print("session_end=missing")
        failures.append("missing_session_end")
    if missing:
        failures.append("missing_frame_files")
    if is_hevc:
        missing_chunk_index = sum(label.get("chunk_frame_index") is None for label in labels)
        print(f"hevc_unique_chunks={len({label.get('file') for label in labels})}")
        print(f"hevc_labels_missing_chunk_frame_index={missing_chunk_index}")
        if missing_chunk_index:
            failures.append("missing_hevc_chunk_frame_index")
    if args.strict and failures:
        print("quality_failures=" + json.dumps(sorted(set(failures))))
        raise SystemExit(1)
    print("quality_failures=" + json.dumps(sorted(set(failures))))


if __name__ == "__main__":
    main()
