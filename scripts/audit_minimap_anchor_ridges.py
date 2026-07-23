#!/usr/bin/env python3
"""Audit top-K smooth cyan ridges rooted at the locked minimap anchor.

This is E1 extraction only. It does not use A/D events and it intentionally
does not force a forward/backward route orientation. Human geometry labels are
used only to stratify diagnostic overlays after extraction.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from wd2_controller.data import crop_minimap, read_jsonl
from wd2_controller.minimap_route import MINIMAP_BOX, route_colour_likelihood


ANCHOR = (0.45, 0.51)
GRID_SIZE = 64
ANGLE_COUNT = 64
RADII = np.arange(4, 25, dtype=np.float64)
RESAMPLED_POINT_COUNT = 16
BEND_THRESHOLD_RADIANS = np.deg2rad(15.0)
WEAK_EVIDENCE_THRESHOLD = 0.05
TANGENT_HALF_WINDOW = 3


def sample_bilinear(values: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Sample a 2-D array at clipped floating-point coordinates."""
    height, width = values.shape
    xs = np.clip(xs, 0, width - 1)
    ys = np.clip(ys, 0, height - 1)
    x0, y0 = xs.astype(int), ys.astype(int)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    dx, dy = xs - x0, ys - y0
    top = values[y0, x0] * (1 - dx) + values[y0, x1] * dx
    bottom = values[y1, x0] * (1 - dx) + values[y1, x1] * dx
    return top * (1 - dy) + bottom * dy


def resample_polyline(points: np.ndarray, count: int = RESAMPLED_POINT_COUNT) -> np.ndarray:
    """Resample a polyline uniformly by arc length without changing its orientation."""
    if count < 2:
        raise ValueError("count must be at least two")
    if len(points) == 0:
        return np.zeros((count, 2), dtype=np.float64)
    if len(points) == 1:
        return np.repeat(points.astype(np.float64), count, axis=0)
    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    distances = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    if distances[-1] <= 1e-9:
        return np.repeat(points[:1].astype(np.float64), count, axis=0)
    targets = np.linspace(0.0, distances[-1], count)
    return np.column_stack(
        [np.interp(targets, distances, points[:, axis]) for axis in range(2)]
    )


def longest_true_run(values: np.ndarray) -> int:
    """Return the longest contiguous run of true values."""
    longest = current = 0
    for value in values:
        current = current + 1 if bool(value) else 0
        longest = max(longest, current)
    return longest


def candidate_geometry(candidate: dict[str, object]) -> dict[str, object]:
    """Convert one ridge into continuous, anchor-relative path features."""
    points = np.asarray(candidate["points"], dtype=np.float64)
    resampled = resample_polyline(points)
    anchor = np.array(
        [ANCHOR[0] * (GRID_SIZE - 1), ANCHOR[1] * (GRID_SIZE - 1)], dtype=np.float64
    )
    relative = (resampled - anchor) / float(RADII[-1])
    segments = np.diff(resampled, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    tangent_vectors = np.stack(
        [
            resampled[min(len(resampled) - 1, index + TANGENT_HALF_WINDOW)]
            - resampled[max(0, index - TANGENT_HALF_WINDOW)]
            for index in range(len(resampled))
        ]
    )
    tangent_lengths = np.linalg.norm(tangent_vectors, axis=1)
    tangents = tangent_vectors / np.maximum(tangent_lengths[:, None], 1e-9)
    tangent_angles = np.unwrap(np.arctan2(tangents[:, 1], tangents[:, 0]))
    signed_turns = np.diff(tangent_angles)
    cumulative_turn = np.concatenate(([0.0], np.cumsum(signed_turns)))
    path_length = float(lengths.sum())
    chord_length = float(np.linalg.norm(resampled[-1] - resampled[0]))
    bent = np.flatnonzero(np.abs(cumulative_turn) >= BEND_THRESHOLD_RADIANS)
    if len(bent):
        arc_distances = np.concatenate(([0.0], np.cumsum(lengths)))
        first_bend_distance = float(arc_distances[int(bent[0])] / max(path_length, 1e-9))
    else:
        first_bend_distance = 1.0
    evidence = np.asarray(candidate["sample_evidence"], dtype=np.float64)
    return {
        "anchor_relative_points": relative.tolist(),
        "tangent_cos": tangents[:, 0].tolist(),
        "tangent_sin": tangents[:, 1].tolist(),
        "signed_turn_increments": signed_turns.tolist(),
        "cumulative_signed_turn_radians": float(cumulative_turn[-1]),
        "absolute_turn_radians": float(np.abs(signed_turns).sum()),
        "first_bend_distance_fraction": first_bend_distance,
        "straightness": chord_length / max(path_length, 1e-9),
        "path_length_grid_pixels": path_length,
        "path_likelihood": float(candidate["mean_evidence"]),
        "weak_evidence_fraction": float(np.mean(evidence < WEAK_EVIDENCE_THRESHOLD)),
        "longest_weak_gap_fraction": float(
            longest_true_run(evidence < WEAK_EVIDENCE_THRESHOLD) / max(len(evidence), 1)
        ),
    }


def ridge_geometry(candidates: list[dict[str, object]]) -> dict[str, object]:
    """Describe top-K ridge geometry and continuous branch ambiguity."""
    paths = [candidate_geometry(candidate) for candidate in candidates]
    result: dict[str, object] = {"paths": paths, "candidate_count": len(candidates)}
    if not candidates:
        result.update(
            {
                "top1_top2_score_margin": 0.0,
                "top1_top2_initial_angle_separation_radians": 0.0,
                "branch_score_similarity": 1.0,
            }
        )
        return result
    if len(candidates) == 1:
        result.update(
            {
                "top1_top2_score_margin": float(candidates[0]["score"]),
                "top1_top2_initial_angle_separation_radians": 0.0,
                "branch_score_similarity": 0.0,
            }
        )
        return result
    first_score, second_score = (float(candidate["score"]) for candidate in candidates[:2])
    first_angle, second_angle = (
        float(candidate["initial_angle_radians"]) for candidate in candidates[:2]
    )
    margin = first_score - second_score
    score_scale = abs(first_score) + abs(second_score)
    result.update(
        {
            "top1_top2_score_margin": margin,
            "top1_top2_initial_angle_separation_radians": float(
                abs(np.angle(np.exp(1j * (first_angle - second_angle))))
            ),
            "branch_score_similarity": float(1.0 - np.clip(abs(margin) / max(score_scale, 1e-9), 0.0, 1.0)),
        }
    )
    return result


def ridge_candidates(values: np.ndarray, *, top_k: int = 2) -> list[dict[str, object]]:
    """Trace diverse smooth radial ridges from the anchor through soft cyan."""
    height, width = values.shape
    anchor = np.array([ANCHOR[0] * (width - 1), ANCHOR[1] * (height - 1)])
    angles = np.linspace(-np.pi, np.pi, ANGLE_COUNT, endpoint=False)
    sin, cos = np.sin(angles), np.cos(angles)
    evidence = np.empty((len(RADII), ANGLE_COUNT), dtype=np.float64)
    for index, radius in enumerate(RADII):
        evidence[index] = sample_bilinear(values, anchor[0] + radius * cos, anchor[1] + radius * sin)
    offsets = np.arange(-3, 4)
    penalties = 0.12 * np.abs(offsets)
    seeds: list[int] = []
    for seed in evidence[0].argsort()[::-1]:
        if all(min(abs(int(seed) - other), ANGLE_COUNT - abs(int(seed) - other)) >= 6 for other in seeds):
            seeds.append(int(seed))
        if len(seeds) == 8:
            break
    candidates: list[dict[str, object]] = []
    for seed in seeds:
        scores = np.full(ANGLE_COUNT, -np.inf)
        scores[seed] = evidence[0, seed]
        backpointers = []
        for radius_index in range(1, len(RADII)):
            # Each row is the prior score for every destination under one
            # angular offset; only eight diverse local seeds are traced.
            alternatives = np.stack(
                [np.roll(scores, int(offset)) - penalty for offset, penalty in zip(offsets, penalties)]
            )
            best = alternatives.argmax(axis=0)
            previous = (np.arange(ANGLE_COUNT) - offsets[best]) % ANGLE_COUNT
            scores = alternatives[best, np.arange(ANGLE_COUNT)] + evidence[radius_index]
            backpointers.append(previous.astype(int))
        endpoint = int(scores.argmax())
        indices = [endpoint]
        for previous in reversed(backpointers):
            indices.append(int(previous[indices[-1]]))
        indices.reverse()
        path_angles = angles[np.asarray(indices)]
        unwrapped = np.unwrap(path_angles)
        points = np.column_stack((anchor[0] + RADII * np.cos(path_angles), anchor[1] + RADII * np.sin(path_angles)))
        sample_evidence = evidence[np.arange(len(RADII)), indices]
        candidates.append(
            {
                "score": float(scores[endpoint] / len(RADII)),
                "mean_evidence": float(sample_evidence.mean()),
                "total_turn_radians": float(unwrapped[-1] - unwrapped[0]),
                "initial_angle_radians": float(path_angles[0]),
                "sample_evidence": sample_evidence,
                "points": points,
            }
        )
    candidates.sort(key=lambda candidate: float(candidate["score"]), reverse=True)
    selected: list[dict[str, object]] = []
    for candidate in candidates:
        initial = float(candidate["initial_angle_radians"])
        distinct = all(
            abs(np.angle(np.exp(1j * (initial - float(other["initial_angle_radians"])))) ) >= np.pi / 3
            for other in selected
        )
        if distinct:
            selected.append(candidate)
        if len(selected) == top_k:
            break
    return selected


def extract(image_path: str) -> tuple[Image.Image, list[dict[str, object]]]:
    with Image.open(image_path) as image:
        minimap = crop_minimap(image, MINIMAP_BOX).convert("RGB")
    softened = minimap.filter(ImageFilter.GaussianBlur(radius=0.8)).resize((GRID_SIZE, GRID_SIZE), Image.Resampling.BILINEAR)
    return minimap, ridge_candidates(route_colour_likelihood(softened))


def draw_overlay(minimap: Image.Image, candidates: list[dict[str, object]], label: str) -> Image.Image:
    image = minimap.resize((408, 476), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)
    anchor = (ANCHOR[0] * (image.width - 1), ANCHOR[1] * (image.height - 1))
    draw.ellipse((anchor[0] - 8, anchor[1] - 8, anchor[0] + 8, anchor[1] + 8), outline="orange", width=3)
    colours = ("lime", "yellow")
    for candidate, colour in zip(candidates, colours):
        points = np.asarray(candidate["points"])
        scaled = [(float(x) / (GRID_SIZE - 1) * 407, float(y) / (GRID_SIZE - 1) * 475) for x, y in points]
        draw.line(scaled, fill=colour, width=4)
    draw.rectangle((0, 0, 408, 25), fill="black")
    score_text = "  ".join(f"{float(candidate['score']):.2f}" for candidate in candidates)
    draw.text((5, 5), f"human={label} ridge={score_text}", fill="white")
    return image


def contact_sheet(samples: list[tuple[dict, Image.Image, list[dict[str, object]]]], output: Path) -> None:
    if not samples:
        return
    columns, width, height = 4, 408, 476
    rows = (len(samples) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * width, rows * height), "black")
    for index, (record, minimap, candidates) in enumerate(samples):
        sheet.paste(draw_overlay(minimap, candidates, record["human_route_geometry"]), ((index % columns) * width, (index // columns) * height))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human-labels", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--features-output", type=Path)
    parser.add_argument("--contact-sheet", type=Path, required=True)
    parser.add_argument("--samples-per-label", type=int, default=8)
    args = parser.parse_args()
    rows = {f"{row['session_id']}:{row['frame_id']}": row for row in read_jsonl(args.manifest)}
    labels = read_jsonl(args.human_labels)
    per_label = collections.Counter()
    evidence_by_label: dict[str, list[float]] = collections.defaultdict(list)
    turn_by_label: dict[str, list[float]] = collections.defaultdict(list)
    scalar_features_by_label: dict[str, dict[str, list[float]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    feature_rows: list[dict[str, object]] = []
    samples: dict[str, list[tuple[dict, Image.Image, list[dict[str, object]]]]] = collections.defaultdict(list)
    for record in labels:
        row = rows[record["case_id"]]
        minimap, candidates = extract(row["absolute_file"])
        label = record["human_route_geometry"]
        per_label[label] += 1
        if candidates:
            evidence_by_label[label].append(float(candidates[0]["mean_evidence"]))
            turn_by_label[label].append(float(candidates[0]["total_turn_radians"]))
        geometry = ridge_geometry(candidates)
        feature_rows.append(
            {
                "case_id": record["case_id"],
                "session_id": record["session_id"],
                "route_id": record["route_id"],
                "frame_id": record["frame_id"],
                "observation_timestamp_ns": record["observation_timestamp_ns"],
                "human_route_geometry": label,
                "ridge_geometry": geometry,
            }
        )
        if geometry["paths"]:
            first_path = geometry["paths"][0]
            for name in (
                "cumulative_signed_turn_radians",
                "absolute_turn_radians",
                "first_bend_distance_fraction",
                "straightness",
                "path_likelihood",
                "weak_evidence_fraction",
                "longest_weak_gap_fraction",
            ):
                scalar_features_by_label[label][name].append(float(first_path[name]))
        for name in (
            "top1_top2_score_margin",
            "top1_top2_initial_angle_separation_radians",
            "branch_score_similarity",
        ):
            scalar_features_by_label[label][name].append(float(geometry[name]))
        if len(samples[label]) < args.samples_per_label:
            samples[label].append((record, minimap, candidates))
    ordered = [sample for label in sorted(samples) for sample in samples[label]]
    contact_sheet(ordered, args.contact_sheet)
    payload = {
        "status": "extractor_only_diagnostic",
        "input": "current minimap and train-locked anchor only; no action labels or future frames",
        "extractor": "top-2 smooth radial cyan ridges on a 64x64 soft likelihood map",
        "human_label_distribution": dict(per_label),
        "top_ridge_summary_by_human_label": {
            label: {
                "count": len(evidence_by_label[label]),
                "mean_evidence": float(np.mean(evidence_by_label[label])) if evidence_by_label[label] else 0.0,
                "mean_total_turn_radians": float(np.mean(turn_by_label[label])) if turn_by_label[label] else 0.0,
            }
            for label in sorted(per_label)
        },
        "continuous_feature_means_by_human_label": {
            label: {
                name: float(np.mean(values)) if values else 0.0
                for name, values in sorted(scalar_features_by_label[label].items())
            }
            for label in sorted(per_label)
        },
        "feature_contract": {
            "path_points": RESAMPLED_POINT_COUNT,
            "coordinates": "anchor-relative and normalized by maximum sampled radius",
            "orientation": "extractor candidate orientation is retained; forward/back is not inferred",
            "bend_threshold_radians": float(BEND_THRESHOLD_RADIANS),
            "tangent_half_window_points": TANGENT_HALF_WINDOW,
            "weak_evidence_threshold": WEAK_EVIDENCE_THRESHOLD,
            "labels_are_input": False,
        },
        "features_output": str(args.features_output) if args.features_output else None,
        "contact_sheet": str(args.contact_sheet),
        "next_gate": (
            "Run a grouped train-only human-geometry probe over these features. Do not use development-validation "
            "or connect the extractor to the controller."
        ),
    }
    if args.features_output:
        args.features_output.parent.mkdir(parents=True, exist_ok=True)
        with args.features_output.open("w", encoding="utf-8") as handle:
            for row in feature_rows:
                handle.write(json.dumps(row) + "\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
