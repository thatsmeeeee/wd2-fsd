# V9 steering-onset review

Use `artifacts/experiments/v9-dinov3-foundation-seed23/v9-onset-review-queue.json`.
Each case contains a 2.0-second pre-onset and 0.8-second post-onset RGB frame
sequence. The queue is balanced round-robin across left/right targets and the
four validation sessions; it is not ranked by confidence or loss.

For each case, watch the sequence in order before reading the target direction.
Choose exactly one primary category:

| Category | Meaning | Implication |
| --- | --- | --- |
| `visually_anticipatable` | A stable, visible road/junction cue supports the labelled turn before its event tick. | A causal RGB/onset representation or training-target hypothesis is plausible. |
| `route_or_minimap_dependent` | The turn is not visually clear until the target tick, but the route/minimap cue gives useful advance notice. | Route-state extraction is the relevant separate hypothesis. |
| `label_timing_or_tap_artifact` | The target is a brief correction, repeated tap, delayed annotation, or has no stable observable onset. | Revisit event/offset labels before changing the policy. |
| `ambiguous_or_occluded` | HUD, camera motion, traffic, occlusion, or low image quality prevents a reliable judgment. | Exclude from a visual-policy claim; consider data quality/coverage. |

Then record review confidence (`high`, `medium`, or `low`) and one sentence of
evidence. Do not add a controller label, infer game telemetry, or use the
review set as training data. The result selects one next registered hypothesis;
it does not relax V9's rejected gate.

Build or refresh the queue:

```sh
PYTHONPATH=src .venv/bin/python scripts/build_v9_onset_review_queue.py \
  --log artifacts/experiments/v9-dinov3-foundation-seed23/gated_self.jsonl \
  --manifest manifests/v4-development/val-7p5hz.jsonl \
  --output artifacts/experiments/v9-dinov3-foundation-seed23/v9-onset-review-queue.json
```

Launch the native macOS review app after the queue exists. It prepares cached
six-frame cards on the first launch, writes one append-only answer per case and
resumes automatically after closing the window:

```sh
./scripts/run_v9_onset_review.sh
```

Use `V`, `R`, `L` or `U` to classify a case. The answers are saved to
`artifacts/annotations/v9-onset-human-review.jsonl`.

The first generic onset queue is now closed after the initial review showed it
was dominated by local corrections. Use the stricter manoeuvre-enriched queue
instead; it requires at least three same-direction target onsets within the
following two seconds and has a separate output file:

```sh
./scripts/run_v9_maneuver_review.sh
```
