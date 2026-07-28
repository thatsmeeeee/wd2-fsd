# Next experiment runbook — current offline evidence

Status: **DINOv3 foundation-policy implementation is the next authorized work.**
V8 no-history-brake is complete and is the comparison baseline. The causal
screen probe, paired review batches, score calibration, top-2 geometry
retraining and causal temporal-pooling audit are historical evidence. No long
run is authorized until the DINO experiment has a registered implementation,
config and promotion screen.

## Current decision

The next policy is frozen DINOv3 ConvNeXt Tiny + causal RGB history, with no raw
previous actions. It must be trained and replayed on the existing grouped V4
development split before any teacher model, route-command fusion, recovery
collection or live work. Its action-only result is a decision gate, not a
production candidate.

Depth Anything V2 Small and RAFT Small are offline teachers only. They must not
be concatenated to training/deployment inputs. If the DINO action-only candidate
passes, add one confidence-masked auxiliary target family at a time and compare
against that exact candidate.

## Current evidence commands

The completed review artifacts are historical context:

- `artifacts/annotations/paired-route-branch-150.jsonl` — enriched paired calibration;
- `artifacts/annotations/paired-route-branch-random-150.jsonl` — natural prevalence;
- `artifacts/annotations/paired-route-branch-geometry-300.jsonl` — geometry-stratified validation;
- `artifacts/audits/v6-temporal-minimap-route/GEOMETRY_STRATIFIED_PAIRED_REVIEW.md` — current decision record.

The directional score/label audit identified no measurable selector repair; a
fresh paired batch remains blocked. The selector implementation in
[`OFFLINE_SELECTOR.md`](OFFLINE_SELECTOR.md) remains an abstaining audit, not a
controller input. The Phase 1–3 implementation and promotion contract is now
authoritative in [`ROADMAP_2026-07-26.md`](ROADMAP_2026-07-26.md).

## Completed evidence

The frozen V3 counterfactual audit is complete at
`artifacts/audits/v3-causal-history-2026-07-20/REPORT.md`. It establishes that
V3 is a steering-continuation copycat: last expert action reproduces the full
history result, while steering onset and release are near zero. V3 fine-tuning
and further gate tuning are closed paths.

## Historical Run 1 — causal vision-only screening baseline

**Purpose:** determine whether the existing causal visual context contains a
usable steering/brake signal without expert action history.

Prepared inputs:

- config: `configs/experiments/v4_vision_only_screen.yaml`;
- runner: `scripts/run_v4_vision_only_screen.sh`;
- train data: `manifests/v4-development/train-7p5hz.jsonl`;
- development evaluation: `manifests/v4-development/val-7p5hz.jsonl`;
- model difference: `use_previous_action: false` only.

Everything else stays fixed: seed 23, 7.5 Hz, ten-frame causal context, event
targets, crops, minimap, architecture family, loss heads and six epochs.
Batch size 16 / four loader workers is a runtime-only setting after batch 64
caused excessive image-tensor memory pressure; it is not a model intervention.

When explicitly authorized, run:

```sh
cd /Users/josefjara/Documents/projekty/wd2-controller-gate
OUTPUT_ROOT=artifacts/experiments/v7-no-history-safety-seed23 \
  ./scripts/run_v4_vision_only_screen.sh
```

The runner trains from fresh weights, selects `best_safety.pt` on the development
validation split using steering onset/release, brake/brake-onset, false-turn and
neutral-rate metrics, then writes zero-history and autoregressive `gated_self`
replay metrics. It does not access the consumed release holdout and does not
invoke live control. The active output root is
`artifacts/experiments/v7-no-history-safety-seed23`.

The completed v7 report is a rejection: steering improves over persistence, but
brake behavior is effectively absent. Before another run, fix the training-side
semantic steering metric conversion and use explicitly brake/onset-aware
sampling or positive weighting. Do not interpret the v7 checkpoint as GuardNet
or live evidence.

The corrected run completed in
`configs/experiments/v8_no_history_brake.yaml` and
`scripts/run_v8_no_history_brake.sh`. Its verified report is
`artifacts/experiments/v8-no-history-brake-seed23/REPORT.json`; this remains
development-only evidence and does not authorize live work.

After both replay score files exist, generate the compact decision report:

```sh
PYTHONPATH=src .venv/bin/python scripts/summarize_policy_candidate.py \
  --zero-history artifacts/experiments/v7-no-history-safety-seed23/vision-only-zero.raw.metrics.json \
  --gated-self artifacts/experiments/v7-no-history-safety-seed23/gated-self.raw.metrics.json \
  --output artifacts/experiments/v7-no-history-safety-seed23/REPORT.json
```

Stop and investigate instead of accepting a result if the process fails to
advance batches for several minutes, if it exceeds practical memory, or if it
writes no checkpoint/metrics. Interrupted output directories are marked
`ABORTED.md` and are never comparisons.

### Deferred rare-braking follow-up

If the V8 replay gate fails, consult [`RARE_BRAKING_OFFLINE_POLICY_NOTE.md`](RARE_BRAKING_OFFLINE_POLICY_NOTE.md)
and extend the existing score review before authorizing another training run.
The first review should slice brake onset/continuation/release and hard-brake
events, sweep thresholds against false-brake and cross-control costs, and
check per-session/per-route stability. Do not respond automatically with more
positive weighting or oversampling: those interventions can increase false
brakes and damage calibration, throttle, steering, or neutral behavior.

## Historical Run 2 — score the vision-only result

After Run 1, score only the selected checkpoint against fixed references:

- always-neutral;
- human-target repeat-last;
- V3 expert-history and V3 self-history diagnostic results;
- onset, continuation and release slices;
- false-turn rate, brake-onset recall, neutral rate and switch rate.

The result passes this screening only if it is nondegenerate (not neutral-only,
has nonzero brake behavior where labels require it) and shows useful causal
onset/transition behavior without unacceptable false turns. Frame-level F1
alone cannot pass it.

## Historical Run 3 — future-frame information oracle

**Purpose:** distinguish unavailable causal visual information from timing,
latent intent or label problems. It is explicitly non-deployable.

Prepare it only after reviewing Run 1, using the same vision-only family but
with an offline context that includes future frames. It must have a separate
output root and a name containing `oracle`; it must never be fed to parity or
live promotion tooling.

Interpretation:

| Result | Decision branch |
| --- | --- |
| Causal vision-only has safe onset + continuation | New vision-first policy. |
| Causal holds action but misses onset; oracle helps | Explicit route intent or planner/controller. |
| Oracle greatly beats causal vision | Timestamp audit, intent labels and longer pre-manoeuvre context. |
| Causal vision works open-loop but fails replay | Recovery/perturbation data and rollout-aware training. |
| Neither causal model nor oracle is credible | Label quality, action chunks/manoeuvre labels and multimodal demonstrations. |

## Recorded Run 3 result and next branch

The oracle completed at
[`artifacts/experiments/v4-frame-oracle-final/REPORT.md`](../artifacts/experiments/v4-frame-oracle-final/REPORT.md).
The `future4` oracle is weaker than causal `past14`; it is not evidence for
the proposed anticipation run. Do not use the oracle checkpoint in a
controller.

Before another long training job, prepare exactly one low-cost diagnostic that
separates these alternatives:

1. aggregate raw key events into fixed short manoeuvre/action chunks, or
2. extract a simple explicit state from minimap route direction and ego-motion.

Pre-register its target, split, metrics and promotion rule before running it.

The selected primary preparation is the four-tick causal action-chunk screen;
the minimap/ego-motion work remains a separate data audit. See
[`NEXT_LONG_RUN_PREP.md`](NEXT_LONG_RUN_PREP.md) for the exact commands and
promotion boundaries.

## Explicit prohibitions

- no V3 fine-tune or gate retuning;
- no generic Transformer/larger-GRU/modality-loss sweep; the only permitted
  new representation work is the staged DINO then one-teacher-at-a-time plan;
- no DAgger-like collection or live autonomy run;
- no access to the consumed V3 release holdout;

## Historical bounded data action — repeated causal sequence review

The causal screen-context probe is recorded as a negative diagnostic in
`artifacts/audits/v6-temporal-minimap-route/CAUSAL_SCREEN_CONTEXT_REPORT.md`.
The historical follow-up was a small, independent 150-case review. Each card shows 15
causal frames (2 seconds at 7.5 Hz), with the current frame outlined in red;
the minimap is blacked out and prior labels are excluded. The existing review
buttons remain the human affordance contract (`follow_current`, `left_branch`,
`right_branch`, `multiple_complex`, `blocked_recovery`, `uncertain`).

Prepare the queue without opening the UI:

```sh
cd /Users/josefjara/Documents/projekty/wd2-controller-gate
./scripts/run_branch_affordance_temporal_review_150.sh --prepare-only
```

After inspecting the generated queue, run the same command without
`--prepare-only` to open the macOS review window. It writes answers to
`artifacts/annotations/screen-branch-affordance-temporal-150.jsonl`.

For the paired route/screen review on those same 150 cases:

```sh
./scripts/run_paired_route_branch_review.sh --prepare-only
./scripts/run_paired_route_branch_review.sh
```

The reviewer asks route hint first from the minimap, then current visible
branch from the red-framed causal screen context, and writes both labels under
one `case_id` to `artifacts/annotations/paired-route-branch-150.jsonl`.
- no automatic long-running training.
