# Next experiment runbook — prepared, not running

Status: **no long-running job is authorized or active**. This document prepares
the next evidence-gated steps; each run requires an explicit user start.

## Completed evidence

The frozen V3 counterfactual audit is complete at
`artifacts/audits/v3-causal-history-2026-07-20/REPORT.md`. It establishes that
V3 is a steering-continuation copycat: last expert action reproduces the full
history result, while steering onset and release are near zero. V3 fine-tuning
and further gate tuning are closed paths.

## Run 1 — causal vision-only screening baseline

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
OUTPUT_ROOT=artifacts/experiments/v4-vision-only-screen-seed23-final \
  ./scripts/run_v4_vision_only_screen.sh
```

The runner trains from fresh weights, selects `best_macro_f1.pt` only on the
development validation split, then writes raw zero-history replay metrics. It
does not access the consumed release holdout and does not invoke live control.

Stop and investigate instead of accepting a result if the process fails to
advance batches for several minutes, if it exceeds practical memory, or if it
writes no checkpoint/metrics. Interrupted output directories are marked
`ABORTED.md` and are never comparisons.

## Run 2 — score the vision-only result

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

## Run 3 — future-frame information oracle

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

## Explicit prohibitions until a branch is recorded

- no V3 fine-tune or gate retuning;
- no Transformer/larger GRU/modality-loss sweep;
- no DAgger-like collection or live autonomy run;
- no access to the consumed V3 release holdout;
- no automatic long-running training.
