# WD2 project status — 2026-07-23

Operational status: P0 reproducibility cleanup is complete (`pytest -q` = 52
passed, Ruff clean, checkpoint/runtime contract unified). Run ownership and
stale progress files are tracked in [`EXPERIMENT_REGISTRY.md`](EXPERIMENT_REGISTRY.md);
no long-running job is active. The next authorized bounded experiment is the
causal 1–2 second screen-context branch-affordance probe.

## Current reference model

The frozen reference remains
[`v3-candidate-2026-07-15`](../artifacts/releases/v3-candidate-2026-07-15/):
the `denser_history` V3 recipe, seed 23, epoch 5. Its historical open-loop
results remain recorded, but it is now an **offline-only reference**.

| Evaluation | Steering macro-F1 | Repeat-last | Gain |
| --- | ---: | ---: | ---: |
| Historical V2 benchmark | 0.7855 | 0.7753 | +0.0102 |
| Consumed clean holdout | 0.7314 | 0.7197 | +0.0117 |

The clean holdout remains sealed and was not used during the P0 investigation.
No V3 live smoke test is currently authorized.

## P0 ActionGate result

The original parity run mixed three implementation/protocol problems:

1. ActionGate received only maximum steering softmax, although its decision
   releases or applies steering and both pedal keys together.
2. The evaluators ignored configured `target_mode: event` when writing score
   targets; V3 expert history also used held actions instead of event targets.
3. aggregate transition/run/switch metrics crossed session boundaries and
   included real-time gaps between recordings.

These are fixed. Complete-action confidence is now the minimum selected-state
confidence across steering, throttle and brake. A binary key-up decision uses
`1 - sigmoid(logit)`. Parity targets and expert history honor the configured
event labels, logs include all logits/probabilities/confidence components, and
sequence metrics are segmented by session. Regression coverage is in
`tests/test_action_gate.py`, `tests/test_deployment_parity_score.py` and
`tests/test_parity_contract.py`; the suite passes `52` tests.

The corrected audit also overturns the initial causal explanation: at the old
`0.85` threshold, V3 `gated_self` proposed a neutral action on 99.95% of ticks
and its complete-action confidence median was `0.9610`. Gate rejection was not
the primary source of the collapse; the model had already entered a confident
all-zero-history attractor.

## Development calibration

The threshold candidates and selection rule were preregistered in
[`GATE_CALIBRATION_PLAN.md`](GATE_CALIBRATION_PLAN.md). All candidates failed.

| Threshold | V3 history | Post-gate steer F1 | Brake F1 | Switch/min | Target switch/min | Neutral rate |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.50 | expert | 0.6130 | 0.5957 | 59.90 | 57.09 | 0.4753 |
| 0.50 | `gated_self` | 0.3151 | 0.0000 | 0.40 | 57.09 | 0.9973 |
| 0.60 | `gated_self` | 0.3126 | 0.0000 | 0.32 | 57.09 | 0.9984 |
| 0.70 | `gated_self` | 0.3128 | 0.0000 | 0.16 | 57.09 | 0.9995 |
| 0.80 | `gated_self` | 0.3120 | 0.0000 | 0.00 | 57.09 | 1.0000 |
| 0.85 | `gated_self` | 0.3120 | 0.0000 | 0.00 | 57.09 | 1.0000 |

The full raw/post-gate table, confidence percentiles and rejection reasons are
in [`artifacts/parity/gate-calibration-v4/REPORT.md`](../artifacts/parity/gate-calibration-v4/REPORT.md)
and `calibration_summary.json`.

The corrected V0–V6 suite was also rerun at `0.50`, strictly as a diagnostic
lower bound. Its report is
[`artifacts/parity/v4-development-corrected-t050/REPORT.md`](../artifacts/parity/v4-development-corrected-t050/REPORT.md).
Because primary V1 is still degenerate, V2–V6 must not be interpreted as
evidence for or against scene, minimap or history value.

## Decision B and next work

No gate threshold is promoted. V3 does not proceed to shadow-to-live smoke
testing. The earlier V3 history-dropout fine-tune is also a rejected path; it
did not solve the self-history failure. Before any new candidate is trained,
the frozen V3 Phase-A audit was completed; its result is in
[`artifacts/audits/v3-causal-history-2026-07-20/REPORT.md`](../artifacts/audits/v3-causal-history-2026-07-20/REPORT.md).
It confirms a steering-continuation copycat shortcut: repeated last expert
action matches full expert history (`0.6221` vs `0.6211` steering F1), while
expert-history onset F1 is only `0.0108`. The causal vision-only screening is
also complete at
[`artifacts/experiments/v4-vision-only-screen-seed23-final/REPORT.md`](../artifacts/experiments/v4-vision-only-screen-seed23-final/REPORT.md):
it has a real visual signal (`+0.0711` over repeat-last) but is unsafe and
weak on onsets/braking, so it is not promotable. The explicitly
non-deployable future-frame oracle is complete at
[`artifacts/experiments/v4-frame-oracle-final/REPORT.md`](../artifacts/experiments/v4-frame-oracle-final/REPORT.md).
It is a negative diagnostic: `future4` is worse than causal `past14` on
steering macro-F1 (`0.3882` vs `0.3981`), transition F1 (`0.0869` vs
`0.1476`), false turns (772 vs 654), brake F1 (`0.0000` vs `0.0108`) and
switch rate. It therefore does not authorize automatic anticipation training.
The recorded next branch is a small, fixed diagnostic for manoeuvre/action
chunks versus explicit minimap-route or ego-motion state, before any further
controller run. The prepared V5 action-chunk screen and the separate
visual-motion audit are documented in
[`NEXT_LONG_RUN_PREP.md`](NEXT_LONG_RUN_PREP.md); neither is running.

The V5 action-chunk screen subsequently completed but did not improve the V4
screen (`0.3786` at t versus `0.3831`). The causal minimap route-observability
audit then found the active cyan navigation cue in about 98% of train and
validation frames. Its grouped validation feature-quality probe is above the
always-none baseline (`0.4205` versus `0.2559` macro-F1) across all four
sessions, but its raw route-mask geometry over-predicts left turns. The route
branch is therefore justified but is not yet a controller input: next is a
vehicle-relative, confidence-aware route-state extractor, followed by its own
feature validation. See [`MINIMAP_ROUTE_INTENT_PROBE.md`](MINIMAP_ROUTE_INTENT_PROBE.md).
The initial fixed-anchor route parser has since been rejected because its
assumed minimap vehicle coordinate misses the active route source in 99.9% of
validation examples; the next bounded task is player-marker calibration before
any second route-state extractor or V6 preparation. See
[`MINIMAP_ROUTE_STATE_V0.md`](MINIMAP_ROUTE_STATE_V0.md).
The subsequent endpoint-nearest-centre V1 proxy resolves that anchoring issue
in 94.3% of validation examples and shows route direction becomes more
predictive over 2.4–6.0 seconds than at the current key tick. It is therefore
an intent cue, not a direct control command; next is route bend-distance/time
calibration before a V6 ablation. See [`MINIMAP_ROUTE_STATE_V1.md`](MINIMAP_ROUTE_STATE_V1.md).

The 2026-07-22 screen-only branch-affordance audit contains 1,250 human
labels with the minimap blacked out. `left_branch` and `right_branch` mean a
clearly visible separate drivable branch; ordinary curves and lane corrections
are explicitly `follow_current`. A frozen single-frame ImageNet probe fails
leave-one-session-or-route-group-out generalization (left F1 `0.178`, right
F1 `0.068`), so it is not a controller input. The next bounded visual branch
diagnostic is causal 1–2 second screen context, still without minimap pixels,
not another reinterpretation of recorded A/D keys. See
[`TEMPORAL_MINIMAP_ROUTE_PLAN.md`](TEMPORAL_MINIMAP_ROUTE_PLAN.md).

The exact prepared commands, runtime stop conditions and resulting decision
branches are in [`NEXT_EXPERIMENT_RUNBOOK.md`](NEXT_EXPERIMENT_RUNBOOK.md).
No long-running job is authorized to start automatically.

All work retains the 7.5 Hz, 10-observation, stride-1 deployment grid and
grouped route split. A replacement candidate may be frozen only after it has
safe, nondegenerate `gated_self` behaviour. Only then can a new, disjoint
release holdout be sealed and evaluated once.

Do not enlarge to a Transformer, reopen the consumed holdout, or run an
extended/live autonomy test as a response to this result.
