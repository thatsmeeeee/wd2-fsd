# WD2 project status — 2026-07-29

Operational status: P0 reproducibility cleanup is complete (`.venv/bin/pytest -q`
= 62 passed, Ruff clean, checkpoint/runtime contract unified). Run ownership and
stale progress files are tracked in [`EXPERIMENT_REGISTRY.md`](EXPERIMENT_REGISTRY.md);
the V7 and V8 no-history development runs are complete. The authoritative
next-step plan is [`ROADMAP_2026-07-26.md`](ROADMAP_2026-07-26.md). Historical
route/screen selector work is complete and remains abstaining; it is not the
next controller branch. Live control remains disabled.

## Current decision

The frozen DINOv3 ConvNeXt Tiny action-only candidate (V9) is complete and
rejected on the existing grouped development/replay contract. It avoids the
previous self-history collapse and clears the nondegeneracy, braking, false-turn
and persistence checks, but its `gated_self` steering-onset F1 is `0.0395`,
below the preregistered `0.05` minimum. Depth Anything, RAFT, a route command
input, recovery collection and additional architecture work remain blocked
pending a focused onset-error audit and a newly registered hypothesis.

Depth Anything V2 Small and RAFT Small are planned offline teachers only. They
will create confidence-masked geometry and motion targets for auxiliary heads;
neither output may be a live policy input. GuardNet is deferred because the
first intended live mode is manually supervised and bounded. Focus, frame
freshness, ActionGate, manual takeover and key release remain mandatory.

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

## V9 foundation-policy result

`artifacts/experiments/v9-dinov3-foundation-seed23/REPORT.json` records the
frozen DINOv3 ConvNeXt Tiny action-only candidate. Its `gated_self` replay has
steering macro-F1 `0.3853`, positive persistence gain `+0.0212`, brake F1
`0.0689`, false-turn rate `0.0215` and neutral rate `0.3116`. The candidate is
nevertheless rejected because steering-onset F1 is `0.0395` (threshold `0.05`).
This is development-only evidence: it does not reopen the consumed holdout or
authorize GuardNet preparation or live control. The follow-up onset audit is
stored beside the run as `v9-steering-onset-audit.json`.

### V9 steering-onset audit

The directional timing audit found 708 labelled steering onsets but only 105
predicted directional onsets. Within a permissive timing window of 6 ticks
early to 12 ticks late (0.8 s late at 7.5 Hz), 643 targets had no
same-direction prediction. Of the 65 matched events, 56 were late and the
median prediction was 5 ticks (about 667 ms) late. Every validation session
shows the same pattern. The action distribution is also strongly asymmetric:
91 predicted left onsets for 375 targets, versus 14 predicted right onsets for
333 targets. The audit's `exact_f1` is intentionally directional, unlike the
existing direction-agnostic gate metric, and is therefore a diagnostic rather
than a replacement promotion threshold.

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
The recorded historical branch was a small, fixed diagnostic for manoeuvre/action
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
branch is therefore justified but is not yet a controller input; subsequent work
is a
vehicle-relative, confidence-aware route-state extractor, followed by its own
feature validation. See [`MINIMAP_ROUTE_INTENT_PROBE.md`](MINIMAP_ROUTE_INTENT_PROBE.md).
The initial fixed-anchor route parser has since been rejected because its
assumed minimap vehicle coordinate misses the active route source in 99.9% of
validation examples; the historical bounded task was player-marker calibration before
any second route-state extractor or V6 preparation. See
[`MINIMAP_ROUTE_STATE_V0.md`](MINIMAP_ROUTE_STATE_V0.md).
The subsequent endpoint-nearest-centre V1 proxy resolves that anchoring issue
in 94.3% of validation examples and shows route direction becomes more
predictive over 2.4–6.0 seconds than at the current key tick. It remains an
intent cue, not a direct control command; route bend-distance/time calibration
is a separate future data audit, not a controller promotion step. See
[`MINIMAP_ROUTE_STATE_V1.md`](MINIMAP_ROUTE_STATE_V1.md).

The 2026-07-22 screen-only branch-affordance audit contains 1,250 human
labels with the minimap blacked out. `left_branch` and `right_branch` mean a
clearly visible separate drivable branch; ordinary curves and lane corrections
are explicitly `follow_current`. A frozen single-frame ImageNet probe fails
leave-one-session-or-route-group-out generalization (left F1 `0.178`, right
F1 `0.068`), so it is not a controller input. The subsequent causal 2-second
screen probe also failed to show a temporal advantage: single-frame macro F1
was `0.354` on the expanded label set, versus `0.326` pooling and `0.330`
causal temporal-conv; shuffle was `0.332`. See
[`CAUSAL_SCREEN_CONTEXT_REPORT.md`](../artifacts/audits/v6-temporal-minimap-route/CAUSAL_SCREEN_CONTEXT_REPORT.md).

## Current route/screen selector evidence

Route intent and current screen affordance were reviewed under the same
`case_id`. The enriched calibration set showed high agreement but is not a
generalization result. The independent random set accepted only 3/150 cases
(2% coverage), demonstrating conservative abstention. The geometry-stratified
set accepted 29/300 cases (9.7% coverage), with left confirmation `27/31`
(87.1%) and right `2/2` (too small). The explicit offline gate is:

```text
accept seek_left  iff route prior = seek_left  and screen = left_branch
accept seek_right iff route prior = seek_right and screen = right_branch
otherwise abstain
```

This is an audit rule, not a learned controller or steering command. The
held-out model-score audit on 180 targeted-right cases accepted `0/180` cases;
the top-2 geometry and causal 15-frame pooling variants were both rejected.
The reusable implementation and score-file contract are documented in
[`OFFLINE_SELECTOR.md`](OFFLINE_SELECTOR.md).

The directional sanity audit found no hardcoded left/right swap: review buttons,
label contracts and score mappings agree. The below-random directional AUC is
therefore treated as a group-shift/representation problem, not fixed by
flipping scores. The route candidate ordering, label prevalence and per-group
separability audits are now complete in
`artifacts/audits/v6-temporal-minimap-route/selector-diagnostics-targeted-right.json`;
they do not identify a measurable repair, so another paired batch remains
blocked.

The exact review commands and decision records are in
[`NEXT_EXPERIMENT_RUNBOOK.md`](NEXT_EXPERIMENT_RUNBOOK.md) and
[`EXPERIMENT_REGISTRY.md`](EXPERIMENT_REGISTRY.md).
No long-running job is authorized to start automatically.

The selector audits are complete and negative/insufficient for a new batch. V7
shows a visual steering signal and no self-history collapse, while V8 passes
the implemented development replay gate but has weak/inconsistent brake-onset
behaviour. These results are the baseline for the foundation-encoder test; they
do not justify more weighting sweeps or a live claim.

Human-gated takeover collection groundwork is prepared in
[`INTERVENTION_REPLAY_PIPELINE.md`](INTERVENTION_REPLAY_PIPELINE.md): it is
offline-only, preserves model actions and observations, supports one idempotent
repeat-mistake marker, and remains deferred until the DINO and route-command
gates pass. Swift-recorder integration remains a separate missing bridge
dependency.

### V7 no-history policy result

The development-only result is recorded at
`artifacts/experiments/v7-no-history-safety-seed23/REPORT.json`: steering
macro-F1 `0.3831`, zero-history gain over persistence `+0.0711`, brake F1
`0.0203`, and brake-onset F1 `0.0234`. The candidate fails the offline gate.

All work retains the 7.5 Hz, 10-observation, stride-1 deployment grid and
grouped route split. A replacement candidate may be frozen only after it has
safe, nondegenerate `gated_self` behaviour. Only then can a new, disjoint
release holdout be sealed and evaluated once.

Do not enlarge to a Transformer or world model, reopen the consumed holdout,
or run extended/unattended driving as a response to this result.
