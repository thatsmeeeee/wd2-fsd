# ActionGate development calibration — preregistered 2026-07-19

This plan was written before running the corrected component-confidence sweep.
It uses only `manifests/v4-development/val-7p5hz.jsonl`. The consumed release
holdout is out of scope and must remain sealed.

## Fixed experiment

- Models: frozen V3 candidate and the already-trained history-only V4 baseline.
- History modes: `expert` and `gated_self`.
- Confidence candidates: `0.50`, `0.60`, `0.70`, `0.80`, `0.85`.
- Maximum same-direction steering hold: 6 ticks for every candidate.
- Complete-action confidence: minimum of selected steering-class softmax,
  selected throttle-state confidence and selected brake-state confidence. For
  a binary pedal decision, key-up confidence is `1 - sigmoid(logit)`.
- Report both raw and post-gate steering macro-F1, gain over persistence,
  brake F1, false-turn rate, session-aware steering switches/minute, steering
  run lengths, neutral-action rate and confidence/logit distributions.

`gated_self` remains an offline action-history simulation. Its future images
still come from the human recording and it is not a closed-loop result.

## Eligibility and selection rule

V3 `gated_self` is the primary calibration mode. A threshold is rejected as
degenerate if any of these holds on the combined development evaluation:

1. neutral/no-pedal output occupies at least 99.5% of scored ticks;
2. predicted steering switch rate is below 10% of target steering switch rate;
3. brake F1 is zero while the development set contains positive brake labels.

It is also rejected if, in V3 `expert`, post-gate steering macro-F1 or brake F1
drops by more than `0.02` from that threshold run's raw output, or post-gate
false-turn rate rises by more than `0.005`.

Among eligible thresholds, selection is lexicographic:

1. highest V3 `gated_self` steering macro-F1;
2. among candidates within `0.01` of the best steering F1, highest brake F1;
3. among candidates also within `0.01` of the best brake F1, lowest false-turn
   rate;
4. if still tied, choose the higher confidence threshold.

The history-only baseline is a diagnostic control and cannot select the V3
gate. If no threshold is eligible, no gate configuration is promoted and the
result is a training/protocol decision rather than permission for live use.

## Recorded outcome after the sweep

No threshold was eligible. Even at `0.50`, V3 `gated_self` was 99.73% neutral,
switched steering `0.40/min` versus target `57.09/min`, and had brake F1 `0`.
The immutable decision payload and full tables are in
`artifacts/parity/gate-calibration-v4/calibration_summary.json` and
`artifacts/parity/gate-calibration-v4/REPORT.md`. No V3 live smoke test or
V2–V6 ablation interpretation is authorized by this result.
