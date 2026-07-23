# Model card — V3 candidate 2026-07-15

## Identity

- Checkpoint: `artifacts/releases/v3-candidate-2026-07-15/model.pt`
- Recipe: V3 `denser_history`; confirmation seed 23; epoch 5.
- Checkpoint SHA-256:
  `889f6dd4b9791ab346884a67b8e968c26a1b6ec8a010906bccc0d94a5b958bee`
- Resolved config SHA-256:
  `0662877393e31a06b73c546b659ff46003441e893c7facd845a4871f777854a6`

## Input and output

The policy consumes ten recent RGB scene frames, ten minimap crops and the
previous action history. It outputs discrete steering (`left`, `straight`,
`right`) plus throttle and brake/reverse probabilities. Its live wrapper also
uses only the model's own previously emitted action history.

## Evidence

| Evaluation | Steering macro-F1 | Persistence | Gain |
| --- | ---: | ---: | ---: |
| Historical V2 benchmark | 0.7855 | 0.7753 | +0.0102 |
| Sealed clean triplet | 0.7314 | 0.7197 | +0.0117 |

The clean triplet is `evaluated_consumed`, not an available release test.
Complete metrics and error review live under
`artifacts/holdout/2026-07-17-clean-triplet/`.

## Known limitations

- The gain over persistence is modest and frame-level labels are correlated.
- Corrected development parity shows a confident all-zero-history attractor:
  at threshold `0.50`, `gated_self` is 99.73% neutral, has brake F1 `0` and
  switches steering only `0.40/min` versus target `57.09/min`.
- No tested ActionGate threshold (`0.50`–`0.85`) passes the preregistered
  nondegeneracy criteria. Current evidence therefore cannot establish visual
  value under autoregressive replay.
- The model has no trained GuardNet, route parser, object perception or
  recovery objective.

## Allowed and prohibited use

Allowed: offline evaluation, diagnostic replay and shadow replay that cannot
emit game controls.

Prohibited for V3: the live flight-test harness, unattended driving, extended
operation, use as a safety/traffic model, or selecting a new recipe using the
consumed clean holdout.
