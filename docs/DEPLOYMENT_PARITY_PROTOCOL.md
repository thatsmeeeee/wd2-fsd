# V3 deployment-parity diagnostic protocol v2

This protocol records the corrected development audit completed on 2026-07-19.
It is not closed-loop driving: `gated_self` feeds back the policy's post-gate
keyboard action while every future image still comes from a human recording.
The consumed release holdout is outside this protocol.

## Deployment data and output contract

| Field | Value |
| --- | --- |
| Control frequency | 7.5 Hz |
| Causal observation grid | 133.333 ms |
| Maximum frame age | 100 ms |
| History | 10 observations, stride 1, about 1.2 s oldest-to-newest |
| Target mode | `event`, including `action_pulse_next_window` |
| Primary self-feedback | `gated_self` |
| Raw-self use | diagnostic only |
| Maximum same-direction steer hold | 6 control ticks |
| Promoted confidence threshold | **none** |
| Diagnostic lower bound | 0.50; not approved for live use |

The old `0.85` value is rejected, not replaced by `0.50`. All five calibrated
candidates (`0.50`, `0.60`, `0.70`, `0.80`, `0.85`) failed the preregistered
nondegeneracy criteria.

## Complete-action confidence

Steering confidence is the softmax probability of the selected steering class.
Throttle and brake are independent binary heads; selected-state confidence is
`p` for key-down and `1-p` for key-up. The scalar passed to ActionGate is:

```text
min(steering selected-class confidence,
    throttle selected-state confidence,
    brake selected-state confidence)
```

Every parity row stores steering and pedal logits, probabilities, each
confidence component, the scalar gate input, raw action, post-gate action and
gate reason. Live and shadow inference use the same confidence definition.

## Required runs

All runs use `manifests/v4-development/val-7p5hz.jsonl`. The history-only GRU
was trained only on the grouped development train split.

| ID | Model | History | Scene | Map | Scene map mask |
| --- | --- | --- | --- | --- | --- |
| B0 | Repeat-last | self | — | — | — |
| B1 | History GRU | expert | — | — | — |
| B2 | History GRU | `gated_self` | — | — | — |
| V0 | V3 | expert | normal | normal | no |
| V1 | V3 | `gated_self` | normal | normal | no |
| V2 | V3 | `gated_self` | joint shuffle | joint shuffle | no |
| V3 | V3 | `gated_self` | shuffle | normal | no |
| V4 | V3 | `gated_self` | normal | shuffle | yes |
| V5 | V3 | `gated_self` | zero | zero | yes |
| V6 | V3 | zero | normal | normal | no |

`V4` masks the minimap region in the scene branch so the dedicated-map
intervention cannot leak through the full screenshot. It remains an evaluation
intervention rather than a fairly retrained no-map model.

Shuffles are deterministic, reset per session, never self-match, require at
least three seconds of timestamp separation and log source frame IDs. Sequence
metrics (transitions, switches, action runs and disagreement bursts) reset at
every session boundary. Elapsed time is summed within sessions and never spans
the wall-clock gaps between recordings.

## Calibration rule and result

The full preregistered rule is in
[`GATE_CALIBRATION_PLAN.md`](GATE_CALIBRATION_PLAN.md). It rejects a threshold
when V3 `gated_self` is at least 99.5% neutral, has less than 10% of target
steering switch rate, or has zero brake F1 with positive brake labels. It also
limits expert-history degradation.

No threshold passed. At the least restrictive `0.50`, V1 was 99.73% neutral,
switched steering `0.40/min` versus target `57.09/min`, and had brake F1 `0`.
Therefore:

- no gate configuration is promoted;
- V3 live smoke testing is blocked;
- V2–V6 ablation interpretation is blocked;
- V3 fine-tuning with history dropout is a rejected path. Follow the
  evidence-gated [`CAUSAL_HISTORY_DIAGNOSTIC_PLAN.md`](CAUSAL_HISTORY_DIAGNOSTIC_PLAN.md)
  before selecting a replacement-model intervention.

## Reproduction

Run the calibration:

```sh
./scripts/run_gate_calibration.sh
PYTHONPATH=src .venv/bin/python scripts/summarize_gate_calibration.py
```

Run a full diagnostic suite only with an explicit threshold and a new output
directory. This does not promote that threshold:

```sh
GATE_MIN_CONFIDENCE=0.50 \
PARITY_OUTPUT_ROOT=artifacts/parity/v4-development-corrected-t050 \
./scripts/run_v4_parity_suite.sh
PYTHONPATH=src .venv/bin/python scripts/summarize_parity_suite.py \
  artifacts/parity/v4-development-corrected-t050 \
  --diagnostic-threshold 0.50
```
