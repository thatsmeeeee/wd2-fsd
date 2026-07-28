# Frame oracle and anticipation protocol

> Historical protocol, updated 2026-07-24: the future-frame oracle is complete
> and negative. It is non-deployable evidence, not a current experiment.

Status: **complete, negative diagnostic**. The full result is in
[`artifacts/experiments/v4-frame-oracle-final/REPORT.md`](../artifacts/experiments/v4-frame-oracle-final/REPORT.md).
It uses the V4 development split only; the consumed release holdout remains
inaccessible for selection.

## Question

The vision-only controller has nonzero causal visual signal but weak exact-tick
actions. We must separate three explanations:

1. the action label becomes visually unambiguous only after the human starts
   the manoeuvre;
2. the current frame-level target is timing-ambiguous or misaligned;
3. causal visual evidence is genuinely weak without route intent or a richer
   state representation.

## Oracle pair — fixed before running

Both oracle runs use fresh weights, seed 23, the V4 grouped split, 14 frames,
scene + minimap, event targets, no action history, identical model/training
configuration and the same offline score script.

| Variant | Input frames for target action at `t` | Purpose |
| --- | --- | --- |
| `past14` | `t-13 … t` | Control for a longer visual context. |
| `future4` | `t-9 … t+4` | Replaces four old frames with four future frames. |

The future variant is offline-only and must never be passed through deployment
parity or live control.

Run, only after explicit user authorization:

```sh
cd /Users/josefjara/Documents/projekty/wd2-controller-gate
OUTPUT_ROOT_BASE=artifacts/experiments/v4-frame-oracle-final \
  ./scripts/run_v4_frame_oracle.sh
```

## Oracle interpretation

Report absolute differences in steering macro-F1, steering onset/transition
metrics, brake F1, false turns and per-route-group results. Do not normalize a
"recoverable gap" against a theoretical F1 of 1.0: label ambiguity and class
imbalance make that ceiling meaningless here.

- A materially stronger `future4` result means later frames make the existing
  human label substantially more **unambiguous**. It does not prove that the
  causal frame lacks all useful information, nor does it authorize an online
  model that sees the future.
- Similar results do not prove timing is irrelevant; the current visual model
  may simply be too weak to exploit either context.
- Either outcome is diagnostic only. No V3 history, ActionGate threshold or
  live policy is selected by this pair.

## Recorded result

Both variants completed with 11,166 validation clips. The causal control
(`past14`) outperformed the future-frame oracle (`future4`) on steering
macro-F1 (`0.3981` vs `0.3882`), exact-tick transition F1 (`0.1476` vs
`0.0869`), false turns (654 vs 772), brake F1 (`0.0108` vs `0.0000`) and
switches/minute (`26.92` vs `12.31`; targets about 57 for both).

This supplies no evidence that the limited four-frame lookahead resolves the
controller's weak current-action predictions. The anticipation model below is
therefore a prepared design, **not an authorized next run**. First choose and
prepare a small diagnostic for either manoeuvre/action-chunk labels or
explicit minimap-route / ego-motion state.

## Next model after the pair — causal anticipation

Only after reviewing the oracle pair, train one causal model with the standard
10 past frames and no action history. It predicts **time to next onset**, not
the current key state.

For each event family `left`, `right` and `brake`, targets are disjoint bins:

| Class | Meaning at time `t` |
| --- | --- |
| `none` | no new onset from `t+2` through `t+8` frames |
| `near` | first new onset in frames `t+2 … t+4` (about 0.27–0.53 s) |
| `far` | first new onset in frames `t+5 … t+8` (about 0.67–1.07 s) |

The offset avoids rewarding a manoeuvre that is already in progress and avoids
teaching a permanent "turn soon" alarm. Future actions exist only as training
labels; causal input remains `t-9 … t`.

Primary anticipation metrics are per-event near/far precision, recall, false
alarm rate, event-level detection rate and timing error. `gated_self` is not a
metric for this predictor because it does not consume actions. A later
controller that consumes anticipation outputs must be evaluated in
deployment-parity replay.

## Prohibitions

- no horizon sweep chosen after inspecting V4 outcomes;
- no action-history reintroduction;
- no Transformer/larger encoder sweep;
- no route holdout access or live test;
- no claim that oracle performance is causal deployment performance.
