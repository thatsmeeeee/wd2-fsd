# Minimap route-intent feature-quality probe

> Historical evidence, updated 2026-07-24: route intent remains an offline
> high-level prior only. Current selector work requires same-frame screen-branch
> confirmation and abstention; it does not authorize steering.

## Question

After V5 action chunks did not improve over V4, determine whether the active
route visible in the **current** minimap contains advance lateral intent. This
is not a controller experiment and the future action label never enters the
feature extraction.

## Fixed protocol

- input feature: a conservative cyan/blue route mask from the current minimap,
  represented by location/spread statistics and an 8×8 occupancy grid;
- label: first future event-target left/right onset within nine 7.5 Hz ticks
  (1.2 seconds), or `none`; samples already steering are excluded;
- fit: class-balanced multinomial linear probe on the existing development
  train routes only;
- score: the untouched grouped development validation routes;
- baseline: always predict `none`.

This protocol makes no claim that the feature estimates a map coordinate,
vehicle heading, metric distance, or a full route parser.

## Result

| Validation metric | Route-mask probe | Always `none` |
| --- | ---: | ---: |
| Macro-F1 | 0.4205 | 0.2559 |
| Left F1 | 0.3532 | 0.0000 |
| None F1 | 0.5199 | 0.7676 |
| Right F1 | 0.3884 | 0.0000 |

The gain is present in every validation session:

| Session | Probe F1 | Always-`none` F1 |
| --- | ---: | ---: |
| `86b03ef4` | 0.3197 | 0.2770 |
| `86d02e59` | 0.3500 | 0.2940 |
| `0ea6fe3a` | 0.4549 | 0.2184 |
| `627d0e88` | 0.4076 | 0.1919 |

The probe is intentionally imperfect: it predicts `left` on 4,486 of 9,827
validation examples while only 1,953 are left labels. Its geometry is therefore
evidence of route signal, not a direct steering command. The substantial
train-to-validation drop (0.6080 to 0.4205) is another reason not to promote
it as a route parser unchanged.

Raw result: `artifacts/audits/v6-minimap-route-intent-probe/results.json`.

## Decision

The route-intent branch is now justified. Do **not** attach the probe argmax to
the keyboard and do not start a long V6 run yet.

The historical bounded engineering task was a causal `route_state_v0` extractor:

1. retain route-mask coverage/confidence;
2. identify the vehicle-relative start of the active route and order its
   polyline rather than using a global occupancy grid;
3. emit signed first-turn direction, turn distance in minimap pixels, and a
   `no_confident_turn` state;
4. validate these state fields against the same future-onset labels, per
   session, before building a `vision + route_state` V6 ablation.

Promotion to a V6 preparation requires a lower false-turn tendency than this
coarse probe and a stable gain over its baseline in every validation session.
Neither this result nor a future V6 open-loop improvement authorizes live
control.

`route_state_v0` is prepared as an explicitly falsifiable geometry audit in
`scripts/audit_minimap_route_state_v0.py`. It uses a fixed vehicle-anchor
hypothesis, records `clockwise / straight / counterclockwise /
no_confident_turn`, and makes contact sheets with both anchor and selected
route source visible. It must pass visual review and label-separation checks
before a V6 input is designed.

That fixed-anchor test is now rejected: it produced `no_confident_turn` for
99.9% of validation examples because the assumed anchor did not coincide with
the actual route source. The recorded result and the next player-marker
calibration gate are in [`MINIMAP_ROUTE_STATE_V0.md`](MINIMAP_ROUTE_STATE_V0.md).
