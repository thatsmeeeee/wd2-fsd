# Minimap `route_state_v0` — rejected anchor hypothesis

> Historical audit, updated 2026-07-24: V0 is not a promoted controller
> feature. The current route/screen gate is explicit, offline and abstaining.

## Purpose

`route_state_v0` was a bounded historical step after the successful route-mask
feature-quality probe. It tested whether the active cyan route could be ordered
from a fixed, vehicle-relative minimap anchor at normalised coordinate
`(0.50, 0.75)`. From the anchor it attempted to emit
`counterclockwise / straight / clockwise / no_confident_turn`.

## Result

The fixed anchor hypothesis is rejected.

| Split | Eligible examples | Confident route states | `no_confident_turn` |
| --- | ---: | ---: | ---: |
| Train | 9,390 | 121 (1.3%) | 9,269 (98.7%) |
| Validation | 9,827 | 10 (0.1%) | 9,817 (99.9%) |

The overlay contact sheets show the reason: the nearest route point selected
from the cyan line is regularly displaced from the fixed anchor. Consequently,
near/far vectors are not a meaningful ordered route polyline and their tiny
confident subset cannot be interpreted.

- [Validation state report](../artifacts/audits/v6-minimap-route-state-v0/val.json)
- [Validation overlay contact sheet](../artifacts/audits/v6-minimap-route-state-v0/val-contact-sheet.png)

## Decision

Do not tune the confidence threshold, do not relabel clockwise/counterclockwise
using this output, and do not feed it to V6. The failure is geometric anchoring,
not evidence that the minimap route has no predictive value; the earlier mask
probe remains valid.

The historical follow-up task was a **player-marker observability/calibration audit**:

1. identify the actual player/vehicle marker in minimap pixels across HUD and
   lighting variants;
2. build a small manually checked calibration set for its location and heading;
3. only then re-run route ordering from that detected marker.

This is smaller and safer than guessing another fixed coordinate or beginning a
route-conditioned controller run.

## V1 follow-up

The next hypothesis avoids player-marker detection entirely: select the cyan
route endpoint closest to the minimap centre as the vehicle proxy, then derive
the initial route geometry from that endpoint. It is independently auditable
and does not overwrite this rejected V0 result. Run it with:

```sh
cd /Users/josefjara/Documents/projekty/wd2-controller-gate
OUTPUT_ROOT=artifacts/audits/v6-minimap-route-state-v1 \
  ./scripts/run_minimap_route_state_v1_audit.sh
```
