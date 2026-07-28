# Minimap `route_state_v1` — endpoint-nearest-centre vehicle proxy

> Historical audit, updated 2026-07-24: V1 remains an intent cue only. It is
> not directly connected to A/D output or live control.

## Hypothesis

The active cyan route often starts or ends near the minimap centre. Rather than
guess a blurred player HUD icon, choose the cyan route endpoint nearest the
centre as the current vehicle proxy, then inspect near/far route geometry from
that endpoint.

## Geometry result

The V1 endpoint proxy is usable in 9,269 of 9,827 validation examples (94.3%),
compared with only 10 examples for the rejected fixed-anchor V0. Its contact
sheet shows the yellow selected endpoint lying on the route endpoint closest to
the minimap centre across different HUD and lighting variants.

![V1 validation overlays](../artifacts/audits/v6-minimap-route-state-v1/val-contact-sheet.png)

## Timing result

The route geometry is not a current-key signal. Sweeping the future-action
window shows that it increasingly describes a manoeuvre further ahead:

| Future window | Counterclockwise → left | Counterclockwise → right | Clockwise → right | Clockwise → left |
| --- | ---: | ---: | ---: | ---: |
| 1.2 s (9 ticks) | 20.5% | 10.9% | 20.7% | 17.7% |
| 2.4 s (18 ticks) | 29.6% | 13.7% | 27.2% | 23.6% |
| 4.0 s (30 ticks) | 39.6% | 15.9% | 31.7% | 28.2% |
| 6.0 s (45 ticks) | 50.6% | 17.1% | 34.4% | 30.5% |

The clockwise state is less clean than counterclockwise, so this is not a
direct turn command. It is nevertheless clear evidence that the route is a
longer-horizon intent signal, and that evaluating it only against a 1.2-second
key onset was too short.

## Decision

V1 passes geometry observability but not direct-control promotion. The next
route feature must contain:

1. route turn direction;
2. a route-relative distance-to-first-bend estimate;
3. confidence / unavailable state.

Its target must be time-to-first-steer-onset (or an equivalent manoeuvre
horizon), not an instantaneous key. Only after this state shows calibrated
distance-versus-time behaviour should it be fused into a new V6 ablation.

Raw outputs are under `artifacts/audits/v6-minimap-route-state-v1/`, including
the 1.2/2.4/4.0/6.0-second validation sweep.
