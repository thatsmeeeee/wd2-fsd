# Next long-run preparation

> Superseded preparation, updated 2026-07-28: the listed action-chunk and
> motion audits are historical/diagnostic. The current authorized work is the
> frozen DINOv3 ConvNeXt Tiny action-only foundation-policy implementation; no
> long run is active. See [`ROADMAP_2026-07-26.md`](ROADMAP_2026-07-26.md).

Status: prepared, **not running**. The negative `future4` oracle means a
future-frame current-key classifier is not the next justified model.

The visual-motion audit is now complete at
[`artifacts/audits/v5-visual-motion/REPORT.md`](../artifacts/audits/v5-visual-motion/REPORT.md).
It found reproducibly higher scene/minimap change for left/right events than
neutral frames, but no stable minimap brake signal. It clears V5 as an output
representation diagnostic; it does not justify treating pixel change as ego
speed or route intent.

## Primary next run: causal action-chunk screen

`v5_action_chunk_screen` uses the same V4 development split, scene + minimap,
ten causal frames, seed, optimizer and no action history. Its only model/data
change is to predict the four event targets `t … t+3` jointly.

This asks a narrower question than a controller run: *does a short action
chunk contain a learnable temporal signal beyond an isolated exact tick?*
It has no chunk-to-keyboard conversion and must not be scored in deployment
parity or live control.

Before authorizing the run, first execute the fast visual-motion audit:

```sh
cd /Users/josefjara/Documents/projekty/wd2-controller-gate
PYTHONPATH=src .venv/bin/python scripts/audit_visual_motion.py \
  --manifest manifests/v4-development/train-7p5hz.jsonl \
  --output artifacts/audits/v5-visual-motion/train.json
PYTHONPATH=src .venv/bin/python scripts/audit_visual_motion.py \
  --manifest manifests/v4-development/val-7p5hz.jsonl \
  --output artifacts/audits/v5-visual-motion/val.json
```

The audit only establishes whether scene/minimap temporal change is present
and stable; it never proves speed, route intent or causal utility.

After review and explicit authorization, start the long screen:

```sh
cd /Users/josefjara/Documents/projekty/wd2-controller-gate
OUTPUT_ROOT=artifacts/experiments/v5-action-chunk-screen-seed23 \
  ./scripts/run_v5_action_chunk_screen.sh
```

Promotion requires all four horizon F1 values, especially `t+1 … t+3`, to be
nondegenerate and meaningfully better than the isolated V4 behaviour. Even a
pass only authorizes designing a separate chunk-to-controller contract; it
does not authorize a live test.

## Next evidence gate: minimap route observability

V5 action chunks completed without a meaningful gain over the isolated V4
screen. Before any route-conditioned model, run the causal colour-observability
audit in [`MINIMAP_ROUTE_OBSERVABILITY_AUDIT.md`](MINIMAP_ROUTE_OBSERVABILITY_AUDIT.md).
It only tests whether the active navigation cue is visibly recoverable from the
current minimap; it cannot use a future human path as an input feature.

That audit and the follow-on feature-quality probe are now complete. The probe
shows grouped-validation route signal (macro-F1 `0.4205` vs always-none
`0.2559`) but too many false left predictions for a direct command. The
recorded decision is in [`MINIMAP_ROUTE_INTENT_PROBE.md`](MINIMAP_ROUTE_INTENT_PROBE.md):
build and validate a vehicle-relative, confidence-aware route state before
preparing any V6 train run.

The first fixed-anchor `route_state_v0` audit was then rejected: it could not
locate the vehicle relative to the route in 99.9% of validation examples. The
next route-state prerequisite is player-marker calibration, not threshold
tuning or V6 training. See [`MINIMAP_ROUTE_STATE_V0.md`](MINIMAP_ROUTE_STATE_V0.md).

That prerequisite was superseded by a simpler successful V1 proxy: use the
cyan route endpoint nearest minimap centre, not a blurred player-marker guess.
It works geometrically in 94.3% of validation examples but is a long-horizon
intent cue, not a current key command. The next feature gate is route bend
distance/time calibration, documented in [`MINIMAP_ROUTE_STATE_V1.md`](MINIMAP_ROUTE_STATE_V1.md).

## Parallel preparation: minimap / ego-motion

The motion audit is intentionally the only prepared work here. It avoids the
false claim that raw pixel difference is a reliable vehicle speed or route
feature. A later feature prototype needs a fixed representation and its own
ablation against the action-chunk screen; it is not included in V5.

## Still prohibited

- raw action-history reintroduction;
- using Grounding DINO, YOLO or depth output in a controller before a separate
  feature-quality audit;
- deploying either action-chunk outputs or oracle checkpoints;
- release-holdout access or any automatic long-running run.
