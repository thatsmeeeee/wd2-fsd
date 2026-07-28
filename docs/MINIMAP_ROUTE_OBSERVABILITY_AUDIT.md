# Minimap route-observability audit

This is the first evidence gate after the negative V5 action-chunk screen. It
does **not** derive a route feature from future human actions, train a policy,
or authorize replay/live control.

It asks a narrower causal question: at each current control tick, do the
minimap pixels visibly contain a stable candidate for WD2's active cyan/blue
navigation cue? The script applies a fixed conservative colour mask and writes
descriptive results plus a contact sheet. The contact sheet is mandatory human
validation because HUD markers and JPEG artefacts can share the same colours.

Run both development partitions:

```sh
cd /Users/josefjara/Documents/projekty/wd2-controller-gate
OUTPUT_ROOT=artifacts/audits/v6-minimap-route-observability \
  ./scripts/run_minimap_route_observability_audit.sh
```

Read `train.json`, `val.json`, and inspect both contact sheets. A later route
state prototype is permitted only if the selected pixels are visibly the active
route in a broad range of sessions, not merely a matching cyan HUD element.

If it passes manual review, the historical follow-up experiment was a **feature-quality
probe**, not V6 training: extract a current-frame route direction/curvature
candidate and score its association with *future* steering onset only as an
evaluation label. The feature itself must never use future recorded frames,
human actions, or route IDs.

The prepared probe uses route-mask geometry (normalised location/spread plus an
8×8 low-resolution occupancy grid), then fits a small class-balanced linear
classifier on train and evaluates the first future left/right onset within
1.2 seconds on validation. It is intentionally a cheap falsification test;
it does not claim a complete route parser.

```sh
cd /Users/josefjara/Documents/projekty/wd2-controller-gate
OUTPUT_ROOT=artifacts/audits/v6-minimap-route-intent-probe \
  ./scripts/run_minimap_route_intent_probe.sh
```
