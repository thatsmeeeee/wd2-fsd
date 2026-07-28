# Offline route/screen selector

Status: implemented, diagnostic-only, updated 2026-07-28. The selector did not
produce a measurable directional repair and is not the current controller
branch. It remains an abstaining historical audit; see
[`ROADMAP_2026-07-26.md`](ROADMAP_2026-07-26.md).

The first model-score audit on the targeted-right 180-case batch is complete.
At the default thresholds (`0.70 / 0.70`, margin `0.10`) the selector accepted
0/180 cases and made 0 false confirmations. A diagnostic threshold sweep down
to `0.50 / 0.50` produced only four accepted cases, all incorrect. Therefore
the selector remains abstention-only and `allow_right` stays disabled; the
this does not authorize a paired batch, model-improvement sweep or wiring into
an executor.

The verified grouped top-2 retraining and audit command is:

```sh
PYTHONPATH=src:scripts .venv/bin/python scripts/generate_selector_scores.py \
  --target-labels artifacts/annotations/paired-route-branch-targeted-right-180.jsonl \
  --route-labels artifacts/annotations/vision-first-route-hint-500.jsonl \
  --route-labels artifacts/annotations/vision-first-route-hint-right-targeted-300.jsonl \
  --branch-labels artifacts/annotations/screen-branch-affordance-500.jsonl \
  --branch-labels artifacts/annotations/screen-branch-affordance-historical-500.jsonl \
  --branch-labels artifacts/annotations/screen-branch-affordance-right-targeted-250.jsonl \
  --route-features artifacts/audits/v6-temporal-minimap-route/anchor-ridge-e1-features.jsonl \
  --target-features artifacts/audits/v6-temporal-minimap-route/anchor-ridge-e1-train-features.jsonl \
  --route-feature-set top2_geometry \
  --manifest manifests/v4-development/all.jsonl \
  --manifest manifests/v1_all.jsonl \
  --output artifacts/audits/v6-temporal-minimap-route/targeted-right-scores-top2.jsonl \
  --device cpu --batch-size 32 && \
PYTHONPATH=src .venv/bin/python scripts/evaluate_selector_score_calibration.py \
  --labels artifacts/annotations/paired-route-branch-targeted-right-180.jsonl \
  --scores artifacts/audits/v6-temporal-minimap-route/targeted-right-scores-top2.jsonl \
  --output artifacts/audits/v6-temporal-minimap-route/targeted-right-score-calibration-top2.json && \
PYTHONPATH=src .venv/bin/python scripts/evaluate_offline_selector.py \
  --labels artifacts/annotations/paired-route-branch-targeted-right-180.jsonl \
  --scores artifacts/audits/v6-temporal-minimap-route/targeted-right-scores-top2.jsonl \
  --output artifacts/audits/v6-temporal-minimap-route/offline-selector-targeted-right-top2.json
```

The selector combines two calibrated score maps for the same `case_id`:

- route prior: `seek_left`, `seek_right`;
- current screen branch: `left_branch`, `right_branch`.

Default behavior is conservative; `allow_right` remains disabled after the
targeted-right audit produced only 3 confirmed right cases:

```text
confirm_left  iff route_left >= 0.70
                and screen_left >= 0.70
                and screen_left - screen_right >= 0.10
confirm_right iff the analogous conditions hold and right is explicitly enabled
abstain       otherwise
```

The output is a semantic recommendation (`confirm_left`, `confirm_right`, or
`abstain`) with a reason and confidence. It does not emit A/D, does not call a
policy or executor, and cannot enable live control.

Evaluate score files with:

```sh
PYTHONPATH=src .venv/bin/python scripts/evaluate_offline_selector.py \
  --labels artifacts/annotations/paired-route-branch-geometry-300.jsonl \
  --scores path/to/paired-model-scores.jsonl \
  --output artifacts/audits/v6-temporal-minimap-route/offline-selector-audit.json
```

The score schema is one JSON object per case:

```json
{"case_id":"...","route_scores":{"seek_left":0.91,"seek_right":0.03},"branch_scores":{"left_branch":0.84,"right_branch":0.05}}
```

The evaluator reports accepted precision, Wilson 95% intervals, coverage,
false confirmations and worst-route results. Human paired labels are targets,
not model scores; the existing enriched batches must not be used as final
generalization evidence.

The concrete score artifact and audit are:

```text
artifacts/audits/v6-temporal-minimap-route/targeted-right-scores.jsonl
artifacts/audits/v6-temporal-minimap-route/offline-selector-targeted-right.json
artifacts/audits/v6-temporal-minimap-route/targeted-right-score-calibration.json
```

The score audit confirms that this is a model-quality problem, not only a
threshold problem: one-vs-rest AUC on the targeted batch is 0.405 for left
route, 0.257 for right route, 0.459 for left screen branch, and 0.264 for
right screen branch. No threshold should be promoted from these scores.

The causal 15-frame mean-pooling variant was also evaluated. It still accepted
0/180 cases; route AUC stayed at 0.425/0.199 and branch AUC was 0.342/0.439
(left/right). Temporal pooling therefore does not repair the directional
signal, and this branch is rejected.
