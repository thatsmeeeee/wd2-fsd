# Experiment registry

Stav k 2026-07-28. Tento soubor je autoritativní přehled běhů; `progress.json`
v ignorovaných artefaktech je historický důkaz, nikoli živý scheduler. Žádný
dlouhý proces nebyl při poslední kontrole aktivní.

| Run / evidence | Stav | Význam |
| --- | --- | --- |
| `experiments/v9-dinov3-foundation-seed23` | complete / rejected | Frozen DINOv3 ConvNeXt Tiny, action-only development candidate. It avoids self-history collapse and improves brake F1 to `0.0689`, but `gated_self` steering-onset F1 is `0.0395`, below the predeclared `0.05` gate; no GuardNet, teacher, holdout or live promotion. See `v9-steering-onset-audit.json`. |
| `experiments/v9-dinov3-foundation-seed23/v9-steering-onset-audit.json` | complete / diagnostic | Across all four validation sessions, 643/708 labelled directional onsets have no same-direction onset within 6 ticks early to 12 ticks late. Of 65 matches, 56 are late (median 5 ticks / about 667 ms). This identifies onset responsiveness and directional imbalance as the next hypothesis-selection target, not a license for another sweep. |
| `experiments/v9-dinov3-foundation-seed23/v9-onset-review-queue.json` | prepared / human review | Balanced 120-case review queue of missed directional onsets with 2.0 seconds before and 0.8 seconds after context. Use `docs/V9_ONSET_REVIEW.md`; review outcome selects one registered next hypothesis. |
| `planned/offline-depth-anything-v2-small` | blocked on DINO gate | Offline-only relative-geometry teacher. V9 failed its DINO gate, so it remains blocked; never a live policy input. |
| `planned/offline-raft-small` | blocked on DINO gate | Offline-only motion teacher. V9 failed its DINO gate, so it remains blocked; never a live policy input. |
| `experiments/v3-systematic` | complete / consumed | Historický výběr V3; uzavřený výsledek. |
| `experiments/v3-finetune/ft_both` | complete / rejected | History-dropout neopravila self-collapse. |
| `experiments/v3-timegrid-finetune/ft_control` | complete / rejected | Bez promo kandidáta. |
| `experiments/v4-vision-only-screen-seed23-final` | complete / rejected | Vizuální signál, ale nebezpečný brake/onset profil. |
| `experiments/v4-frame-oracle-final` | complete / diagnostic | Future-frame oracle není deployment evidence. |
| `experiments/v5-action-chunk-screen-seed23` | complete / rejected | Chunkování akcí nepřineslo zlepšení. |
| `audits/v3-causal-history-2026-07-20` | complete / consumed | Potvrzen copycat/self-history attractor. |
| `audits/v5-visual-motion` | complete / diagnostic | Reprezentační audit. |
| `parity/gate-calibration-v4` | complete / consumed | Decision B; threshold není promován. |
| `parity/v4-development-corrected-t050` | complete / diagnostic | Lower-bound audit, nikoli release. |
| `v1-rerun`, `v2-run` | complete / historical | Starší baseline, ne aktuální selector. |
| `v1` | aborted / stale | Progress zůstal na 35 %, proces neběží. |
| `experiments/v4-vision-only-screen-seed23` | aborted / stale | Zastaven po 1 batchi. |
| `experiments/v4-vision-only-screen-seed23-rerun` | aborted / stale | Zastaven po 1 batchi. |
| `experiments/v4-vision-only-screen-seed23-rerun2` | aborted / stale | Zastaven po 100 batchích. |
| `experiments/v7-no-history-safety-seed23` | complete / rejected | Visual steering signal and stable `gated_self`, but brake F1 `0.0203` and brake-onset F1 `0.0234`; fails offline gate. The training-side semantic steering metric conversion was corrected for V8. |
| `experiments/v8-no-history-brake-seed23` | complete / offline gate passed, follow-up deferred | `gated_self` passes the implemented development gate; brake-onset F1 is 0.0333 overall and inconsistent across sessions. No holdout/live evidence. |
| `experiments/v8-no-history-brake-seed23/rare_braking_*_audit.json` | complete / diagnostic | Zero-history and `gated_self` are identical. At threshold 0.50, brake precision is 0.039, recall 0.110, onset F1 0.033 and false brakes are 31.06/min; threshold 0.98 lowers false brakes to 12.45/min but recall to 0.028. Hard-run overlap recall is 1.0 under the permissive >=2-tick definition, so it does not rescue the poor tick/onset precision. Do not launch more weighting without informative hard negatives and event review. |
| `experiments/v8-no-history-brake-seed23/braking_review_queue.json` | prepared / offline review gate | 326 bounded cases: 42 onset, 31 continuation, 43 release, 90 false-brake and 120 near-brake hard-negative cases. Session and route-group provenance retained; no new collection or training authorized. |
| `failed-runs/v7-no-history-safety-seed23-selection-key-mismatch` | failed / implementation | Epoch-1 validation exposed a metric-key mismatch before checkpoint writing; no model result was accepted. |
| `audits/v6-temporal-minimap-route/causal-screen-context-probe` | complete / diagnostic | 2 s causal screen-only probe; temporal variants nepřekonaly single-frame baseline. |
| `audits/v6-temporal-minimap-route/route-branch-alignment` | complete / diagnostic | 144 paired labels; route intent is not current branch visibility, so selector must abstain unless confirmed. |
| `audits/v6-temporal-minimap-route/paired-route-branch-review` | complete / calibration | 150 same-frame paired labels; enriched agreement, not final generalization evidence. |
| `audits/v6-temporal-minimap-route/random-paired-route-branch-review` | complete / diagnostic | 150 route-balanced natural-prevalence cases; strict gate accepts 3 (2%), insufficient positive count for final precision. |
| `audits/v6-temporal-minimap-route/geometry-stratified-paired-review` | complete / diagnostic | 300 paired cases; left confirmation 27/31, coverage 9.7%, right sample remains too small. |
| `audits/v6-temporal-minimap-route/targeted-right-paired-review` | complete / diagnostic | 180 clockwise-geometry cases; right confirmation 3/5, still insufficient to enable `allow_right`. |
| `audits/v6-temporal-minimap-route/offline-selector-targeted-right` | complete / rejected | Held-out model-score audit on 180 paired cases; default selector accepted 0/180, and threshold sweep produced no correct confirmations. Selector remains abstention-only. |
| `audits/v6-temporal-minimap-route/targeted-right-score-calibration` | complete / rejected | One-vs-rest score audit is below random on all four directional maps; calibration cannot rescue the current representation/model. |
| `audits/v6-temporal-minimap-route/offline-selector-targeted-right-temporal-pool` | complete / rejected | Causal 15-frame mean pooling accepted 0/180; temporal context did not repair directional ranking. |
| `audits/v6-temporal-minimap-route/directional-score-label-sanity` | complete / diagnostic | No hardcoded left/right swap found; below-random directional AUC is treated as group shift, sparse positives and representation failure. |
| `audits/v6-temporal-minimap-route/selector-diagnostics-targeted-right` | complete / diagnostic | Candidate ordering, label prevalence and per-route-group separability audit; no measurable repair, so no new paired batch. |
| `failed-runs/v3-spatial-grid-mps-nondivisible-20260714` | failed / aborted | Selhání před prvním batchem. |
| `failed-runs/ft-both-v0-variable-rate-high-lr` | failed / historical | Neúplná stopa, neplatný kandidát. |

Připravený, ale nespouštěný běh: causal screen-context probe z posledních
1–2 sekund, s maskovanou minimapou, bez action history a budoucích framů. Live
harness zůstává disabled.
