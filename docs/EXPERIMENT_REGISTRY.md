# Experiment registry

Stav k 2026-07-23. Tento soubor je autoritativní přehled běhů; `progress.json`
v ignorovaných artefaktech je historický důkaz, nikoli živý scheduler. Žádný
dlouhý proces nebyl při poslední kontrole aktivní.

| Run / evidence | Stav | Význam |
| --- | --- | --- |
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
| `failed-runs/v3-spatial-grid-mps-nondivisible-20260714` | failed / aborted | Selhání před prvním batchem. |
| `failed-runs/ft-both-v0-variable-rate-high-lr` | failed / historical | Neúplná stopa, neplatný kandidát. |

Připravený, ale nespouštěný běh: causal screen-context probe z posledních
1–2 sekund, s maskovanou minimapou, bez action history a budoucích framů. Live
harness zůstává disabled.
