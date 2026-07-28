# Experiment config map

## Active

- `v9_dinov3_foundation.yaml` — frozen DINOv3 ConvNeXt Tiny RGB policy; the
  current first experiment. Run only via
  `scripts/run_v9_dinov3_foundation.sh` after the model cache verifies.

## Baseline

- `v8_no_history_brake.yaml` — completed no-history/brake baseline used for
  V9 comparison. It is not the current training command.

## Historical

- `v3_*` — completed V3 selection and fine-tune recipes.
- `v4_*` — completed vision-only, parity and non-deployable oracle diagnostics.
- `v5_action_chunk_screen.yaml` — completed output-representation diagnostic.

Historical configs remain in place because artifacts and reports cite their
exact paths. The current execution order is
[`../../docs/ROADMAP_2026-07-26.md`](../../docs/ROADMAP_2026-07-26.md).
