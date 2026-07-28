# Script map

`scripts/` intentionally keeps historical experiment entry points flat so that
older evidence remains runnable. Do not delete or rename a historical script
while it is cited by a report or the experiment registry. The active command
paths are below; everything else is diagnostic, data-preparation or historical
reproduction work.

## Active foundation-policy path

1. `prepare_perception_models.sh` — downloads and records the approved DINOv3,
   Depth Anything and RAFT weights.
2. `verify_foundation_models.py` — verifies the cached model files against
   `artifacts/pretrained/foundation/MODEL_LOCK.json`.
3. `smoke_dinov3_policy.py` — loads the real cached DINO policy and checks its
   causal tensor contract.
4. `run_v9_dinov3_foundation.sh` — runs the frozen DINO action-only training,
   both deployment replay modes and the final report.
5. `build_teacher_sidecars.py` — deferred Phase 2 tool for offline-only
   Depth/RAFT derivatives; it is not part of the V9 command.

## Operational tools

- `wd2_recorder.sh`, `validate_keyboard_session.py`,
  `materialize_hevc_session.py` — capture and session integrity.
- `build_manifest.py`, `build_timegrid_manifest.py`, `make_splits.py`,
  `dataset_report.py` — dataset lineage and grouped splits.
- `evaluate_deployment_parity.py`, `score_deployment_parity.py`,
  `summarize_policy_candidate.py`, `benchmark_checkpoint.py` — policy gates.
- `training_status.py`, `experiment_status.py`, `pipeline_status.py` — status
  inspection only.

## Historical / diagnostic families

Scripts beginning with `run_v1` through `run_v8`, `run_v4`, `run_v5`,
`run_minimap`, `run_route`, `run_branch`, `audit_`, `probe_`, and selector or
intervention names preserve completed experiments and their audit tooling. They
are not on the active policy path. Their lifecycle and retained artifacts are
recorded in [`../docs/EXPERIMENT_REGISTRY.md`](../docs/EXPERIMENT_REGISTRY.md).
