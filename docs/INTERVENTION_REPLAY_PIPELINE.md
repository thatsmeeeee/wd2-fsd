# WD2 intervention and clean-replay pipeline

Status: the isolated Python core, simulator, tests and manifest builder are
implemented; Swift-recorder integration remains intentionally unimplemented.
This document is the contract for the future recorder-only Human-Gated DAgger
data path. It must not add intervention-specific game control, CGEvents, or
synthetic key input.

## Goal

When a future policy behaves badly, retain its preceding rollout for audit and
allow a human to record a clean correction after recovering and returning to
the relevant road position. The data types deliberately remain separate:

| Section | Meaning | Default training use |
| --- | --- | --- |
| `bad_attempt` | Model rollout immediately before human takeover | Risk/preference audit; never fabricate BC labels |
| `recovery_reset` | Human stabilisation, reversing, turning and route reset | Audit/recovery only; excluded from ordinary BC |
| `clean_replay` | Human replay from the corrected starting position | Preferred BC demonstration |

The future trainer may construct trajectory-preference pairs from a
`bad_attempt` and its associated `clean_replay`, but this pipeline does not
implement that trainer.

## Safety boundary

This work is recorder/state-machine infrastructure only. The future executor
interface is intentionally narrow:

```text
release_all_actions()
enter_human_mode()
resume_ai_mode()
```

The only permitted initial implementation is `NoOpExecutor`, which records
calls in the event log. It must never issue CGEvents, keyboard events, or any
other control command to GeForce NOW. F9 must invoke
`release_all_actions()` even when the implementation is a no-op, so the
safety contract is testable before an executor exists.

## Interaction and state machine

```text
AI_ACTIVE -- F8 --> HUMAN_RECOVERY -- F8 --> CLEAN_REPLAY -- F8 --> FINALIZING --> AI_ACTIVE
     |                    |                    |
     +--------------------+--------------------+-- F7 --> HUMAN_ONLY (discarded)

ANY_STATE -- F9 --> HUMAN_ONLY (interrupted)
ANY_STATE -- error --> ERROR
```

`HUMAN_ONLY` never automatically returns to AI. A separate future
`resume_ai` internal action is required. Invalid transitions are logged but
never crash the recorder.

- **First F8:** create `scenario_id`, atomically persist the last eight
  seconds of the bounded buffer as `bad_attempt`, set `takeover_at`, enter
  `HUMAN_RECOVERY`, and begin capturing physical human input.
- **Second F8:** end recovery/reset and start `CLEAN_REPLAY`.
- **Third F8:** end clean replay, validate and atomically finalise the
  scenario. In the current no-executor phase this only changes the internal
  state back to `AI_ACTIVE`.
- **F7:** mark the active scenario `discarded`, retain all files, set
  `training_eligible=false`, and enter `HUMAN_ONLY`. Within a configurable
  short window it may discard the most recently completed scenario instead.
- **F9:** takes priority over every other transition, enters `HUMAN_ONLY`,
  marks any active scenario `interrupted`, and never treats it as valid.

## Data contract

```text
datasets/interventions/<scenario_id>/
  scenario.json
  events.jsonl
  bad_attempt/{frames/,labels.jsonl}
  recovery_reset/{frames/,labels.jsonl}
  clean_replay/{frames/,labels.jsonl}
  diagnostics/validation.json
```

`scenario.json` starts as `recording` at the first F8 and is atomically
rewritten after every transition. This makes recovery after a crash
deterministic: an unfinished directory becomes `interrupted`, never silently
eligible. Required fields include schema version, scenario/session IDs,
monotonic and wall-clock timestamps, status, section presence, reason, and
`training_eligible`.

All event and frame ordering uses monotonic timestamps. A label must preserve
the physical action, proposed model action, confidence, focus/window validity,
visual hash, and duplicate flag. Prefer an explicit `action_source` enum
(`physical_human`, `model_proposed`, `none`) over ambiguous booleans. The
manifest must expose `section`, `scenario_id`, `scenario_status`,
`training_eligible`, `is_human_action`, `is_model_action`, and
`time_to_takeover_ms`.

`time_to_takeover_ms` is defined only for `bad_attempt` frames as
`takeover_at - frame_timestamp`; it is `null` elsewhere. A bad attempt stores
the actual model action for audit, never a fabricated human-correct label.

## Eligibility and integrity

The ring buffer is bounded by both duration and memory. Its frame references
must be copied or atomically materialised when F8 occurs; they cannot refer to
recorder files that may later be removed or reused.

The validator reports both technical validity and training eligibility. Missing
frames, invalid focus/window state, or invalid data during clean replay keep
the full scenario for audit but set `training_eligible=false` with explicit
reason codes. Atomic writes are used where practical for metadata, section
manifests and finalisation.

## Implementation checklist

- [x] Pure state-machine module and transition-event model.
- [x] `NoOpExecutor` protocol implementation and event logging.
- [x] Bounded pre-takeover ring buffer with atomic flush.
- [x] Scenario writer and crash recovery; full recorder validator remains pending.
- [ ] Optional recorder flag/config that leaves ordinary sessions unchanged.
- [x] Intervention manifest extensions and eligibility reason codes.
- [x] Simulator: normal, `--discard`, `--emergency-stop`, `--simulate-crash`.
- [x] Core unit tests for normal flow, discard, crash recovery, section routing,
      takeover timing, invalid focus, and buffer bounds.

## Current offline tooling

The state machine remains recorder-only and does not yet receive live frames
from the Swift recorder. Its scenario output is nevertheless now consumable
without inventing labels:

```sh
# Audit every section; only clean_replay physical-human rows can be eligible.
PYTHONPATH=src .venv/bin/python scripts/build_intervention_manifest.py \
  datasets/interventions --output manifests/interventions-audit.jsonl

# Produce only eligible clean-replay examples for a future development split.
PYTHONPATH=src .venv/bin/python scripts/build_intervention_manifest.py \
  datasets/interventions --output manifests/interventions-train.jsonl --eligible-only
```

Every manifest row records its section, scenario status, source of the action,
time to takeover and explicit eligibility reasons. `bad_attempt` frames are
always audit-only: their model proposals are never relabelled as human actions.

After the next candidate is frozen, seal a completely disjoint release holdout
before evaluating it:

```sh
PYTHONPATH=src .venv/bin/python scripts/seal_release_holdout.py \
  --development-manifest manifests/development.jsonl \
  --holdout-manifest manifests/new-release-holdout.jsonl \
  --checkpoint artifacts/releases/<candidate>/model.pt \
  --config artifacts/releases/<candidate>/resolved_config.yaml \
  --output-dir artifacts/holdout/<release-id>
```

The command rejects session overlap and refuses to overwrite an existing seal.
Evaluation remains a separate, single-use step after sealing.

The V3 suite is complete. The next implementation step is Swift-recorder
integration, after the separate HEVC recorder smoke test passes. It must retain
the no-op intervention executor and leave ordinary recorder sessions unchanged.
