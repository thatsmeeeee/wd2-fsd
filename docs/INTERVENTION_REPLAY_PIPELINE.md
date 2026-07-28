# WD2 intervention and clean-replay pipeline

Status: **deferred until the DINO foundation-policy and route-command gates
pass.** The isolated Python core, simulator, tests, manifest builder, and
offline grouping/export scaffolding are implemented. An observational Python
policy sidecar and offline merger now connect a policy run to an existing
passive Swift recorder session; the merger never emits keys or resumes AI.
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
| `human_correction` | First short human response on the model-induced state after takeover | Candidate DAgger-style correction; eligible only after validation |

The future trainer may construct trajectory-preference pairs from a
`bad_attempt` and its associated `clean_replay`, but this pipeline does not
implement that trainer.

Open-world Watch Dogs 2 cannot guarantee that a later human replay starts from
the identical speed, traffic, or geometry. The bridge therefore does not call
that segment `clean_replay`: the first bounded post-takeover window is
`human_correction`, while later reversing, repositioning, and recovery remain
audit-only. No human action is fabricated for the model's pre-takeover frames.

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

The recorder-only state machine above retains F8 phase markers for offline
scenario simulation. The live policy harness uses the safer operator mapping:
one F8 press enters persistent `HUMAN_ONLY`, and a separate F10 press is the
only AI-resume request. The two must not be conflated.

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
- **F6:** records one optional `repeat_mistake` marker on the active scenario.
  It is a prioritization hint only: it never changes labels, eligibility,
  checkpoints, or the active model. Repeated F6 presses are idempotent.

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
`time_to_takeover_ms`, plus any recorded observation payload and policy action.

Schema version 2 adds optional scenario metadata (`collection_metadata`), the
single `repeat_mistake` marker, and an observable `timing_profile`. The profile
uses only the delay from takeover to the first physical-human control sample:
`early_preventive_candidate` or `late_recovery_candidate`, with `unknown` when
timestamps or human control are missing. These are review categories, not
causal labels. Unlabeled pre-takeover frames remain model-action/audit data and
are never relabeled as human corrections.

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
- [x] Schema-v2 observation/policy metadata and idempotent repeat-mistake marker.
- [x] Offline recurrence grouping and deterministic group-disjoint export.
- [x] Simulator: normal, `--discard`, `--emergency-stop`, `--simulate-crash`.
- [x] Simulator supports the optional `--repeat-mistake` marker.
- [x] Core unit tests for normal flow, discard, crash recovery, section routing,
      takeover timing, invalid focus, and buffer bounds.
- [x] Append-only Python policy sidecar with proposal, emitted action, gate,
      confidence and takeover events.
- [x] Offline timestamp merger with clock-start alignment and a bounded
      `human_correction` window; no automatic executor or AI resume.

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
time to takeover, recorded observations, policy actions, recurrence marker and
explicit eligibility reasons. `bad_attempt` frames are always audit-only: their
model proposals are never relabelled as human actions.

Group recurrence markers and export eligible clean replays without training:

```sh
PYTHONPATH=src .venv/bin/python scripts/group_intervention_scenarios.py \
  datasets/interventions --output artifacts/interventions/groups.json

PYTHONPATH=src .venv/bin/python scripts/export_intervention_dataset.py \
  datasets/interventions --output-dir manifests/interventions-v1 --dry-run
```

Remove `--dry-run` only when an operator explicitly wants derived `train.jsonl`
and `val.jsonl` manifests. The export keeps explicit groups together and uses
only eligible `clean_replay` physical-human rows. It does not start training,
modify a checkpoint, or update a live model. A future candidate can consume
those manifests through the ordinary trainer and then must use the existing
offline parity/replay gates.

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

The V3 suite is complete. The integration path is now an operator workflow:
run the passive Swift recorder and the explicitly enabled policy process
together, then merge their monotonic-timestamp logs. The Swift recorder
supplies frame/action/key records; Python supplies policy proposals and F8 or
focus-loss events. The merger retains recorder files by reference and produces
an audit/correction JSONL. It does not connect to the executor, add CGEvents,
or enable automatic AI resume.

## Sidecar workflow

When a live collection is explicitly authorized, start the passive recorder and
save the policy sidecar separately:

```sh
./scripts/wd2_recorder.sh record --window-id YOUR_GFN_WINDOW_ID \
  --route-id takeover-pilot-a --run-id intervention-01 \
  --fps 15 --stream-fps 30 --output datasets

PYTHONPATH=src .venv/bin/python -m wd2_controller.live \
  --frontmost --checkpoint artifacts/releases/<candidate>/model.pt \
  --config artifacts/releases/<candidate>/resolved_config.yaml \
  --enable-live --max-seconds 30 \
  --policy-log artifacts/interventions/policy-intervention-01.jsonl
```

The policy process releases all synthetic keys on F8, focus loss, timeout, or
exit. F8 enters a persistent human-only mode; it does not terminate the
process. F10 is the separate explicit AI-resume command. Resume clears the
old temporal history and waits for a fresh context before emitting an action.
After the recorder session ends, merge it offline:

```sh
PYTHONPATH=src .venv/bin/python scripts/merge_intervention_sidecar.py \
  datasets/<session_id> \
  --policy-log artifacts/interventions/policy-intervention-01.jsonl \
  --output artifacts/interventions/intervention-01.merged.json
```

The merged result reports `bad_attempt`, `human_correction`,
`recovery_reset`, unmatched frames, timestamp alignment, and the number of
eligible correction rows. It is audit data until a separate trainer and
group-disjoint validation explicitly accept it.
