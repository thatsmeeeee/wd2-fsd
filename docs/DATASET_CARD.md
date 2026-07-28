# Dataset card

## Current corpus

The workspace contains source captures plus derived and holdout materializations
from Watch Dogs 2 / GeForce NOW sessions. Generated data are intentionally
ignored by Git; use the manifests and split metadata below as the reproducible
index. Existing training data are
predominantly 1280×720 JPEG frames with keyboard action labels, frame receipt
timestamps, focus/window validity and visual hashes. New capture can use HEVC
chunks, which must be materialized to a derived JPEG session before training.

The 2026-07-19 V4 development batch contains ten materialized JPEG sessions in
five paired route groups. `manifests/v4-development/all.jsonl` contains 59,463
valid frames; 102 invalid frames were excluded. The grouped split is:

- train: `v4-route-05`, `v4-route-02`, `v4-route-04`;
- evaluation: `v4-route-01`, `v4-route-03`.

The deployment grid contains 10,838 train rows and 11,218 evaluation rows at
7.5 Hz. Parity scoring uses configured `target_mode: event`, including the
short-action `action_pulse_next_window` labels.

## Splitting and lineage

Every manifest row carries `session_id`, `source_capture_id`, optional
`route_id` and `scenario_id`, and `split_group_id`. The default group is the
source capture; a materialized HEVC derivative therefore remains grouped with
its source. Split and holdout sealing operate on `split_group_id`, not only on
session IDs.

Route, run and scenario IDs are optional recorder metadata today. `--route-id`
and `--run-id` must be set for future targeted development collection whenever
a route or intervention scenario is known.

## Quality and exclusions

The strict recorder validator checks frame/file integrity, write failures,
timing gaps, focus/window validity, conflicts and sparse visual-hash duplicate
candidates. Duplicate candidates are an audit signal, not a claim that a
low-motion driving state is invalid; future GuardNet work must distinguish a
technical stream duplicate from valid stopping/traffic states.

## Planned offline teacher derivatives

The foundation-policy plan may create derived, versioned pseudo-label sidecars
for the existing RGB corpus. Depth Anything V2 Small produces relative geometry
targets and RAFT Small produces motion targets; neither output is an inference
input or a substitute for game telemetry. Teacher-derived targets must record
their model revision, input transform, checksum, ROI/confidence mask and source
frame IDs. They are generated separately for each source session and remain in
the same `split_group_id` as that session.

Before a teacher target can supervise policy training, its output must pass a
small stratified WD2 visual audit. The policy receives only causal RGB history
and a route command at runtime; teacher outputs are auxiliary training targets
only. See [`ROADMAP_2026-07-26.md`](ROADMAP_2026-07-26.md).

## Evaluation holdouts

| Holdout | State | Use |
| --- | --- | --- |
| Historical V2 test split | `historical_only` | Continuity only; already influenced choices |
| 2026-07-17 clean triplet | `evaluated_consumed` | Result is recorded; never reuse for selection |
| Future release holdout | `sealed_unused` then `evaluated_consumed` | Seal only after candidate freeze |
