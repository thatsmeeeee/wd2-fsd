# V8 rare-braking visual review

Status: representative visual review complete; no new training or collection
authorized.

The review covered representative onset, continuation, release, false-brake
and near-brake-negative cases across the available development sessions and
both route groups. The review is qualitative and does not replace the numeric
audit in `artifacts/experiments/v8-no-history-brake-seed23/`.

## Findings

1. Many labeled brake events are not visually identifiable from a single
   frame. Positive examples often show ordinary road, a route bend, or a
   distant vehicle. The label appears to encode the driver's immediate action
   and short temporal context rather than a clearly visible obstacle.
2. False brakes frequently occur in visually brake-plausible scenes: a vehicle
   ahead, parked traffic, intersections, narrow curb clearance, or a route
   bend. This means the model has learned a reasonable hazard/geometry cue,
   but the cue is not sufficient to distinguish braking from continuing.
3. The same visual motifs appear under large appearance shifts: daylight,
   dusk/night, bridge lighting, rain/fog-like low contrast, and different
   vehicle/camera contexts. The route groups also differ in appearance, so a
   brake cue can be confounded with route/session identity.
4. Continuation and release are especially ambiguous in single frames. They
   need adjacent frames and action history to determine whether a brake is
   being held, initiated, or released; isolated-frame relabeling would risk
   converting timing noise into training targets.
5. Some near-negative examples contain traffic or a bend but no brake label.
   These are valuable hard negatives, especially when the target action is
   throttle or steering. They should be retained rather than discarded as
   apparent annotation errors.

## Decision

Do not respond with stronger brake weighting alone. The next data operation
should be a small, group-disjoint temporal relabeling audit around brake
events, with explicit categories for:

- brake required / brake optional / no brake;
- onset, continuation and release timing;
- visible hazard, road-geometry cue, traffic cue, or no visible cue;
- target action interaction with throttle and steering.

Cases with no visually recoverable cue should remain diagnostic or be excluded
from a supervised visual-brake intervention. Cases with a recoverable cue but
wrong timing are candidates for temporal target cleanup. Only after this audit
should a bounded V9 weighting/sampling comparison be designed.

## Temporal review workflow

The prepared review is blinded: it shows an 11-tick symmetric context window
around each selected development moment, but does not show the mining category,
model score, prediction, target action, or raw action. Duplicate moments mined
as both false brakes and hard negatives are reviewed once while retaining both
reasons in queue metadata. Every label retains `session_id` and
`split_group_id`; downstream analysis must report route groups separately and
must not randomly split temporal neighbours.

Prepare the cards without opening the reviewer:

```sh
./scripts/run_braking_temporal_review.sh --prepare-only
```

Launch or resume the native macOS reviewer:

```sh
./scripts/run_braking_temporal_review.sh
```

Labels are appended to
`artifacts/annotations/v8-temporal-braking-review.jsonl`; when resumed, the
reviewer skips completed `case_id` values. Validate a partial or complete file
with:

```sh
./scripts/run_braking_temporal_review.sh --validate-only
```

The `braking_temporal_relabel_v1` contract records brake necessity
(`required`, `optional`, `no_brake`, `uncertain`), temporal phase, visible cue,
and interaction with steering/throttle. This remains an offline annotation
audit and does not authorize V9, GuardNet, collection, holdout access, or live
control.

### Jak rozhodovat

Nejdřív rozhodni, zda je v červeném `tick +0` brzdění nutné, volitelné, nebo
není potřeba. Teprve potom určuj fázi a důvod. U `nebrzdit` se fáze i interakce
vyplní automaticky jako `no_brake`; u vizuálního podnětu rozliš:

- `Bez důvodu brzdit`: obraz podporuje bezpečné pokračování bez brzdy;
- `Nic viditelného`: brzda podle časování dává smysl, ale není vidět překážka,
  geometrie ani provoz, který by to vysvětlil.

V každé otázce jsou volby na klávesách `1`, `2`, `3`… vždy zleva doprava.
Číselná klávesa je rychlejší a méně chybová než původní rozptýlené A/R/T/U
zkratky.

After the review is complete, create the group-separated decision summary:

```sh
./scripts/summarize_braking_temporal_review.sh
```

The summary reports coverage, label distributions per `split_group_id` and
mining reason, recoverable supervised candidates, no-visible-cue cases, and
human-confirmed false brakes. It marks a complete and structurally valid review
as ready for a human V9/no-V9 decision; it never authorizes training itself.
