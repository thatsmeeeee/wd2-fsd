# WD2 Controller Gate

Research stack for learning a safe driving policy for Watch Dogs 2 streamed through NVIDIA GeForce NOW on macOS. This is a game-research project. It includes recording, data audits, training, **offline shadow mode**, and a deliberately constrained macOS live harness. The current V3 candidate is blocked from that harness by its corrected deployment-parity result; it is not an unattended-control system.

## Current state

Implemented now:

- native Swift recorder for a selected GFN window;
- synchronized JPEG frames or optional HEVC chunks, keyboard events, action labels, timestamps, visual hashes, focus/window validity, and session-end summary;
- strict per-session validator, manifest builder, whole-session train/validation/test splitter, and offset-estimation aid;
- dual-stream temporal baseline: scene image + minimap crop + previous actions -> GRU state -> action heads;
- staged experiment runner for balancing, event labels, spatial representation, temporal history, input ablations, latency, and three-seed confirmation;
- frozen V3 candidate (`denser_history`, seed 23) and a completed three-session clean-holdout evaluation;
- deterministic `ActionGate` that fails closed, plus a deliberately limited human-gated macOS flight-test harness;
- shadow replay that writes predictions to JSONL and cannot control the game;
- corrected component-aware ActionGate confidence, event-target parity replay,
  session-aware stability scoring and a five-threshold development calibration;
- a corrected V0–V6 diagnostic suite showing that V3 `gated_self` remains
  degenerate even at the least restrictive tested threshold.

Not implemented yet:

- camera/minimap auto-labelers and route-line parser;
- a trained independent GuardNet;
- trained auxiliary motion/path/risk heads (the modules exist, but current training does not supervise them).

The active checkpoint is
[`artifacts/releases/v3-candidate-2026-07-15/`](artifacts/releases/v3-candidate-2026-07-15/).
It achieved steering macro-F1 `0.7314` on the sealed three-session clean
holdout, versus `0.7197` for repeat-last-action (`+0.0117`). This is a modest
positive result, not an autonomy-release result. See
[`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) for the active plan.

The P0 deployment audit is now resolved as decision **B**: no confidence
threshold is promoted and V3 does not proceed to a live smoke test. At the
diagnostic lower bound `0.50`, V3 `gated_self` was 99.73% neutral, switched
steering only `0.40/min` versus the event-target rate `57.09/min`, and had
brake F1 `0`. The raw/post-gate audit is in
[`artifacts/parity/gate-calibration-v4/REPORT.md`](artifacts/parity/gate-calibration-v4/REPORT.md).

## Target architecture

The deployed target is deliberately compact: one stateful policy, one independent guard model, and a deterministic gate. It borrows the useful parts of large autonomy stacks—temporal perception, a data flywheel, auxiliary training tasks, and closed-loop evaluation—without trying to reproduce a fleet-scale multi-camera transformer on a 24 GB fanless MacBook Air.

```text
GFN frame stream (15 Hz base, 30 Hz action bursts)
  ├─ GuardNet (5–10 Hz): driving/menu/loading/on-foot/frozen/focus validity
  └─ DrivePolicy
       ├─ scene encoder: 384×216 RGB
       ├─ minimap encoder: 192×192 crop
       ├─ previous action history
       └─ compact temporal memory
            ├─ steer / throttle / brake policy (no handbrake)
            ├─ future route/path and relative motion (after labels exist)
            ├─ object/occupancy tracks and hazard risk (later milestone)
            └─ confidence / out-of-distribution estimate
                 ↓
          deterministic ActionGate
                 ↓
        30-second human-gated macOS flight-test executor
```

There is no direct speedometer signal. We will not infer fake km/h. A later auxiliary objective will learn relative motion from frame-to-frame visual motion, minimap motion, and action history and will be evaluated with manually tagged stopped/slow/normal/fast clips. The current v2 trainer does **not** supervise this head yet.

The present CNN+GRU is a suitable compute baseline, not a proven final architecture. In particular, its original global average pooling discarded road geometry, its ten-step output trained only step zero, and its unused auxiliary heads did not improve learning. The v3 suite therefore tests coarse spatial pooling, compact recurrent state, temporal density, minimap value, and reliance on previous actions before a larger architecture is considered. This follows the empirical spirit of [PilotNet](https://arxiv.org/abs/1604.07316) and [ChauffeurNet](https://arxiv.org/abs/1812.03079), while postponing transformer fusion such as [TransFuser](https://arxiv.org/abs/2104.09224) until the data and ablations justify its cost.

## Recorder

The recorder saves a stable 15 FPS base stream and internally samples at 30 FPS. Each non-repeat key down/up opens a 300 ms burst window, so short steering taps and their immediate visual response receive denser coverage without storing 30 FPS for the full session. It records `W/A/S/D/Space` globally and needs Screen Recording and Input Monitoring permissions.

```sh
cd /Users/josefjara/Documents/projekty/wd2-controller-gate
./scripts/wd2_recorder.sh check-permissions
./scripts/wd2_recorder.sh list-windows
```

Record a short pilot session using the current GFN window ID:

```sh
./scripts/wd2_recorder.sh record \
  --window-id YOUR_GFN_WINDOW_ID \
  --fps 15 \
  --stream-fps 30 \
  --burst-ms 300 \
  --width 1280 \
  --height 720 \
  --output datasets
```

Stop with `Ctrl + Option + Command + R` or `Ctrl-C`.

For longer collection, use opt-in HEVC chunks. They use the local `ffmpeg`
VideoToolbox encoder and remain separately decodable at the selected chunk
boundary. JPEG remains the safe default.

```sh
./scripts/wd2_recorder.sh record \
  --window-id YOUR_GFN_WINDOW_ID \
  --route-id downtown-loop-a \
  --run-id dev-2026-07-19-a \
  --storage hevc \
  --chunk-seconds 60 \
  --fps 15 --stream-fps 30 --width 1280 --height 720 \
  --output datasets
```

For development collection, `--route-id` is required project discipline even
though the recorder keeps it optional for ad-hoc pilots. Sessions sharing a
route ID are held in the same split group, preventing route leakage between
training and evaluation.

Each session now has:

```text
datasets/<session_id>/
  session.json             # configuration and selected window
  session_end.json         # final capture counters and effective FPS
  key_events.jsonl         # raw keyboard transitions
  labels.jsonl             # frame/action pairs plus flags and visual hash
  frames/frame_000000.jpg    # JPEG mode
  # or chunks/chunk_00000.mov # HEVC mode
  diagnostics/
```

`focus_valid` is true only while the GFN owning process is foreground. `window_valid` verifies the selected window still exists and is onscreen. `duplicate_candidate` is based on a sparse visual hash. These flags make a frame ineligible for normal training by default; they are retained for auditability.

Validate each session before using it:

```sh
./scripts/validate_keyboard_session.py datasets/<session_id> --strict
```

The pilot gate is: no missing frames, no failed writes, p95 frame gap at or below 1.75× the target frame interval, and no unreviewed invalid-focus/menu material.

HEVC is an archival capture format, not direct trainer input. Validate it first,
then materialize a derived JPEG session; the source chunk session remains
unchanged:

```sh
PYTHONPATH=src .venv/bin/python scripts/validate_keyboard_session.py \
  datasets/<hevc-session> --strict
PYTHONPATH=src .venv/bin/python scripts/materialize_hevc_session.py \
  datasets/<hevc-session> --output datasets/<derived-jpeg-session>
PYTHONPATH=src .venv/bin/python scripts/validate_keyboard_session.py \
  datasets/<derived-jpeg-session> --strict
```

Run a short capture/materialization check on each new machine or ffmpeg build
before trusting HEVC mode for a long collection.

## ML environment

Use Python 3.12 rather than the system Python 3.14. The package bound intentionally keeps the training environment below Python 3.14 until every required ML wheel is verified on this Mac.

```sh
cd /Users/josefjara/Documents/projekty/wd2-controller-gate
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev,vision,export]'
```

PyTorch uses the MPS backend on Apple Silicon when available; the trainer selects it automatically. Confirm it before a long run:

```sh
python -c 'import torch; print(torch.backends.mps.is_available())'
```

## Dataset workflow

Never split random neighboring frames across train and test. Build a manifest with an explicit label offset, then split by complete sessions:

```sh
mkdir -p manifests splits

# Begin at 0 ms; calibrate and change only after a shadow-mode check.
python scripts/build_manifest.py datasets --output manifests/all.jsonl --label-offset-ms 0
python scripts/dataset_report.py manifests/all.jsonl
python scripts/make_splits.py manifests/all.jsonl --output-dir splits
python scripts/evaluate_baselines.py splits/val.jsonl
```

The offset helper is a coarse starting point based on visual motion and pedal changes. It is not ground truth and must be confirmed in shadow mode:

```sh
python scripts/estimate_label_offset.py datasets/<session_id>
```

For the first usable dataset, collect at least two hours of clean, tagged driving with a fixed chase camera and stable HUD. Include normal lane following, turns, traffic braking, hill starts, low-speed recovery, and a small amount of reverse/handbrake behavior. Keep a set of entire routes and conditions reserved exclusively for test.

## Train and shadow replay

The baseline uses a small custom mobile-style encoder to avoid a fragile dependency on a particular pretrained network. It receives the complete scene plus a dedicated lower-left minimap crop (`0–16 %` of frame width, `67–100 %` of frame height). It is an architecture baseline, not the final quality model.

```sh
source .venv/bin/activate

python -m wd2_controller.train \
  --train-manifest splits/train.jsonl \
  --val-manifest splits/val.jsonl \
  --output artifacts/baseline-v0
```

Monitor a running training job in a second terminal:

```sh
while true; do clear; .venv/bin/python scripts/training_status.py artifacts/v1; sleep 3; done
```

## Prepared second run

After collecting the next data batch, prepare (but do not start) the reproducible v1 split:

```sh
./scripts/prepare_v1_training.sh
```

When ready to train, run this in one terminal and monitor it in another with `training_status.py`:

```sh
./scripts/run_v1_training.sh
```

The script evaluates the selected macro-F1 checkpoint on the held-out test sessions after training.

To prevent idle sleep during a v2 run and then put the Mac to sleep only after
successful training and test evaluation, run `./scripts/run_v2_then_sleep.sh`.

## v2: event-aware turning and braking

The v2 policy intentionally has no handbrake output. It learns only steering,
throttle and brake. Short A/D/S key-down events from `action_pulse_next_window`
are retained as targets, and the train sampler oversamples turning and braking
clips. This prevents long straight/W-held sections from dominating every batch.

The first v2 experiment showed why sampling and loss weighting must be ablated separately: inverse class weights plus aggressive oversampling predicted a turn on roughly 55% of test clips although turns formed roughly 20% of the targets. Its steering macro-F1 was `0.5034`, below the repeat-last-action baseline `0.6749`. The data remain useful; the training recipe is rejected.

## v3 systematic experiment suite

The systematic suite is complete: it ran 14 train/validation screening runs
and three confirmation seeds. The winning `denser_history` recipe is frozen as
the current V3 candidate; do not reopen the old V2 benchmark to choose another
recipe.

The hypotheses, gates, runtime estimate, and post-v3 architecture milestones are documented in [`docs/V3_EXPERIMENT_PLAN.md`](docs/V3_EXPERIMENT_PLAN.md).

The future recorder-only Human-Gated DAgger intervention and clean-replay
design is prepared in [`docs/INTERVENTION_REPLAY_PIPELINE.md`](docs/INTERVENTION_REPLAY_PIPELINE.md).
Its state machine, simulator and manifest tooling are available, but it is not
connected to the Swift recorder and adds no intervention-specific game control.

1. balancing: natural distribution, square-root weights, effective-number weights, mild sampling, and a weak combination;
2. target labels: event-aware pulses versus captured held states;
3. representation: control, spatial grids, compact state, no minimap, no previous action, shorter history, and denser history;
4. confirmation: the one winning recipe is trained from scratch with seeds `23`, `41`, and `73` for six epochs.

Screening never opens the v2 benchmark split. Every run reports validation steering macro-F1, gain over repeat-last-action, action-transition F1, false-turn rate, brake F1, and p95 inference latency. Only the unchanged three-seed confirmation recipe is evaluated on that benchmark, including mean and variation across seeds. Interrupted suites can be run again; completed experiments are skipped.

The existing V2 test sessions influenced earlier decisions and are not a clean
release test. The V3 clean-triplet holdout has now been consumed once; keep it
sealed. Any replacement candidate needs new, disjoint development sessions and
a newly sealed release holdout.

Inspect the complete plan without training:

```sh
.venv/bin/python scripts/run_experiment_suite.py --dry-run
```

Run everything, keep macOS awake, and sleep only after every training and final test succeeds:

```sh
./scripts/run_v3_experiments_then_sleep.sh
```

Monitor it from a second terminal:

```sh
while true; do clear; .venv/bin/python scripts/experiment_status.py; sleep 5; done
```

Or start the read-only local dashboard, which opens Safari and refreshes every two seconds:

```sh
./scripts/v3_dashboard.sh
```

Stop only the dashboard with `Ctrl-C`; the trainer continues independently.

## Constrained live harness — currently blocked for V3

The repository retains a deliberately limited 30-second, 7.5 Hz live harness.
It checks foreground focus before every key transition, emits only `W/A/S/D`,
has no handbrake, releases all synthetic keys on focus loss/error/exit, and
lets `F8` or `Ctrl-C` immediately return control to the human. **Do not run it
with V3 now.** The corrected parity calibration promoted no gate threshold and
V3 collapses under cold-start `gated_self` history.

Grant the terminal **Screen Recording** and **Accessibility** permissions, then
install the macOS bridge once:

```sh
.venv/bin/python -m pip install -e '.[live]'
```

The following command is retained for a future candidate only after
`docs/PROJECT_STATUS.md` explicitly authorizes a smoke test. The script waits
three seconds, then uses the focused GFN game window; an optional window ID
pins a specific window.

```sh
./scripts/run_live_v3_flight_test.sh
# optional: ./scripts/run_live_v3_flight_test.sh YOUR_GFN_WINDOW_ID
```

If the HTTP dashboard is unreliable while MPS training is under load, use the
server-free live report instead. Run it in a second terminal, then open the
generated file in Safari; it refreshes itself every four seconds and includes
the current run, overall ETA, stage map, trainer CPU/RAM, validation metrics,
leaderboard, and live log:

```sh
.venv/bin/python scripts/v3_file_report.py
open -a Safari artifacts/experiments/v3-systematic/live_report.html
```

To pause the suite deliberately, press `Ctrl-Z` in the terminal that started
`run_v3_experiments_then_sleep.sh`. This suspends both the runner and the
current training process without discarding its artifacts. Resume in that
same terminal with `fg`; do not start a second suite runner. A long pause can
expire the `sudo` authorization used only for the final automatic sleep, so
run `sudo -v` again near the end if that final sleep matters.

Results are written under `artifacts/experiments/v3-systematic/`, including `leaderboard.md` and `final_summary.json`.

Replay a recorded session through the checkpoint:

```sh
python -m wd2_controller.shadow datasets/<session_id> \
  --checkpoint artifacts/releases/v3-candidate-2026-07-15/model.pt \
  --config artifacts/releases/v3-candidate-2026-07-15/resolved_config.yaml
```

It writes `diagnostics/shadow_predictions.jsonl`. Shadow mode does not create
CGEvents or otherwise control the game.

## Promotion gates

Each model must pass all earlier gates before moving forward:

1. **Recorder gate:** data integrity, valid flags, measured frame timing.
2. **Data gate:** session-level train/validation/test split; no leakage; action distributions reported.
3. **Open-loop gate:** beat majority and repeat-last-action baselines on balanced steering F1, action-onset timing, and calibration—not merely raw accuracy.
4. **Shadow gate:** stable 20 Hz local inference, p95 local latency below 50 ms, sensible confidence on menus and unusual scenes.
5. **Closed-loop gate:** only after GuardNet and an executor exist; manual takeover has priority and releases every key within 100 ms.
6. **Release gate:** fixed unseen-route matrix, route completion, collision/intervention rate, invalid-screen false actions, and regression suite all improve together.

## Immediate next work

1. Execute the frozen
   [`causal history diagnostic plan`](docs/CAUSAL_HISTORY_DIAGNOSTIC_PLAN.md):
   counterfactual V3 history audit, onset/continuation scoring, controlled
   vision-only baseline and a non-deployable future-frame oracle.
2. Do not repeat V3 cold-start/history-dropout fine-tuning: it was already
   tried and did not repair the self-history collapse.
3. Use the documented branch decision to choose exactly one next intervention:
   vision-first policy, explicit intent/planner, timestamp/label repair, or
   recovery/rollout data.
4. Require nondegenerate `gated_self`, brake output and plausible switch/run
   statistics before interpreting scene/minimap/history ablations.
5. Freeze a replacement only after grouped development results are clear, then
   seal and evaluate one brand-new disjoint release holdout once. Keep the live
   harness disabled until that candidate passes; GuardNet and minimap route-line
   work remain later prerequisites for expanding live use.

## Safety boundary

This repository includes a constrained, opt-in 30-second live test harness; it
is not unattended driving. The current V3 candidate is not authorized to use
it. Any future activation must remain bounded by focus checks, ActionGate,
manual takeover and automatic key release after the development, GuardNet and
shadow gates above have demonstrably passed.
