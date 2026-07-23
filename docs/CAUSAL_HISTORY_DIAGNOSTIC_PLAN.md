# Causal history diagnostic plan — post-V3

## Decision context

V3 is frozen as an offline reference. Its corrected development evaluation
shows that `gated_self` enters a confident, nearly all-neutral action state.
The earlier V3 fine-tune with `history_dropout: 0.5` did not improve the
candidate, so this plan explicitly does **not** repeat cold-start dropout,
scheduled sampling, or another V3 fine-tune.

The question is not merely how to make V3 tolerate a cold start. We must
distinguish four explanations for its dependence on expert action history:

1. **Copycat shortcut:** previous expert actions are an easy but non-causal
   predictor of the next action.
2. **Legitimate state memory:** prior actions proxy vehicle dynamics that are
   weakly observable from the current visual window.
3. **Latent driver intent:** the same visual state permits several reasonable
   manoeuvres without a route or high-level command.
4. **Temporal misalignment:** screen capture, cloud-playback and keyboard
   labels are offset in time.

This plan uses only the V4 development split. The consumed release holdout
remains sealed and must not be read or used.

## Fixed evaluation contract

- 7.5 Hz causal grid; 10 consecutive observations; stride 1.
- Existing grouped V4 route split and event target contract.
- Report results per session and route group as well as overall.
- `gated_self` is an offline autoregressive-history replay, not closed-loop
  driving: future images remain from the human recording.
- Use fixed target baselines: always-neutral, human-target repeat-last and a
  transition-specific baseline. Do not use endogenous self-history
  persistence as the only comparison.

## Phase A — frozen V3 counterfactual audit

No model training occurs in this phase. For each identical visual clip, run
frozen V3 with controlled history inputs:

- expert history;
- neutral history (`[0, 0, 0, 0]`); this is the only zero/cold-start variant,
  because zero and neutral are identical in the present action encoding;
- repeat-last-expert history;
- lagged expert histories (`lag_1`, `lag_2`, `lag_4`);
- one future-shifted history, marked *diagnostic only*, to audit timing rather
  than to create a deployable policy;
- same-session, time-separated history with a matched current expert action;
- opposite-steer and pedal-swap counterfactuals;
- model self-history, and self-history seeded once by an expert action.

The prepared runner is [`scripts/run_v3_causal_history_audit.sh`](../scripts/run_v3_causal_history_audit.sh).
It writes only to `artifacts/audits/v3-causal-history-2026-07-20/`. Begin with
`MAX_CLIPS=50 RUN_SEQUENTIAL=0` as a static-only smoke run, then use the
complete development manifest and sequential replay.
Its `gated_self_expert_seed` replay inserts exactly one expert action in the
last history slot before the first inference of each session; all subsequent
feedback is the policy's post-gate action.

Start matching with simple, reproducible constraints (same session, same
current action, separated in time, different subsequent manoeuvre). Do not
make optical-flow speed matching a prerequisite; add it only if the first
audit needs a stronger control.

For steering, throttle and brake/reverse independently report:

- counterfactual class-flip rate;
- Jensen–Shannon divergence between output distributions;
- action distribution and neutral-absorption rate;
- recovery-to-vision time after injected incorrect history;
- confidence and logit distributions.

Slice every result into stable straight, steering onset, steering
continuation, steering release, brake onset/continuation, throttle
onset/release and takeover/recovery where labels exist. Handbrake is excluded:
the current V3 policy has no handbrake prediction head.

## Phase B — onset versus continuation scorecard

Frame-level macro-F1 can reward delayed copying through long stable action
runs. Add and report separately:

- transition F1 for neutral-to-turn, turn-to-neutral, throttle on/off and
  brake on/off events;
- onset timing error (median signed, median absolute, p90, early/late and
  missed-onset rates);
- continuation accuracy away from transition boundaries;
- false-turn rate, brake-onset recall, neutral rate and action switches/min.

Safety constraints are hard gates, not terms that can be hidden in a single
weighted score. A composite may rank candidates only after all safety gates
pass.

## Phase C — vision-only baseline

Train exactly one new architecture family: a vision-only baseline with no
action-history tensor or proxy for expert actions. Hold constant the V4 split,
7.5 Hz grid, 10-frame context, crops, augmentation, loss heads, optimizer
steps and predeclared checkpoint selection rule. Run one screening seed; if it
meets the Phase-B nondegeneracy/safety gates, repeat with three fixed seeds
before making an architectural decision.

A weak result does not by itself prove visual non-observability: it can also
reflect capacity, data scale, labels, time alignment, multimodal expert
behaviour, resolution/crop or optimization. Its result must therefore be read
together with the oracle below.

The preregistered screening configuration is
[`configs/experiments/v4_vision_only_screen.yaml`](../configs/experiments/v4_vision_only_screen.yaml)
and its runner is
[`scripts/run_v4_vision_only_screen.sh`](../scripts/run_v4_vision_only_screen.sh).
It selects `best_macro_f1.pt` on the development validation split, then scores
raw zero-history replay on that same split. This is a screening result, not a
release evaluation.

## Phase D — future-frame information oracle

Run a clearly non-deployable diagnostic model/probe with future visual
context, for example `t-5..t+4` or `t..t+9`, beside the causal `t-9..t`
vision-only context. It is an information and timing oracle only; it cannot
be promoted or compared as a live candidate.

- Causal weak + oracle much stronger: inspect timestamp alignment and latent
  intent; consider route intent, pre-manoeuvre labels or a planner/controller
  split.
- Both weak: prioritize label/data ambiguity, inconsistent demonstrations and
  capture alignment over a larger model.
- Causal vision-only passes: pursue a new vision-first model, not V3
  fine-tuning.

## Predeclared branch decision

Choose exactly one branch after Phases A–D:

| Evidence | Chosen next branch |
| --- | --- |
| Causal vision-only has safe, nondegenerate onset and continuation behaviour | New vision-first policy; action history only a constrained auxiliary state input. |
| Vision holds actions but misses onsets; future oracle helps | Explicit route/intent or planner-controller design. |
| Future oracle helps strongly while causal model is weak | Timestamp audit, intent/plan labels and longer pre-manoeuvre context. |
| Vision-only works open-loop but fails replay | Recovery/perturbation data and rollout-aware training. |
| Neither causal vision nor oracle is convincing | Revisit label quality, action chunks/manoeuvre labels and multimodal demonstrations. |

Do not start DAgger-like collection, a Transformer, a larger GRU, modality-loss
tuning, another history-dropout run or a live autonomy test before this branch
decision is recorded.
