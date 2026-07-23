# V3 experiment plan

## Objective

Find the smallest temporal policy that reliably beats action persistence without producing excessive false turns. The suite is designed to answer one question at a time before adding object recognition, a learned world state, or a larger transformer.

The V2 failure is the control observation: inverse-frequency loss weights plus aggressive event oversampling produced `0.5034` steering macro-F1 versus `0.6749` for repeating the previous action. It predicted turns far too often. This does not prove that event-aware labels are bad; it proves that label design, sampling, and loss weighting were confounded.

## Fixed experimental protocol

- Training and validation remain split by complete sessions.
- All screening uses seed `23`, identical optimizer, input resolution, and at most four epochs.
- Early stopping occurs after two validation epochs without steering macro-F1 improvement.
- The primary selection metric is validation steering macro-F1.
- Brake F1 and p95 inference latency are tie-breakers, not hidden additions to the score.
- Accuracy alone never selects a model.
- Each run also reports gain over repeat-last-action, transition F1, false-turn rate on straight targets, class distributions, confusion matrix, pedal F1, and p95 latency.
- The historical v2 test split is not used for screening.

The model must eventually satisfy all of these, not just win the tournament:

1. positive macro-F1 gain over repeat-last-action;
2. materially lower false-turn rate than V2;
3. useful brake F1 without predicting braking everywhere;
4. consistent results across three training seeds;
5. acceptable local inference latency;
6. later, success on newly recorded sessions that were never used for architecture decisions.

## Stage 1: balancing

Five runs isolate the imbalance strategy while retaining event-aware labels and the same architecture.

| Run | Steering loss | Pedal loss | Sampling | Question |
|---|---|---|---|---|
| `no_balance` | natural | natural | natural | Is the dataset already sufficient without correction? |
| `sqrt_loss` | sqrt inverse | sqrt inverse, capped | natural | Does gentle reweighting recover rare actions without false turns? |
| `effective_number` | effective-number, capped | sqrt inverse, capped | natural | Does overlap-aware long-tail weighting help? |
| `mild_sampler` | natural | sqrt inverse, capped | 1.75× turns, 2× brake | Is resampling alone better than class weights? |
| `sqrt_plus_mild_sampler` | weak sqrt inverse | sqrt inverse, capped | 1.35× turns, 1.5× brake | Can a deliberately mild combination help? |

V2's aggressive inverse weights plus 5×/4× sampling are intentionally absent.

## Stage 2: label semantics

The winner from balancing is inherited unchanged.

| Run | Target | Question |
|---|---|---|
| `event_control` | held action plus next 100 ms key-down pulse | Do recovered short taps improve transitions? |
| `held_only` | only the action captured on the frame | Are future event labels adding ambiguity or noise? |

This is the direct test of the recorder/manifest hypothesis. No architecture or balancing setting changes within the stage.

## Stage 3: representation and temporal ablations

The winning balancing and target recipe is inherited unchanged.

| Run | Change | Question |
|---|---|---|
| `control` | none | Reproducible stage baseline |
| `spatial_grid` | 7×4 scene and 3×3 map pooling | Was global pooling discarding road/route geometry? |
| `spatial_grid_compact` | spatial grids, 192-d features, 256-d GRU | Can a smaller model preserve quality and reduce latency? |
| `no_minimap` | remove dedicated minimap encoder | Does the minimap contribute beyond the full scene? |
| `no_previous_action` | remove action-history input | Is the network learning vision or mostly persistence? |
| `shorter_history` | six frames, stride three | Is ten-frame memory unnecessary? |
| `denser_history` | ten frames, stride two | Is denser recent motion more useful than a longer time span? |

The action horizon is one because current training has only one supervised target. Multi-step output returns only after future action/path targets are built correctly.

## Stage 4: confirmation

One frozen winning recipe is trained from scratch with seeds `23`, `41`, and `73`, up to six epochs with patience three. All three are evaluated on the historical v2 benchmark; the report contains mean, standard deviation, and whether every seed beats persistence.

This benchmark is useful for continuity but is not a clean release holdout: aggregate V1/V2 test results already influenced the project. A true release test requires several new full sessions recorded only after the V3 recipe is frozen.

## Outcome and handoff

The suite completed and selected `representation/denser_history`. Three
confirmation seeds achieved historical V2 benchmark steering macro-F1
`0.7816 ± 0.0034`; every seed beat repeat-last-action. Seed 23, epoch 5, was
frozen as `artifacts/releases/v3-candidate-2026-07-15/`.

The frozen checkpoint then achieved `0.7314` steering macro-F1 on a new,
three-session clean holdout, a `+0.0117` gain over repeat-last-action. This
holdout is now consumed and sealed. Its modest margin means V3 remains a
research/flight-test candidate; it does not authorize an autonomous release.
Future candidate selection must use new development sessions and a separate,
newly sealed release holdout.

Before any V4 architecture change, run deployment-matched V3 diagnostics on
development data: fixed causal time grid, teacher-forced versus autoregressive
history, and scene/minimap shuffle controls. The primary V4 promotion gate is
that a visual model clearly beats a history-only baseline in autoregressive
replay, not merely repeat-last-action in teacher-forced evaluation.

## Architecture decision

The compact dual-stream CNN plus temporal memory is the correct *current* architecture class for one RGB stream and a 24 GB fanless MacBook Air. It is not yet the final model.

The immediate architectural risk is not lack of a transformer. It is that global pooling discards location, previous actions can dominate the visual signal, future heads are unsupervised, and open-loop imitation does not teach recovery from the model's own mistakes. V3 measures the first two directly and removes unsupervised output capacity from the decision path.

If V3 passes, the next architecture milestones are:

1. supervise relative motion and a short future path instead of adding decorative heads;
2. train an independent GuardNet for menus, loading, on-foot, frozen stream, and invalid focus;
3. add a lightweight object detector/tracker as a separate perception model and pass compact object tokens such as class, relative position, motion, and risk to the policy;
4. collect takeover/recovery examples and perturbations for closed-loop robustness;
5. consider compact attention fusion only if CNN+GRU ablations show a context/fusion bottleneck.

That progression keeps the useful ideas from modern autonomy stacks—temporal perception, explicit safety separation, auxiliary world prediction, data mining, and closed-loop evaluation—without pretending a small local project can reproduce fleet-scale FSD training.

## Runtime and recovery

There are 17 training runs: 14 four-epoch screening runs and three six-epoch confirmations, for at most 74 epochs. Based on the two-hour V2 four-epoch run, expect roughly 35–42 hours plus evaluation; early stopping can reduce it. Thermal throttling may extend this on a fanless MacBook Air.

The suite writes each run independently under `artifacts/experiments/v3-systematic/`. Re-running the same command skips completed experiments. If interrupted in the middle of an experiment, that one experiment restarts; completed experiments do not.

## Research basis

- [End to End Learning for Self-Driving Cars](https://arxiv.org/abs/1604.07316): compact direct visual control is a valid baseline.
- [ChauffeurNet](https://arxiv.org/abs/1812.03079): behavior cloning alone does not teach recovery; perturbations and auxiliary objectives matter later.
- [Class-Balanced Loss Based on Effective Number of Samples](https://openaccess.thecvf.com/content_CVPR_2019/html/Cui_Class-Balanced_Loss_Based_on_Effective_Number_of_Samples_CVPR_2019_paper.html): motivates testing effective-number weighting instead of unrestricted inverse weights.
- [TransFuser](https://arxiv.org/abs/2104.09224): attention fusion can help global driving context, but its multi-sensor setting and cost do not justify using it before the compact ablations.
- [PyTorch MPS backend](https://docs.pytorch.org/docs/stable/notes/mps): supports GPU-accelerated local training on Apple Silicon.
