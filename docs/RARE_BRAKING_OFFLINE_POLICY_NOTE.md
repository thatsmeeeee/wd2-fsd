# Rare braking in offline driving policies

Status: **historical research note; no new run authorized**. V8 is complete and
its development offline replay gate passed, but brake-onset performance remains
weak/inconsistent. This note does not block the separately authorized DINOv3
foundation-policy experiment; it records what to measure before any additional
brake-weighting branch. See [`ROADMAP_2026-07-26.md`](ROADMAP_2026-07-26.md).

## Main finding

Rare braking should be treated as a safety-critical event problem, not as a
single aggregate classification score. A model can improve brake F1 while
still producing unacceptable false brakes, mistiming the onset, or interfering
with steering and throttle. Conversely, a high aggregate score can hide a
near-zero brake-onset recall when brake labels are sparse.

The practical consequence for this project is to keep three decisions separate:

1. **Representation and data:** can the causal visual context distinguish an
   impending brake event?
2. **Training:** does a bounded intervention such as weighting or sampling
   improve that signal without damaging other controls?
3. **Deployment decision:** at which score threshold is the safety trade-off
   acceptable, including abstention and action interaction?

## Deferred evaluation protocol

After V8, run the already prepared offline replay gate first. If it fails, the
next low-cost diagnostic should extend the existing score review—not launch
another training run. On the fixed development validation split, report both
zero-history and `gated_self` for:

- brake onset, continuation, release, and hard-brake slices;
- lead time from the first confident brake score to the labeled onset;
- brake precision, recall, PR-AUC, false brakes per minute, and missed-brake
  rate at several fixed thresholds;
- false brakes on straight/no-brake frames and interference with throttle or
  steering;
- per-session and per-route-group results, event counts, confidence and
  calibration, neutral rate, action switches, and temporal clustering.

The report should include a threshold table or precision/recall-reject curve.
Choose an operating point by a preregistered safety rule—for example, a maximum
false-brake rate and minimum hard-brake/onset recall, with abstention allowed—
not by the largest aggregate F1 alone. Thresholds must be selected on a
calibration/development partition and then checked once on the fixed offline
gate; do not tune on the consumed release holdout.

## Data before stronger weighting

If the event slices show weak separation, prioritize informative data over
ever-higher positive weights or oversampling. The useful additions are diverse
hard-brake and near-brake examples, their pre-onset context, release context,
and hard negatives that look visually similar but require throttle, steering,
or no action. Keep route/session grouping and event provenance intact. This is
a deferred data-design recommendation, not permission to collect or train now.

Weighting and resampling change the effective training distribution. They can
increase positive predictions and apparent recall while raising false brakes,
distorting probabilities, and degrading steering, throttle, neutral behavior,
or temporal stability. The V8 result must therefore be judged on the original
event prevalence and all cross-control slices, not only on its reweighted loss
or brake F1. If a future intervention is tried, compare it with an unweighted
baseline and record the induced operating-point shift.

## Evidence and limits

- [Focal Loss (ICCV 2017)](https://openaccess.thecvf.com/content_iccv_2017/html/Lin_Focal_Loss_for_ICCV_2017_paper.html)
  shows why focusing on hard examples can help under extreme imbalance, but it
  is not evidence that focal loss or oversampling is safe for this controller.
- [The precision-recall plot is more informative than the ROC plot on
  imbalanced data (Saito & Rehmsmeier, 2015)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4349800/)
  supports inspecting minority-event operating points rather than relying on
  a threshold-free aggregate view.
- [Precision and Recall Reject Curves for Classification (2023)](https://arxiv.org/abs/2308.08381)
  motivates reporting precision/recall as coverage changes under rejection or
  abstention.
- [The harm of class-imbalance corrections for risk prediction models
  (JAMIA, 2022)](https://academic.oup.com/jamia/article/29/9/1525/6605096)
  reports that resampling can worsen calibration and that threshold shifting
  can sometimes achieve similar classification changes; this is adjacent
  evidence, not a direct driving-policy result.
- [DAgger (Ross, Gordon & Bagnell, 2011)](https://proceedings.mlr.press/v15/ross11a.html)
  explains why behavior-cloning error can compound under the policy's induced
  state distribution. It supports the project's insistence on autoregressive
  replay, but does not authorize recovery collection here.

An informal [Reddit practitioner discussion](https://www.reddit.com/r/datascience/comments/1r97e0y/class_imbalance_isnt_the_problem_most_people_think_it_is/)
is included only as a non-authoritative reminder that production base rates
and costs can move after threshold tuning. It is not evidence for a project
decision.

## Boundary

This note does not authorize GuardNet, route batches, anticipation, recovery,
holdout access, live control, or any new training. The order remains: record
the V8 gate result, decide whether a narrowly scoped follow-up is justified,
and keep all downstream branches closed unless explicitly authorized.
