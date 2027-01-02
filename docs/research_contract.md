# Frozen research contract — version 1.0.0

Status: **frozen for the next bounded development experiments**, recorded in
[configs/research_protocol.yaml](../configs/research_protocol.yaml). This freezes
research decisions, not a fitted final pipeline or a claim of a trading edge.
Validate without opening any dataset or producing predictions:

```sh
uv run momentum-breakout validate-protocol
```

The self-contained file includes the universe, data conventions, signal,
execution, portfolio, development plan and all settings below. Unknown fields,
excess/duplicate search settings, overlapping dates, changed holdout dates and
incomplete feature-family coverage are rejected. This is structural validation;
it does not establish sample support, statistical power or implementation of the
planned experiments. Later runners must consume this contract and save its exact
contents with their artifacts. The [bounded-search runner](bounded_model_search.md)
now implements development model/calibration selection, stopping before threshold
portfolios and robustness. The existing `prototype` and `evaluate` commands
retain their original fixed-C behavior and are not bounded-search commands.

## Evidence already inspected

The 50-stock convenience universe was recorded before the first download; see
[the selection record](universe_selection.md). It excludes delisted stocks and
has survivorship/selection bias. The 2023 logistic prototype and the subsequent
2020–2023 fixed-C development evaluation have already been inspected. The
[development report](../reports/expanding_evaluation.md) records 1,748 detections,
740 completed validation outcomes and mixed AP/Brier evidence. The
[baseline portfolio result](../reports/portfolio_baseline.md) is also inspected
development evidence. These observations are not fresh confirmatory tests.

This protocol is recorded after those observations, before the bounded search,
fitted calibration, threshold selection or ablation experiments. No new data
coverage audit, fitting, scoring or strategy evaluation is part of freezing it.
2024–2025 outcomes remain reserved. Positive findings are not required.

## Fixed foundation

| Setting | Frozen value |
|---|---|
| Calendar / benchmark | XNYS sessions / SPY, excluded from stock candidates |
| Universe | The same documented 50-stock convenience sample |
| Prices | Dividend-and-split-adjusted synthetic research units |
| Volume | Consistent split basis or affected windows excluded |
| Warm-up | At least 252 earlier sessions; 2015 supplies initial history |
| Signal | Close strictly above prior 20-session high; relative volume >= 1.5 |
| Feature availability | All 17 finite [version-one features](feature_dictionary.md), at signal close |
| Entry / exit | Next session open / tenth holding session close, entry counts as one |
| Base costs | Adverse 5 bps slippage and proportional 2 bps fee, per side |
| Label | Base-cost net event return strictly positive |
| Portfolio | 100,000 initial cash; ten slots; one position per stock; 10% target size |
| Seeds | 42 for every base model and sigmoid fit; 1729 for uncertainty resampling |

No extra dividend/split adjustments, forward fills, imputation, clipping,
class weighting, ticker identity or feature selection. Preserve the existing
[cash, capacity, ranking and accounting rules](portfolio_simulator.md).

The original [configs/base.yaml](../configs/base.yaml) remains the historical
draft used to hash existing ingestion/model artifacts. Freezing this separate
contract does not rewrite those artifacts or declare them retrospectively frozen.

## Dates, purging and support

Calendar dates below are inclusive; actual observations use exchange sessions.
Both learned families use the same feature-eligible events and boundaries across
all stocks. The year immediately before each evaluation is reserved for
calibration even for the uncalibrated candidate.

| Block | Base-model fit signals | Calibration signals | Evaluation signals |
|---|---|---|---|
| 2020 | 2016-01-01–2018-12-31 | 2019-01-01–2019-12-31 | 2020-01-01–2020-12-31 |
| 2021 | 2016-01-01–2019-12-31 | 2020-01-01–2020-12-31 | 2021-01-01–2021-12-31 |
| 2022 | 2016-01-01–2020-12-31 | 2021-01-01–2021-12-31 | 2022-01-01–2022-12-31 |
| 2023 | 2016-01-01–2021-12-31 | 2022-01-01–2022-12-31 | 2023-01-01–2023-12-31 |
| Final | 2016-01-01–2022-12-31 | 2023-01-01–2023-12-31 | 2024-01-01–2025-12-31 |

Fit events require completed labels with `exit_session < calibration_start`.
Calibration events require completed labels with `exit_session < evaluation_start`.
Boundary-overlapping labels are purged across every symbol. A calendar-year row
gap is not a substitute for checking event exit times. No future-training embargo
is needed in this strictly forward design. Feature history may precede a block.

All eligible evaluation signals receive scores; only completed outcomes with
`exit_session <= evaluation_end` enter metrics. End-of-block unresolved outcomes
remain visible and masked. Stop portfolio entries whose full horizon cannot fit
inside the block. Each development portfolio starts with fresh initial cash;
final portfolios run continuously through both holdout years.

Preflight uses only development coverage and counts. Base fitting needs 30
completed events and five per class; evaluation needs ten completed events and
five per class. Fix the common usable fold set before fitting any setting;
require at least three of the four annual folds and complete required coverage.
Keep every unsupported fold and its reason in reports. Never select a different
fold subset for a better-performing candidate. A candidate must complete every
common fold; failures/nonconvergence/nonfinite outputs are recorded and make it
ineligible, without replacement trials. If either family has no eligible setting,
block final pipeline selection.

Calibration needs 30 completed events and five per class in **each** common
fold's separate calibration year. If that count check fails anywhere, disable
sigmoid globally before fitting and compare uncalibrated candidates on the same
folds. A failed sigmoid fit makes that method ineligible across the common folds;
it cannot silently disappear from an average. Record all failures. The selected
final method must meet its final fit/calibration support floors; otherwise stop,
with no new boundary, fallback method or holdout inspection.

## Search and selection

The YAML list order defines setting IDs and the last tie-break. Seed repetitions,
adaptive extensions and early stopping are excluded. Pin the compatible CPU
XGBoost version in the lockfile when its runner is implemented; save dependencies
and code/config/data hashes before fitting.

| Family | Complete bounded settings | Fixed fitting rules |
|---|---|---|
| Logistic, six | C = 0.01, 0.1, 1, 10, 100, 1000 | L2; lbfgs; max_iter=2000; StandardScaler fit on base-fit rows only |
| XGBoost, twelve | Cartesian product: depth 2/3/4; learning rate 0.03/0.1; trees 100/300 | binary:logistic; hist; one CPU thread; subsample=colsample=1; min_child_weight=reg_lambda=scale_pos_weight=1; reg_alpha=gamma=0; no scaling |

These are at most six/twelve distinct base settings, not an additional grid per
seed, calibration variant or ablation. Repeated infrastructure attempts use the
same setting ID and remain logged. No outcomes-driven replacement or extra
settings. Save started/completed/failed/skipped trials, including unfavorable
results. The constant comparator uses base-fit training prevalence only.

For every setting, compare no calibration with a sigmoid fitted to **held-out
calibration-year raw margins** from its frozen base model. The sigmoid is a
one-input L2 LogisticRegression with C=1, lbfgs, max_iter=2000, seed 42, fitted
intercept and no scaling/weights. No isotonic search. Keep the base model and its
preprocessor fixed after calibration; even the uncalibrated candidate discards
the calibration year from base fitting.

Choose the calibration method per setting by lowest equal-fold macro Brier;
ties within absolute 1e-12 choose none. Rank settings within each family by
highest equal-fold mean `(average_precision - validation_prevalence)`, then
lowest macro Brier, then YAML setting order. Use the same absolute tolerance for
metric ties. AP is non-interpolated average precision, not trapezoidal PR area.
Choose the primary family by the same metrics, with logistic preferred on a tie.
Keep each family's selected pipeline for the final comparison. Pooled metrics,
PR curves and ten equal-width reliability bins are diagnostics, not selectors.
AP/Brier and economic results stay separate. Underperformance does not trigger
new settings. Development selection reuses observed outcomes and is optimistic;
only the reserved final evaluation can assess the frozen bundle on new outcomes.

## Threshold rule

After model/calibrator selection, choose one threshold **per learned family**
from `[0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]` using its saved development OOS
probabilities. Accept `probability >= threshold`, rank descending probability,
then symbol. Run the existing capacity/cash engine at base costs on each common
fold. Require at least 20 **executed** trades in every fold and at least 100
overall; candidate signals do not count as executions.

For each threshold, create the volume-ranked comparator with that ML portfolio's
daily executed-entry count as its daily entry cap, using its own cash/holdings
and descending relative volume, then symbol. It may execute fewer entries due
to its own constraints; report residual exposure differences. Maximize the
equal-fold mean of `(ML annual net total return - matched-volume annual net
total return)`. Each fold uses the full calendar year's mark-to-market path,
including zero-trade sessions. Ties within 1e-12 choose the higher threshold.
The objective may be negative; retain that evidence. Thresholds use neither
pooled event returns nor final-test outcomes.

If no threshold qualifies for either family, record insufficient support and
block final evaluation. Do not widen the grid, relax the trade floor or treat
zero trades as a successful fitted filter. Save all threshold trials.

## Prespecified robustness and uncertainty

- **Ablations:** drop one of momentum, trend, breakout, volume, volatility, candle
  structure and market context. The YAML gives exact column membership covering
  all 17 features once. For each selected family, refit base/preprocessing and
  the selected calibrator on the same chronological partitions, retaining the
  full model's eligible event set. Keep selected hyperparameters, calibration
  method and threshold fixed; no retuning or ablation-based reselection. These
  14 diagnostic variants are reported separately from the 18-setting search.
- **Costs:** zero/base/2x/4x scale both per-side slippage and fees: (0,0), (5,2),
  (10,4), (20,8) bps. Recompute fills, cash and ledgers at each scenario. Keep
  base-cost labels, predictions, thresholds and portfolio rules fixed; do not
  relabel/retrain or pick a cost scenario by performance.
- **Slices:** report every evaluation calendar year and four signal-date groups:
  SPY 20-session return negative versus >=0, crossed with SPY 20-session
  volatility below versus >= its base-fit median. Compute that median from
  distinct base-fit eligible signal sessions, once per fold/final fit; reuse it
  for calibration/evaluation and every candidate. No evaluation quantiles.
  Report event metrics and trade outcomes by entry signal's group, plus counts;
  these groups do not create new strategy portfolios. Below ten completed
  events, or for undefined one-class AP, show null metrics with counts/reasons.
  Keep empty and unfavorable slices rather than merging them.
- **Uncertainty:** paired circular moving blocks over the complete aligned daily
  XNYS return calendar, including days with no trades. Use primary length 20
  sessions and sensitivity lengths 10/60, 2,000 replicates each, NumPy
  `default_rng(1729)` restarted per block-length/comparison. Draw uniform block
  starts with replacement, wrap within the period and truncate concatenated
  blocks to the original session count. Apply identical indices to the paired
  strategies. For development, resample within each year separately in year
  order, preserving annual reset boundaries; final uses the continuous two-year
  period. Rebuild compounded paths and compute each strategy's
  `(product(1 + daily_return) ** (252 / N) - 1)`; record their difference and
  2.5/97.5 percentile interval (linear quantile interpolation). Prespecify both
  learned families versus unfiltered, volume-ranked and their own matched-volume
  baseline, at base costs; no multiplicity-adjusted significance claim. Periods
  shorter than a block or with invalid returns produce null intervals and a
  reason, without a shorter replacement block. These are exploratory dependence
  sensitivities, not independent-event confidence or proof of an edge.

## Final evaluation gate and revisions

Before accessing holdout outcomes, persist an immutable selection manifest with
this contract version and full contents, data/code/dependency hashes, all trial
IDs, common folds, both selected settings/calibrators/thresholds, primary family,
preprocessing state, final fit/calibration label cutoffs, slice medians and seeds.
Re-audit support and event-time purging using only pre-2024 outcomes. Fit the
final base models on 2016–2022 and their selected calibrators on 2023; freeze all
objects and disable training throughout 2024–2025. The uncalibrated pipeline also
uses only 2016–2022 for base fitting.

Evaluate the complete frozen bundle once on 2024-01-01–2025-12-31, jointly with
the prespecified baselines, costs, slices and uncertainty. Retain unresolved
end-of-period events and all failures. Technical repairs that do not change
predictions/accounting must be disclosed and reproduce the same frozen inputs;
any redesign or reselection after outcome inspection is exploratory and needs a
new untouched period for a fresh confirmatory claim. Negative or inconclusive
results complete the experiment equally well.

Changes before final evaluation require a new committed protocol version,
rationale and explicit record of evidence already inspected; never silently edit
a completed run's contract. Final-gate enforcement, threshold simulation and
robustness runners are subsequent implementation work. The bounded development
model-search/calibration runner has been added separately; its guide records
dependency readiness and the current stop boundary.
