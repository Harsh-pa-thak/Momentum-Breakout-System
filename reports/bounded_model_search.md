# Bounded development model search

Run: `20270102T102324-240c6056`, generated on 2027-01-02 beneath original experiment
`20261226T073351-3dc1226d`. The full frozen budget completed: **72 base fits and
72 sigmoid fits**, covering six logistic settings and twelve CPU XGBoost settings
across four shared development folds. All 36 setting/method candidates are
eligible; unfavorable results are retained.

No market download, ML portfolio comparison, robustness experiment or 2024–2025
outcome evaluation was performed. The original data, models and earlier attempts
were retained. This is development selection, not a completed final experiment.

## Existing issues and stop boundary

| Issue | Delivery status |
|---|---|
| [#7 — Logistic search](https://github.com/Harsh-pa-thak/Momentum-Breakout-System/issues/7) | Implemented and development-validated in this change |
| [#8 — XGBoost experiments](https://github.com/Harsh-pa-thak/Momentum-Breakout-System/issues/8) | CPU 3.1.3 locked; twelve-setting experiment and verification complete |
| [#9 — Calibration and thresholds](https://github.com/Harsh-pa-thak/Momentum-Breakout-System/issues/9) | Calibration implemented; threshold selection deferred, so this issue remains incomplete |

Issue #4 is already merged through PR #22. This work does not reopen it.
Feature-family ablations (#10), ML portfolios (#11), matched-volume comparisons
(#12) and robustness (#13) were not implemented. The frozen threshold objective
in #9 needs the deferred portfolio machinery; `threshold_status` remains
`pending_portfolio_comparisons` and `final_evaluation_ready` remains false.

## Chronological support

Both base-fit and calibration label boundaries are purged across all stocks.
The preceding year is reserved for calibration even when none is selected.

| Evaluation year | Base-fit events | Calibration events | Complete evaluation outcomes | Fit-boundary purges | Calibration-boundary purges |
|---|---:|---:|---:|---:|---:|
| 2020 | 744 | 226 | 213 | 0 | 17 |
| 2021 | 970 | 213 | 203 | 17 | 11 |
| 2022 | 1,200 | 203 | 132 | 11 | 2 |
| 2023 | 1,414 | 132 | 192 | 2 | 0 |

Each setting/method scores all 761 eligible validation signals: 740 complete
outcomes and 21 unresolved year-end events. Scores remain visible for unresolved
events, with labels and returns blanked. The complete export has 27,396 prediction
rows. All four folds meet the frozen class and calibration support floors.

## Selection

First choose calibration by equal-fold macro Brier, then rank settings by macro
average-precision lift over validation prevalence, then Brier and frozen order.
Pooled metrics are diagnostics. No portfolio return or holdout outcome enters
any selection decision.

| Family | Selected setting | Calibration | Macro AP | Macro AP lift | Macro Brier |
|---|---|---|---:|---:|---:|
| logistic | C=1 | none | 0.573651 | 0.033545 | 0.249460 |
| xgboost | depth 2, rate 0.03, 100 trees | none | 0.579711 | 0.039605 | 0.249014 |

**Primary development family: XGBoost.** Its higher macro AP lift wins under
the recorded rule. This is a development recipe, not a frozen final pipeline.

Both selected families have worse macro Brier than the constant comparator
(0.248305). Better development ranking does not establish calibrated certainty
or portfolio usefulness. Selection reuses inspected years and can be optimistic.

## Every model setting after calibration selection

All methods, including the unselected method for each setting, remain in saved
candidate/metric tables and the dashboard. The table below applies only the
frozen per-setting calibration decision before ranking settings.

| Setting | Parameters | Calibration chosen | Macro AP lift | Macro Brier |
|---|---|---|---:|---:|
| logistic-01 | C=0.01 | none | 0.025342 | 0.248321 |
| logistic-02 | C=0.1 | none | 0.029568 | 0.248944 |
| logistic-03 | C=1 | none | 0.033545 | 0.249460 |
| logistic-04 | C=10 | none | 0.033000 | 0.249590 |
| logistic-05 | C=100 | none | 0.033029 | 0.249606 |
| logistic-06 | C=1000 | none | 0.033056 | 0.249608 |
| xgboost-01 | depth 2, rate 0.03, 100 trees | none | 0.039605 | 0.249014 |
| xgboost-02 | depth 2, rate 0.03, 300 trees | sigmoid | 0.006400 | 0.251778 |
| xgboost-03 | depth 2, rate 0.1, 100 trees | sigmoid | 0.011734 | 0.251550 |
| xgboost-04 | depth 2, rate 0.1, 300 trees | sigmoid | -0.004931 | 0.252105 |
| xgboost-05 | depth 3, rate 0.03, 100 trees | sigmoid | 0.014583 | 0.252474 |
| xgboost-06 | depth 3, rate 0.03, 300 trees | sigmoid | 0.009146 | 0.252105 |
| xgboost-07 | depth 3, rate 0.1, 100 trees | sigmoid | 0.015697 | 0.252105 |
| xgboost-08 | depth 3, rate 0.1, 300 trees | sigmoid | 0.003084 | 0.251957 |
| xgboost-09 | depth 4, rate 0.03, 100 trees | sigmoid | -0.004707 | 0.254891 |
| xgboost-10 | depth 4, rate 0.03, 300 trees | sigmoid | -0.011138 | 0.252821 |
| xgboost-11 | depth 4, rate 0.1, 100 trees | sigmoid | 0.001671 | 0.251634 |
| xgboost-12 | depth 4, rate 0.1, 300 trees | sigmoid | -0.006956 | 0.252087 |

For example, the uncalibrated `xgboost-04` has higher AP lift than the winning
base setting, but the frozen Brier rule selects its sigmoid variant; that variant
has negative AP lift and is not the winning pipeline. Skipping calibration
selection to choose a more favorable AP would change the prespecified procedure.

## Reproducibility and retained attempts

CPU XGBoost 3.1.3 is pinned in the project and lockfile. The explicit numeric and
named-DMatrix adapter preserves feature order with pandas 3.x, rejects reordered
or nonfinite inputs and applies no scaling or imputation. Models use CPU
histograms, one thread, seed 42 and fixed tree counts without early stopping.

The earlier attempt `20270102T100730-c38c8a72` remains available. It completed
logistic/calibration fits and recorded 48 missing-dependency tree failures plus
48 skipped calibration stages. After dependency installation and the adapter
compatibility repair, the full run used the same setting IDs and frozen budget;
no replacement settings, extra seeds or outcome-driven extensions were added.

Before fitting, each run saves the exact protocol, source/code/dependency hashes
and setting budget. Reloading reconstructs development features, labels, support,
both purged boundaries, prediction arithmetic, metrics and selection without
refitting. All saved exports/models have hashes; changed artifacts block display.

## Validation

- All 24 focused search/support/artifact/CLI/dashboard tests passed with the real
  pinned CPU XGBoost dependency, including feature-order rejection and saved-model
  round trips. Tree execution is required rather than silently skipped.
- The full real-data experiment reloaded and independently verified all 72 base
  models and 72 calibrators, complete scores, masked outcomes, NumPy AP/Brier and
  deterministic selection.
- The complete offline suite passed: **158 tests, no skips**, in 233.04 seconds.
- Ruff lint/format, configuration/protocol validation, the worked example and
  `git diff --check` passed.
- `uv sync --locked` and wheel/sdist builds passed. Both distributions installed
  into fresh environments outside the checkout with locked cached dependencies,
  including CPU XGBoost; package imports and offline CLI smoke checks passed.

Run commands and artifact layout are in the [implementation guide](../docs/bounded_model_search.md).
