# Development support audit and expanding evaluation

Source experiment: `20261226T073351-3dc1226d`, the existing 50-stock convenience
universe with SPY as benchmark. The retained canonical Yahoo/yfinance dataset has
SHA-256 `d804bc40afb5a0e1c32753c8aee910d63564f68738c3ee13b7706e6ed2d5270a`.
No new market download or source-model overwrite was needed.

The protocol in [configs/evaluation.yaml](../configs/evaluation.yaml) was recorded
before this multi-fold run. The earlier 2023 prototype had already been inspected;
these are development results. No 2024–2025 labels, predictions or evaluation
metrics were produced. At that run the final research contract and M4 search and
threshold rules were unfinished. The subsequently
[frozen version 1.0.0 contract](../docs/research_contract.md) records the next
experiments; it does not change these historical results.

## Support audit

There are 1,748 raw 2016–2023 development detections, all feature eligible under
the existing rules. Another 153 detections before 2016 are excluded as warm-up.
The coverage audit includes every stock and the benchmark in each development
year, including zero-event stock-years. No required development sessions are
missing. All four proposed validation folds meet the recorded support floors.

| Validation year | Purged training size | Boundary events purged | Validation scored | Complete outcomes | Unresolved |
|---|---:|---:|---:|---:|---:|
| 2020 | 970 | 17 | 224 | 213 | 11 |
| 2021 | 1,200 | 11 | 205 | 203 | 2 |
| 2022 | 1,414 | 2 | 132 | 132 | 0 |
| 2023 | 1,548 | 0 | 200 | 192 | 8 |
| Total validation | — | — | 761 | 740 | 21 |

Training always begins in 2016. Training label ends must strictly precede the
validation year's start across every symbol. Year-end validation signals keep
their scores, with outcomes blanked if exits fall after that year's end.

The last training label ends are 2019-12-31, 2020-12-30, 2021-12-31 and
2022-12-29, respectively. Purging is based on these event exit timestamps rather
than a fixed number of multi-stock event rows.

## Fixed-model development results

Each fold fits StandardScaler on its purged training set, then the existing L2
logistic setting C=1, max_iter=2000, seed 42. The constant comparator predicts
that fold's training prevalence. There is no search, calibration fitting,
feature selection or trade-selection threshold.

| Fold | Logistic AP ↑ | Constant AP ↑ | Logistic Brier ↓ | Constant Brier ↓ |
|---|---:|---:|---:|---:|
| 2020 | 0.5699 | 0.5023 | 0.2500 | 0.2518 |
| 2021 | 0.5977 | 0.5714 | 0.2486 | 0.2463 |
| 2022 | 0.5717 | 0.5606 | 0.2492 | 0.2468 |
| 2023 | 0.5795 | 0.5260 | 0.2535 | 0.2495 |
| Macro, equal fold weight | 0.5797 | 0.5401 | 0.2503 | 0.2486 |
| Pooled, 740 completed events | 0.5726 | 0.5198 | 0.2504 | 0.2488 |

AP is non-interpolated average precision. Each fold's constant AP equals its
validation prevalence. The pooled constant AP differs because the comparator's
training prevalence varies across folds; its pooled scores are not one constant.

Logistic AP exceeds the constant comparator in all four observed development
folds. Its Brier score is better only in 2020 and worse in the other three folds,
as well as overall. This is mixed evidence: these probabilities are not shown to
be well calibrated, and no economic or final-holdout edge is established. The
convenience universe and dependent, overlapping event outcomes limit inference.

The new 2023 fold reproduces every original prototype probability with maximum
absolute difference **0.0**. The original 2023 replay and uploaded frozen-model
scores remain separate from the new multi-fold artifacts.

## Verification and delivery

Audit-only and fitted runs both reload their exports and rebuild the development
dataset, support counts, membership and feature audits from the retained source.
Checks cover temporal inequalities, purged event sets, training-only scaler
statistics, validation-year outcome masking, complete score coverage, NumPy
logistic arithmetic, AP/Brier calculations and saved PR/calibration tables.

Tests cover timestamp export resolution, future-price isolation, later-fold
feature changes, support failures with no fitting, explicit failed trials,
hand-calculated Brier/constant scores, calibration endpoints, source-model
reproduction, altered-file rejection and dashboard navigation without fitting.

Open **Research Results** for fold timelines, class support, coverage,
feature distributions/correlations, PR curves, reliability counts, predictions,
trials and CSV downloads. Artifacts remain in the ignored local data directories;
this report, code, protocol and offline synthetic tests are committed.

In one real-data AppTest timing check with the source experiment already loaded,
initial research verification took 15.94 seconds and a cached fold interaction
took 0.73 seconds. This is a development-machine observation, not a general
performance guarantee. First-load verification rebuilds the audit; later
interactions reuse the checked artifacts, with source/output changes invalidating
the cache.

The bounded logistic/XGBoost experiment and calibration/threshold protocol is now
frozen for subsequent M4 implementation. Keep the annual evaluation boundaries,
apply the contract's distinct chronological calibration years, and retain
unfavorable results. ML portfolio filtering, exposure-matched baselines, cost
sensitivities, uncertainty summaries and the one-time final holdout remain later
work. See [the implementation guide](../docs/expanding_evaluation.md).
