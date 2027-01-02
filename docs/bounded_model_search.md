# Bounded model search and chronological calibration

`search-models` consumes the frozen version 1.0.0 research contract. It keeps the
existing `prototype`, `evaluate`, uploaded-data scoring and baseline portfolio
commands separate, and saves a new append-only development experiment.

The runner stops after selecting each family's model/calibration method and the
primary development family. **Threshold selection, ML portfolio comparisons,
robustness experiments and final-holdout evaluation are deferred.** A selected
development family is not a frozen final trading pipeline.

## Existing issue scope

| Issue | Work covered here | Remaining scope |
|---|---|---|
| [#7 — Logistic search](https://github.com/Harsh-pa-thak/Momentum-Breakout-System/issues/7) | Frozen logistic grid, purged folds, constant comparator, saved trials/models/OOS scores and verification | None in this issue's implementation scope |
| [#8 — XGBoost experiments](https://github.com/Harsh-pa-thak/Momentum-Breakout-System/issues/8) | Locked CPU dependency and the same events, folds, budget, artifact and verification paths | None in this issue's implementation scope |
| [#9 — Calibration and thresholds](https://github.com/Harsh-pa-thak/Momentum-Breakout-System/issues/9) | Separate chronological calibration years, both purged boundaries, raw/final probabilities and calibration selection | Threshold selection remains pending; do not close #9 |

The shared search infrastructure explicitly relates #7 and #8. Issue #4's
protocol freeze is already merged in PR #22; this change does not reopen it.
Feature-family ablations (#10), ML portfolios (#11), matched-volume comparisons
(#12) and robustness (#13) remain outside this delivery. The threshold objective
in #9 requires the deferred portfolio machinery, so completing calibration does
not complete that issue.

## Dependency and commands

The tree adapter requires the CPU distribution `xgboost-cpu==3.1.3`. The adapter
rejects a different version. If that distribution is absent, tree attempts are
recorded as failures; the run cannot select a primary family. Audit-only runs
need no XGBoost import.

The CPU dependency is pinned in the project and lockfile. Install the locked
environment, then audit or run the two-family development search:

```sh
uv sync --locked
uv run momentum-breakout search-models --audit-only
uv run momentum-breakout search-models
```

Use `--run PATH` for a particular original experiment and `--protocol PATH` for
the recorded contract. Source universe, data conventions, signal, execution,
portfolio settings and seed must match that contract. Upload experiments retain
their existing frozen-model scoring workflow and cannot initiate a search.
Historical ingestion configs may omit the three study dates added by the later
contract; absent dates are supplied by that contract. Explicit conflicting dates
or other configuration differences are rejected.

No new market download is performed. Every run checks its original artifacts,
then slices canonical bars at 2023-12-31 before event detection, feature building
or label construction. The 2024–2025 outcomes remain unused.

## Preflight and fitting

The four evaluation years are 2020–2023. Base fitting starts in 2016 and ends two
years before evaluation. The immediately preceding calendar year is reserved
for calibration, including for the uncalibrated candidate. Fit labels must end
strictly before calibration starts; calibration labels must end strictly before
evaluation starts, across every stock.

Before any fit, the runner records coverage, both purged boundaries, class
counts, unresolved outcomes and the common supported fold set. At least three
supported folds and complete development coverage are required. Every candidate
uses that same fold set. If calibration support fails on any common fold,
sigmoid is disabled globally before fitting; boundaries are retained.

The full YAML budget contains six logistic C values and twelve XGBoost settings.
Logistic uses base-fit-only StandardScaler and L2 regression. Trees use CPU
histograms, one thread, fixed seeds and the exact recorded number of trees;
there is no early stopping or adaptive search. The explicit numeric/DMatrix
adapter retains ordered feature names with pandas 3.x and rejects reordered or
nonfinite inference inputs. It applies no scaling or imputation to trees.
The constant comparator uses
base-fit prevalence, excluding calibration-year outcomes.

For each setting, compare its native probabilities with a one-input regularized
logistic sigmoid fitted to raw margins from the held-out calibration year.
The base model and its scaler remain fixed after calibration. Predictions retain
base margins/probabilities, calibrator identity and both label cutoffs.

Every eligible evaluation signal receives a score. Unresolved year-end events
remain in predictions with blank labels and returns. Only complete within-year
outcomes enter probability metrics.

## Selection and failures

Choose calibration per setting by lowest equal-fold macro Brier score, preferring
none for ties within 1e-12. Rank settings within each family by highest equal-fold
mean of average precision minus evaluation prevalence, then lowest macro Brier,
then YAML order. Select the primary family using the same rules, preferring
logistic on a tie. Pooled metrics, PR curves and ten equal-width reliability bins
are diagnostics only.

All base and sigmoid trials have started/completed/failed/skipped log entries.
Convergence warnings and nonfinite outputs are failures. A method must complete
every common fold to enter selection. A failed sigmoid fold excludes that method
for the setting across all common folds; successful partial predictions remain
visible. No replacement settings or favorable fold subsets are introduced.
If either family has no eligible setting, primary selection is blocked and the
CLI exits nonzero after saving the evidence.

## Saved evidence and dashboard

Runs are stored beneath the original experiment:

```text
model_search/attempts.jsonl
model_search/<id>/inputs.json
model_search/<id>/protocol.yaml
model_search/<id>/dataset.parquet
model_search/<id>/folds.parquet
model_search/<id>/membership.parquet
model_search/<id>/predictions.parquet
model_search/<id>/trials.parquet
model_search/<id>/candidates.parquet
model_search/<id>/model_<setting>__<fold>.joblib
model_search/<id>/calibrator_<setting>__<fold>.joblib
model_search/<id>/metrics.json
model_search/<id>/selection.json
model_search/<id>/manifest.json
```

Tables also have CSV exports. Inputs record the exact contract, setting budget,
source hashes, code hashes, dependency versions and lockfile hash before fitting.
Every saved export and model has a content hash. Reloading reconstructs development
features, labels, support, partitions, prediction arithmetic, probability metrics
and selection without refitting. Logistic margins, sigmoid probabilities and
AP/Brier calculations have independent NumPy checks; tree margins are recomputed
from the retained booster. Altered artifacts block display.

In **Research Results → Bounded model search**, inspect candidates, selected
models, fit/calibration/evaluation timelines, support, PR/reliability diagnostics,
predictions, all failed trials and CSV downloads. Dashboard navigation reads saved
artifacts and never fits a model or changes the recorded selection.

## Stop boundary and interpretation

The frozen threshold objective needs executed ML trades and daily-count-matched
volume portfolios. Selecting that threshold would cross into the deferred
portfolio comparisons, so `threshold_status` remains
`pending_portfolio_comparisons` and `final_evaluation_ready` remains false.
The search never invokes the portfolio engine, ablations, cost scenarios,
resampling, final fitting or holdout scoring.

The [development search report](../reports/bounded_model_search.md) records the
complete two-family experiment and the retained earlier dependency failure.

These are development selections using already-inspected years. Favorable and
unfavorable settings are retained, and selection results may be optimistic.
They do not establish portfolio usefulness or a final-holdout trading edge.

The adapter follows the official [CPU installation guide](https://xgboost.readthedocs.io/en/stable/install.html#minimal-installation-cpu-only)
and [XGBoost Python API](https://xgboost.readthedocs.io/en/stable/python/python_api.html).
The exact sigmoid implementation is the regularized one-input LogisticRegression
specified by this project's contract; it is not an implicit cross-validation
calibration wrapper.
