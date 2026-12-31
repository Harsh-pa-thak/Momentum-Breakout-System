# Data support and purged expanding-window evaluation

The **Research Results** dashboard page reads saved development audits and
evaluations. It does not train models during navigation. Select the original
research experiment in the sidebar. For an uploaded scoring run, the page offers
a button to open its source experiment; uploaded scores keep their frozen model.

Run from the repository root:

```sh
# Audit first, without fitting any model.
uv run momentum-breakout evaluate --run artifacts/prototypes/<run-id> --audit-only

# Audit again, then fit only if the recorded support requirements pass.
uv run momentum-breakout evaluate --run artifacts/prototypes/<run-id>
```

Omitting `--run` selects the latest original research experiment, excluding
uploaded scoring experiments. `--plan PATH` selects an explicit evaluation
protocol. Every invocation creates a separate directory under
`<source-experiment>/evaluations/<id>/`. Failed attempts remain in `attempts.jsonl`;
partial exports have no discoverable manifest.

## Recorded protocol

[configs/evaluation.yaml](../configs/evaluation.yaml) records the following before
the multi-fold evaluation runs. Four initial training years precede the first
validation year, with four remaining development years for evaluation. These
boundaries were not selected by comparing fold performance:

| Fold | Training signal history | Validation signals |
|---|---|---|
| 2020 | 2016–2019, purged by label end | 2020 |
| 2021 | 2016–2020, purged by label end | 2021 |
| 2022 | 2016–2021, purged by label end | 2022 |
| 2023 | 2016–2022, purged by label end | 2023 |

Each fold needs at least 30 training events with five examples of each class,
and ten completed validation events with five examples of each class. At least
three folds must pass support checks before any model fitting. Incomplete
development coverage also blocks fitting. Unsupported folds remain in all
support/trial tables. These are minimum operational checks, not evidence of
statistical power or independent observations.

The model setting is unchanged from the prototype: 17 features, training-only
StandardScaler and L2 logistic regression with C=1, max_iter=2000 and the source
experiment's seed. There is no hyperparameter search, calibration fitting or
trade-selection threshold. The 2023 prototype had already been inspected; this
is development evidence, not a newly untouched test. The complete final research
contract and broader experiment budget were still draft at that run. The
[version 1.0.0 contract](research_contract.md) now freezes the next M4/M5 protocol,
including distinct base-fit/calibration years. This command continues to run the
original fixed-C plan; it does not implement that bounded search.

The proposed 2024–2025 holdout remains reserved. Its bars are removed before
detector, feature, label, support and EDA calculations. No holdout targets,
predictions or fitted statistics are produced. The existing source-artifact
verification can still check retained data provenance without evaluating holdout
outcomes.

## Exact event-time rules

All stocks share each fold's validation dates. For a validation start `V_start`,
a training event must satisfy all of:

```text
signal_session >= training_start
signal_session < V_start
exit_session < V_start
feature_eligible and outcome complete
```

A prior signal whose exit is on or after `V_start` is **purged**. It cannot train
that fold even if its eventual outcome is present in the retained dataset. A
fixed number of event rows is not a substitute: different stocks can signal on
the same date, and labels span exchange sessions.

Every feature-eligible signal within the validation year receives a prediction.
Only complete outcomes ending by that year's final date enter its metrics. The
last signals of the year retain scores but have blank label/net-return fields
in validation predictions. In a later fold, those outcomes may enter training
once their exits precede that later validation boundary.

Historical feature lookbacks may reach into earlier years because that history
was observable at the signal. Preprocessing sees only the purged training rows.

## What the audit contains

- Coverage by stock/benchmark and development year, including missing sessions,
  invalid bars and first/last observations. Stocks with zero events remain visible.
- Raw versus feature-eligible event counts by year and stock, with ineligible
  events, completed/censored outcomes and positive/negative class counts.
- Fold training counts, class support, maximum training label-end date,
  purged counts and validation complete/unresolved counts.
- One membership row per event per fold, identifying training, purged,
  validation or excluded observations and the reason.
- Development-only feature distributions, missing/nonfinite counts, feature
  correlations and descriptive feature/label correlations.
- Daily event clustering, including exchange sessions with zero detections.

Yearly support tables censor outcomes at each signal year's end. The underlying
development dataset retains outcomes known by the overall development end;
fold membership independently applies its earlier as-of limits. EDA is
descriptive and does not change the feature set or fitted preprocessing.

## Prediction metrics

For each fold, the constant comparator predicts its **training** positive rate:
`p_constant = positive training events / all training events`.

Brier score is `mean((probability − observed_label)^2)`; lower is better. AP is
scikit-learn's non-interpolated average precision, summarizing precision weighted
by increases in recall. Higher is better. A constant score's AP within a
two-class fold equals that validation fold's prevalence. Pooled constant AP need
not equal pooled prevalence because different folds can have different training
prevalences and hence different constant scores.

Macro metrics give each completed fold equal weight. Pooled metrics use all
completed OOS events together; pooled AP is not an average of fold AP values.
Unresolved outcomes are excluded from both. AP is undefined for empty or
one-class evaluation sets and is stored as `null`, rather than inventing a score.

Precision–recall curves and ten fixed equal-width reliability bins are saved for
each fold and the pooled predictions. Empty bins keep count zero and undefined
means; a probability of exactly one belongs to the final bin. Reliability plots
are diagnostics, not fitted calibration. Cross-stock and overlapping-horizon
dependence prevents treating event counts as independent evidence.

## Saved artifacts and verification

Each run saves CSV and Parquet audit/membership/prediction tables, fitted model
files per completed fold, PR/calibration tables, the exact plan, metric JSON and
a manifest. The manifest includes source-data/config hashes, output hashes,
code/dependency hashes, seed, model IDs, trial status and limitations.

Before completion, the pipeline reloads its exports, rebuilds the development
dataset and support tables from the retained source, and checks exact table
equality. It also checks boundary inequalities, purged event sets, complete
prediction coverage, training-only means/variances/scales, constant probabilities,
NumPy reconstruction of logistic margins/probabilities, and all metric/diagnostic
tables. Datetime columns have a stable nanosecond resolution across Parquet.

Tests mutate reserved prices and later-year features, check hand-built boundary
cases and probability arithmetic, block unsupported/audit-only fits, expose
failed trials and altered artifacts, and exercise the dashboard with original
and uploaded experiments. See [the development result](../reports/expanding_evaluation.md).
