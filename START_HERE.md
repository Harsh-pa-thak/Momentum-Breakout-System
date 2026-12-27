# Start here — actual outputs

The reference dataset was captured December 26, 2026. This is a runnable research prototype with a local dashboard.

Downloaded histories, uploaded CSVs, and fitted model artifacts are local-only and
are not committed to Git. The artifact links below describe the author’s saved
reference run; on a fresh clone, first follow the README fetch/train commands or
provide compatible data. Counts describe that reference snapshot.

**Open [Momentum Lab](http://127.0.0.1:8501)** to see the data, detections,
predictions, and historical replay in one place. Restart it from the repository
root with `uv run streamlit run app/dashboard.py`.

The **Learn the method** view explains the formulas and research sources; the
**Data quality** view shows the independent consistency checks.
See [the research review](docs/research_review.md) and
[verification report](reports/verification.md) for the scope and limits.

| Component | What exists | Open it |
|---|---|---|
| Universe | 50 recorded stocks; SPY is separate | [Selection and full list](docs/universe_selection.md) |
| Dataset | 141,066 canonical bars across 51 symbols, 2015–2025 | [Parquet dataset](data/batches/20261226T072736-e6f9b016/bars.parquet) |
| Data checks | All 51 passed; no missing expected sessions or invalid OHLC found | [Readable audit](data/batches/20261226T072736-e6f9b016/audit.md) |
| Detection | 2,276 price/volume rule hits | [Detected breakouts CSV](data/batches/20261226T072736-e6f9b016/events.csv) |
| Features | 17 implemented formulas using completed bars | [Feature dictionary](docs/feature_dictionary.md) |
| Predictions | 200 saved 2023 probability estimates | [Predictions CSV](artifacts/prototypes/20261226T073351-3dc1226d/predictions.csv) |
| Model | Logistic pipeline trained on 1,548 earlier events | [Saved local model](artifacts/prototypes/20261226T073351-3dc1226d/model.joblib) |
| Results | Development metrics and provenance | [Prototype report](artifacts/prototypes/20261226T073351-3dc1226d/report.md), [full manifest](artifacts/prototypes/20261226T073351-3dc1226d/report.json) |

The detection CSV includes 153 rule hits in the 2015 warm-up year. They are not
supervised research events: the 2016–2025 proposed study has 2,123 rule hits.
Feature eligibility is checked separately before a model uses an event.

## What the prediction means

Each probability estimates whether a historical breakout would have a strictly
positive ten-session return after the configured costs. The signal is observed
after close, entry is the next open, and exit is the tenth holding-session close.
These are historical development predictions, not current live forecasts.

Training uses 2016–2022 events whose labels finish before 2023. The first fixed
model scores every eligible 2023 event, with scaling fitted only on training data.
192 outcomes are complete; 8 year-end horizons remain unresolved.
The proposed 2024–2025 final holdout has not been used for labels or modeling.

| 2023 development metric | Result |
|---|---:|
| Average precision, model | 0.5795 |
| Positive-label prevalence / constant-score AP | 0.5260 |
| Brier score, model (lower is better) | 0.2535 |
| Brier score, constant training-prevalence baseline | 0.2495 |

The ranking result is above prevalence, while probability error is worse than
the constant baseline. One development year does not establish model usefulness.
Probabilities are uncalibrated; no profit or trading-edge claim is supported.

## Run it yourself

From the repository root:

```sh
uv sync --locked
uv run momentum-breakout validate-data
uv run momentum-breakout build-events
uv run momentum-breakout prototype
```

These commands use the latest local batch. To fetch another batch, run
`uv run momentum-breakout fetch --full`. Existing provider snapshots are reused;
`--refresh` retains a new response instead of replacing old source data.

## What remains

The portfolio simulator, expanding development folds, XGBoost, calibration,
threshold selection, final-holdout evaluation, and portfolio-level replay are still
unbuilt. The full specification remains the roadmap. The current research
configuration is a draft, with a documented convenience universe and its
survivorship and adjustment limitations.

Validation completed: 67 offline tests, Ruff lint/format checks, package build,
and an independent reconciliation of every canonical symbol, all detector outputs,
all saved features/labels, and all 200 probabilities. The browser replay was also
checked before and after reveal. Details and limits are in the verification report.

## Upload your own data

Choose **Upload CSVs** in the dashboard, supply stocks and SPY, map the fields,
validate, and score with a saved model. See [the upload guide](docs/bring_your_own_data.md)
and [specification progress](docs/project_status.md). Uploaded experiments remain
separate from the research data.
