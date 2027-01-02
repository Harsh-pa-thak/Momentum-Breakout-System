# Momentum Breakout System

Do price, volume, and market-context features help a model select stronger stock
breakouts than a fixed price-and-volume strategy?

**Working now:** a documented 50-stock universe, local market-data ingestion,
immutable provider snapshots, canonical-data audits, breakout detection, 17
features, ten-session outcome labels, and an initial logistic model that scores
2023 development events using earlier training data. A local Streamlit dashboard
brings the data, detections, predictions, historical replay, verification, and
methodology into one place. Baseline portfolios now add cash and position
ledgers, fees, deterministic selection, daily equity curves and recorded skips.
Development research also includes a support audit and purged annual
expanding-window evaluation of the fixed logistic model and constant comparator.

The [bounded model-search runner](docs/bounded_model_search.md) now adds the
logistic/XGBoost search and chronological calibration, with saved trials,
model selection and dashboard inspection. CPU XGBoost is locked at 3.1.3;
the [development search report](reports/bounded_model_search.md) records the
two-family results and remaining portfolio-dependent threshold work.

**Still to build:** ML-filtered and exposure-matched portfolios, threshold
selection, robustness experiments, final-holdout evaluation, and
portfolio-level replay accounting. The current predictions are an exploratory prototype,
not the completed research system. See [the implementation status](docs/project_status.md).

Use the launch instructions below to open the dashboard.

## Open the dashboard

```sh
uv sync --locked
uv run momentum-breakout verify-run
uv run streamlit run app/dashboard.py
```

Open [Momentum Lab](http://127.0.0.1:8501). The first load independently verifies
the selected run; later interactions reuse the checked artifacts. A failed
verification blocks that run from display. No market downloads or model refits
happen in the dashboard.

- **Overview:** coverage, rule-hit counts, saved scores, and prototype limitations.
- **Market explorer:** symbol/date filters, adjusted candlesticks, prior highs,
  volume references, detection tables, and CSV exports.
- **Breakout replay:** a saved 2023 decision, exact reference window, logistic
  contributions, and an explicit ten-session outcome reveal. Changing the signal
  date, event, or model resets reveal.
- **Predictions:** all 200 saved scores, optional development outcomes, and
  calibration evidence. Display filters do not change the saved model or metrics.
- **Portfolios:** run and compare alphabetical and volume-ranked baselines; inspect
  equity, drawdown, cash, holdings, costs, completed trades and every skipped signal.
- **Research Results:** coverage and class support, purged fold timelines, OOS
  logistic/constant metrics, PR/calibration diagnostics and development feature audits.
- **Data quality:** independent checks, corporate actions, coverage, and provenance.
- **Learn the method:** formulas, timing, costs, exact feature conventions, and
  research-source explanations.

Read [the research review](docs/research_review.md) and
[the verification report](reports/verification.md). The review includes recent
2025–2026 working papers, with access limitations recorded. It distinguishes
momentum evidence from the unvalidated exact 20 / 1.5 / 10 parameter combination.

## Set up and run

Install [uv](https://docs.astral.sh/uv/), then run from the repository root:

```sh
uv sync --locked
uv run momentum-breakout validate-config
uv run momentum-breakout fetch             # AAPL, NVDA, JPM, SPY pilot
uv run momentum-breakout fetch --full      # All 50 stocks plus SPY
uv run momentum-breakout validate-data     # Rebuild latest batch offline
uv run momentum-breakout verify-run        # Independent formulas/artifact audit
uv run momentum-breakout build-events     # Save detections to CSV and Parquet
uv run momentum-breakout prototype        # Save 2023 development predictions
uv run momentum-breakout backtest         # Simulate latest saved experiment's score window
uv run momentum-breakout evaluate --audit-only # Audit original development data without fitting
uv run momentum-breakout evaluate         # Fit/evaluate the recorded expanding folds
uv run momentum-breakout search-models --audit-only # Audit frozen fit/calibration/evaluation partitions
uv run momentum-breakout search-models    # Bounded model/calibration search; needs CPU XGBoost
```

Fetch prints its audit and dataset paths. The following commands default to the
latest ingestion batch; --batch PATH selects a particular batch. Run commands
from the root so saved relative artifact paths resolve consistently.

The project uses Python 3.12, with resolved dependencies pinned in uv.lock.
Initial setup and new Yahoo requests need network access. Cached fetches, data
rebuilds, event detection, model fitting, and tests use local files. --refresh
saves a new provider snapshot rather than overwriting an old response.

## Find the dataset, detections, and predictions

```text
data/latest.json                         Points to the latest ingestion batch
data/snapshots/<symbol>/<request>/<id>/   Retained response and fetch metadata
data/batches/<id>/audit.md                Readable symbol coverage/exclusions
data/batches/<id>/audit.json              Gaps, actions, hashes, and provenance
data/batches/<id>/bars.parquet            Combined passed canonical bars
data/batches/<id>/events.csv              Every detected stock/date breakout
artifacts/prototypes/<id>/report.md       Prototype results and limitations
artifacts/prototypes/<id>/predictions.csv Every eligible 2023 model score
artifacts/prototypes/<id>/features.parquet Development event features
artifacts/prototypes/<id>/labels.parquet   Complete and unresolved outcomes
artifacts/prototypes/<id>/model.joblib     Saved local logistic pipeline
artifacts/prototypes/<id>/portfolios/<id>/ Baseline ledgers, curves, metrics and hashes
artifacts/prototypes/<id>/evaluations/<id>/ Support audits, folds, OOS scores, models and metrics
artifacts/prototypes/attempts.jsonl        Started/completed/failed attempt log
```

These histories and model outputs stay in ignored local storage. No downloaded
market histories are committed as fixtures. Offline tests use synthetic prices.

## Data conventions

[The universe record](docs/universe_selection.md) explains the convenience sample
and survivorship bias. SPY supplies market context and is never a stock candidate.
The requested window is 2015–2025, with 2015 available for warm-up; the proposed
study is 2016–2025. The [version 1.0.0 research contract](docs/research_contract.md)
now freezes those dates, bounded search, calibration, threshold and robustness
rules in [a separate protocol](configs/research_protocol.yaml). Validate it with
`uv run momentum-breakout validate-protocol`; this opens no market dataset.
The historical base config remains unchanged for existing artifact provenance.
The bounded-search runner stops before portfolio-dependent threshold selection;
the final-evaluation runner remains subsequent work.

The yfinance adapter explicitly records its adjustment/action options. Provider
OHLC and adjusted close are retained. Canonical OHLC multiplies by Adj Close /
Close once; no second dividend or split cash adjustment is applied. These are
adjusted synthetic research units, not historical executable dollar quotes.

Volume is retained as supplied with its basis marked unverified. Signals are
ineligible on a split session and the next twenty sessions. Missing executable
bars are never forward-filled; failed and quarantined symbols remain visible in
the audit. CSV/Parquet imports use the same audit path:

```sh
uv run momentum-breakout import-data AAPL /path/to/provider.csv
```

Imports require Date/session or a datetime index, plus Open, High, Low, Close,
Adj Close, Volume, Dividends, and Stock Splits. A single symbol is expected.
Adjusted close and action fields must be supplied explicitly; the adapter does
not guess a corporate-action convention.

The sidebar **Upload CSVs** page now combines multiple stock CSVs and the SPY
benchmark into one validated dataset, then scores with an existing model and saves
a new experiment. See [the upload guide](docs/bring_your_own_data.md). The CLI
single-symbol import remains available for individual file audits.

The full specification remains partially implemented. See
[progress by milestone](docs/project_status.md) for the exact remaining work.

The **Portfolios** page works with original and uploaded experiments. Read
[the simulator guide](docs/portfolio_simulator.md) for the cash and fee formulas,
metric conventions and saved artifacts, and
[the baseline verification result](reports/portfolio_baseline.md) for the real
2023 run. The benchmark has different exposure and is shown as market context.

## Understand the first model

The named prototype uses one regularized logistic setting (C=1), training-only
scaling, 2016–2022 training events, and 2023 evaluation. Training outcomes ending
in 2023 are purged. It saves probabilities for every feature-eligible 2023 event,
including unresolved year-end horizons; only complete outcomes enter metrics.
It does not use 2024–2025 outcomes or tune a threshold. Probabilities are
uncalibrated estimates, and no portfolio-performance claim follows from them.

The [expanding evaluation guide](docs/expanding_evaluation.md) describes the
separate 2020–2023 development folds. Earlier training windows expand from 2016;
label-end dates determine purging across every stock. Audit-only runs fit nothing,
and model fitting requires sufficient coverage and at least three supported
folds. The original prototype and uploaded-data scoring remain available.

Exact formulas are in [the feature dictionary](docs/feature_dictionary.md).
[The hand calculation](docs/worked_example.md) explains the entry, exit, and costs;
the production label function is checked against it.

## Verify

Pull requests require passing test and packaging checks. See
[CI and automated review](docs/ci.md) for the free Ruff/reviewdog reviewer,
inline fix suggestions, package smoke tests and branch protection settings.

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run momentum-breakout validate-protocol
uv run momentum-breakout worked-example
```

CI uses synthetic data without market downloads. Tests check adjustment arithmetic,
gaps, splits, snapshot reuse/tampering, label horizons, future-bar isolation,
training-only scaling, and an offline ingestion-to-predictions fixture. A model's
predictive success is never a test assertion.

Dashboard tests additionally check future masking, reveal resets, saved views,
missing artifacts, and detection of altered features, labels, probabilities and
portfolio ledgers. Portfolio tests reconcile a trade by hand and check daily
valuation, cash/capacity limits, deterministic ranking, missing bars and timing.

## Contributing

Follow the [contribution guide](CONTRIBUTING.md) to start an issue-linked branch,
validate a focused change and open a PR using the repository template. See
[CI and automated review](docs/ci.md) for required checks and fix suggestions.
