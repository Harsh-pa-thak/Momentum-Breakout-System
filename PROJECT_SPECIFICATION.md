# Momentum Breakout System — Quant ML Project Specification

Status: agreed project direction; proposed version-one implementation requirements.

## 1. Purpose and research question

Build a portfolio project for quant and data-science roles that is also understandable enough to implement and explain independently. The product is a reproducible research pipeline with a lightweight dashboard, rather than an execution platform.

**Research question:** Do price, volume, and market-context features help a machine-learning model select stronger stock breakouts than a fixed price-and-volume strategy?

**Signature feature:** An interactive, out-of-sample market replay. A viewer sees the information available on a historical signal date, the model's prediction and explanation, and then reveals the following ten trading sessions.

Success means producing trustworthy evidence and a clear explanation. Beating the baseline is an experimental outcome, not a release requirement.

## 2. Intended users and use cases

| User | Main use case |
|---|---|
| Project author | Learn data preparation, financial labeling, temporal validation, modeling, and portfolio accounting through a complete experiment |
| Quant or DS interviewer | Inspect the hypothesis, assumptions, implementation, out-of-sample evidence, and failure analysis |
| Dashboard visitor | Explore historical signals and understand why the model scored them as it did |
| Future researcher | Reproduce a run, change one assumption, and compare results |

Main workflow: select a saved experiment → inspect data coverage → compare results → replay a historical decision → reveal its outcome → export evidence.

## 3. Version-one scope

- US-listed stocks, long-only, daily regular-session bars.
- An initial fixed research universe of 50 stocks, expandable to 100 after a sample-size audit.
- Target approximately ten completed calendar years, plus at least 252 earlier sessions for feature warm-up. Freeze exact dates before modeling.
- One broad-market ETF series as context and a reference benchmark; exclude it from stock candidates.
- One breakout rule, one ten-session outcome definition, approximately 15–20 features.
- Two learned models: regularized logistic regression and XGBoost classification.
- Simple non-ML baselines, chronological evaluation, realistic-enough research accounting, and explicit limitations.
- A local Streamlit dashboard using saved artifacts, including explainable historical replay.
- A reproducible report, meaningful tests, setup instructions, and a short demonstration.

Outside version one: live orders, broker connections, intraday feeds, shorting, leverage, options, news/NLP, deep learning, reinforcement learning, online retraining, extensive optimization, user accounts, and a separate frontend/backend service.

## 4. Data requirements and limitations

### 4.1 Source and universe

Use a provider interface with a provisional yfinance adapter for local educational research and a CSV/Parquet import adapter. The provider is replaceable; data access should not be embedded in signal or modeling code.

yfinance describes its intended research/educational use and points to Yahoo's data-use terms. Treat public hosting and redistribution as a separate data-rights decision: the default public repository contains code, synthetic fixtures, and derived reports rather than downloaded market histories. [Official project README](https://github.com/ranaroussi/yfinance/blob/main/README.md)

Freeze a manually documented stock list before examining strategy outcomes. Store selection rationale and snapshot date. A list of currently surviving stocks is a convenience universe, not historical index membership. Claims must remain conditional on that universe; a broad-market or investable-universe claim requires point-in-time constituents and delisting coverage in a later release.

Do not filter historical candidates using today's market cap, valuation, or other current metadata. Sector annotations, if added, are descriptive unless historically valid metadata is available.

### 4.2 Price and corporate-action convention

- Retain the provider response and separate canonical research bars.
- Explicitly configure and record adjustment options; never depend on downloader defaults. yfinance exposes OHLC adjustment and action-download settings. [Download documentation](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html)
- Version one uses consistently dividend-and-split-adjusted OHLC as **synthetic research price units** for features, labels, portfolio valuation, and benchmarks. They are proxies, not historical executable dollar quotes.
- Do not add dividend cash payments again or apply a second split adjustment to that adjusted ledger.
- Record volume treatment separately. Validate relative-volume features around split dates; normalize volume to a consistent split basis when supported, otherwise mark those feature windows ineligible using action information known by the signal date.
- Avoid absolute dollar-price and dollar-volume eligibility filters in version one, because retrospective adjustment changes those levels.
- Preserve action metadata and adjustment provenance. Retrospectively downloaded data is not a true historical data vintage; disclose revisions and adjustment limitations.
- An upgrade to raw-price execution requires verified raw bars, share-count changes for splits, and dividend cash accounting. That is not silently interchangeable with the first research convention.

### 4.3 Validation and storage

Validate unique symbol/session keys, sorted dates, exchange sessions, nonnegative volume, positive OHLC, high/low consistency, missing fields, sufficient lookback, corporate-action anomalies, and benchmark alignment. Never forward-fill missing executable bars or manufacture volume.

Distinguish holidays from missing expected sessions. Quarantine unexplained gaps and unresolved actions; report exclusions. If an open simulated position crosses an unexplained data gap, fail that run pending resolution instead of silently dropping the position. Missing future outcomes remain censored/unresolved and are counted in the data report.

Store:

- Immutable provider snapshots and fetch metadata.
- Canonical bars and event datasets in Parquet.
- Run index and artifact references in SQLite.
- Configuration, dependency lockfile, random seeds, source revision, and content hashes with each run.

The data report must show symbol coverage, exclusions, event counts by year, label prevalence, overlap, missing outcomes, and class counts in each proposed split. Do not assume the initial universe provides enough events for stable inference.

## 5. Strategy and target definition

The numeric settings below are fixed starting assumptions for research, not recommended trading parameters. Change them only in named development experiments.

### 5.1 Candidate event

At the end of stock session t:

1. Breakout level = maximum high over sessions t−20 through t−1.
2. Relative volume = volume at t divided by mean volume over t−20 through t−1.
3. Candidate exists when close at t is strictly above the breakout level and relative volume is at least 1.5.
4. All required features and data-quality checks must be available at t.

Exclude the current session from both reference windows. Use completed bars only. Invalid denominators make a candidate ineligible rather than producing infinite values.

Every eligible stock/date pair is a distinct event with a stable event ID. Consecutive breakout days are allowed in the event research dataset. Portfolio rules separately prevent overlapping positions in the same stock. Report event dependence and avoid treating repeated signals as independent observations.

### 5.2 Entry, exit, costs, and label

- Signal becomes observable after close at t.
- Hypothetical entry: open at t+1.
- Hypothetical exit: close at t+10, where t+1 is holding session one.
- No stop-loss, take-profit, or early exit in the initial experiment.
- Base research costs: 5 basis points of adverse slippage and 2 basis points of proportional fees per side. These are scenario assumptions, not estimates of a particular broker or venue.
- Entry effective price = adjusted open × (1 + slippage).
- Exit effective price = adjusted close × (1 − slippage).
- Net event return = [exit effective price × (1 − fee)] / [entry effective price × (1 + fee)] − 1.
- Classification label = 1 if net event return is strictly positive; otherwise 0.

Store continuous net return alongside the binary label. Positive-outcome probability alone does not determine expected return because gain/loss sizes differ; report both prediction and realized economic outcomes.

Events without a complete valid horizon retain an unresolved status and do not enter supervised metrics. Their count and cause remain visible. Do not silently discard data-loss cases to improve results.

## 6. Feature specification

Compute a compact initial set using only data through the signal close. Avoid raw ticker identity and future-dependent transformations.

| Group | Initial candidates |
|---|---|
| Momentum | 5-, 20-, and 60-session returns |
| Trend | Close / SMA20 − 1; close / SMA50 − 1; ten-session change in SMA20 |
| Breakout | Close / prior 20-session high − 1; prior range width normalized by prior close |
| Volume | Relative volume; current five-session mean / prior 20-session mean volume |
| Volatility | 20-session return standard deviation; ATR14 / close |
| Candle structure | Open / previous close − 1; (close − low) / (high − low) |
| Market context | Benchmark 20-session return; benchmark 20-session volatility; stock minus benchmark 20-session return |

This gives 17 initial features. Record exact formulas, rolling minimum observations, ATR smoothing convention, and zero-range handling in a feature dictionary. All benchmark features use matching completed sessions.

Fit imputation, scaling, clipping, or feature selection only on each training partition. Logistic regression uses a fitted scaling pipeline; tree preprocessing remains separately reproducible. Do not standardize the full dataset before splitting.

Exploratory analysis includes distributions, missingness, correlations, label prevalence, event clustering, and feature relationships in development data only. Keep feature families small enough to explain individually.

## 7. Models and experimental controls

### 7.1 Comparators

1. Training-prevalence constant probability for predictive metrics.
2. Every eligible breakout, subject to portfolio capacity.
3. Simple ranking by relative volume, with deterministic tie-breaking.
4. Regularized logistic regression.
5. XGBoost classifier with a small, prespecified search budget.

Both learned models use identical feature availability, labels, and outer evaluation dates. Candidate hyperparameter budgets: at most six logistic settings and twelve tree settings; record all attempted experiments, including failed ones. Do not introduce extra model families based on final-test results.

### 7.2 Selection and probability use

- Rank daily candidates using the selected model's positive-outcome probability.
- Choose one filtering threshold from a short prespecified grid using development out-of-sample results. Record its objective, minimum trade requirement, and tie-breaking rule before final evaluation.
- Use precision–recall AUC relative to prevalence and probability calibration as primary prediction evidence; use costs, exposure, and returns to evaluate strategy usefulness.
- Assess calibration with reliability plots and Brier score. Any sigmoid calibration uses a distinct chronological training/calibration boundary or correctly nested temporal out-of-fold predictions.
- Calibrator fitting must never use the final test. Calibration on in-sample model predictions can bias probabilities. [scikit-learn calibration guide](https://scikit-learn.org/stable/modules/calibration.html)
- Display estimated probabilities, sample support, and calibration evidence; do not label them guaranteed confidence levels.

## 8. Temporal validation protocol

Freeze boundaries after the data audit and before evaluating strategy outcomes:

1. Reserve approximately the last two complete years as the final holdout; use earlier history for development.
2. Within development, use expanding training windows with subsequent annual validation blocks. Target at least three usable folds, depending on history and event support.
3. Split by market date across all stocks. Never randomly split event rows or place different stocks from the same date on opposite sides of a boundary.
4. Require every training event's label-end timestamp to precede the next validation block. Purge overlapping outcomes at each boundary, including calibration and final holdout boundaries.
5. Use only past data for training. A second future-training embargo is unnecessary under this strictly forward-only design; any added buffer is defined in exchange sessions, not event-row counts.
6. Choose features, hyperparameters, calibration, and the decision threshold using development folds only.
7. Fit the selected pipeline on eligible pre-holdout data, using a pre-holdout calibration segment if required. Freeze the model during the final holdout for version one.
8. Evaluate the final holdout once. Any redesign after inspecting it is explicitly exploratory and requires a new untouched period for a fresh confirmatory claim.

Implement an explicit event-time splitter. A generic row-based gap is insufficient for irregular, multi-stock event data. scikit-learn's TimeSeriesSplit documents ordered folds, row gaps, and spacing assumptions; it is a conceptual reference rather than a drop-in solution here. [TimeSeriesSplit documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)

Historical feature lookbacks may extend before validation starts: previously observable history is allowed. Future labels and fitted statistics from validation are not.

## 9. Backtest and accounting

Implement a small daily event-driven simulator so execution and accounting remain visible and testable.

### 9.1 Portfolio rules

- Start each comparison with 100,000 synthetic currency units, no leverage, and zero interest on cash.
- Maximum ten open positions; at most one position per stock.
- Target each new entry at 10% of pre-entry portfolio equity, capped by available cash including fees. Fractional synthetic units are allowed.
- At each open, mark existing positions to that open, freeze the sizing equity for the day's batch, and process new entries deterministically.
- Signals from the preceding session are ranked by the strategy's rule. Equal scores break by symbol; the all-breakout baseline uses symbol order and discloses this capacity rule.
- Skip a candidate if its stock is already held, no slot exists, or cash is unavailable. Store every skip reason.
- At close, mark positions, then execute scheduled exits and fees. Cash from that close cannot fund that morning's entries.
- No entry at the open on a day when the same symbol remains held until its scheduled close exit.
- Mark to market daily, including open positions; do not calculate the equity curve only from closed trades.
- Stop opening new positions when a complete holding horizon cannot fit before the experiment end. Apply this rule identically across strategies.

Use the same execution functions for event returns and isolated portfolio trades. A one-trade simulation must reconcile with its event label return before portfolio constraints.

### 9.2 Fair comparisons

Report the unfiltered strategy, volume-ranked strategy, and ML-filtered strategy under the same capital/cost/capacity rules. Add a volume-ranked comparison limited to the ML strategy's daily accepted count, then report residual exposure differences. Lower trade count or market exposure alone must not be described as model skill.

Show benchmark buy-and-hold as market context, clearly indicating its different exposure. Keep event-level ranking quality separate from portfolio-level results.

### 9.3 Outputs and robustness

Report equity curve, net total and annualized return, maximum drawdown, daily volatility, Sharpe ratio with stated zero risk-free assumption, exposure, turnover, trade count, hit rate, mean/median net trade return, and gain/loss distribution. Define turnover and drawdown conventions in the report; flag undefined ratios rather than inventing values.

Evaluate zero, base, double, and four-times base transaction costs. Include results by calendar year and a small prespecified market-context grouping. Perform feature-family ablations in development. Report all prespecified slices, including unfavorable ones.

Use calendar-block resampling, rather than independent event-row resampling, for exploratory uncertainty estimates of paired strategy differences. Record block size and sensitivity; acknowledge cross-stock dependence and limited sample size. No significance or profitability claim is required for completion.

## 10. Signature feature: explainable market replay

### 10.1 User interaction

1. Select a saved run and a final-holdout signal date.
2. See all eligible events for that date, their scores, ranks, eligibility, and portfolio acceptance/skip reasons.
3. Select a stock to view a candlestick chart, volume, breakout reference, and features through that session only.
4. Inspect the estimate of a positive ten-session net return and the main model contributions.
5. Select **Reveal next 10 sessions** to extend the chart and display hypothetical entry, exit, cost breakdown, and outcome.
6. Step to another date or reset the reveal. Browse failures as easily as successes.
7. Inspect baseline-versus-ML portfolio performance through the selected date, with unresolved trades still marked to market.

Before reveal, hide future candles, outcome fields, future-dependent sorting, full-period equity endpoints, and outcome-derived annotations. The replay is a historical explanation, not a live forecast interface.

### 10.2 Explanation rules

- Store the model ID, training cutoff, prediction timestamp, feature version, and calibrator version with every score.
- For logistic regression, show standardized feature contributions and coefficients with their scale explained.
- For XGBoost, use Tree SHAP and training-only reference data when a background is needed. SHAP's documentation specifies background-data and output-space behavior. [TreeExplainer documentation](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html)
- Label explanation units explicitly, such as raw model margin/log-odds. If probabilities are calibrated, do not imply that raw-model SHAP values sum to the calibrated probability.
- Show both the raw score explanation and final displayed probability where necessary.
- Explain that contributions describe this model and reference distribution, not causal effects or guaranteed outcomes. Correlated features can share attribution.
- The default demo uses the selected tree model, but the viewer can inspect logistic results; an explanation is not evidence that the tree model won.

### 10.3 Acceptance criteria

Changing the replay date cannot expose later chart data before reveal. Scores come from saved out-of-sample predictions, never an accidental full-history refit. Every displayed signal can be traced to its snapshot, config, and model. The dashboard includes the complete eligible test-event set and does not restrict browsing to selected winners.

## 11. Dashboard features

| View | Required contents |
|---|---|
| Overview | Research question, run provenance, data convention, headline comparison, limitations |
| Data quality | Coverage, universe, exclusions, missing data, event counts, split timelines |
| Research results | Baselines, fold results, PR curve, calibration, return distributions, costs, exposure, ablations |
| Market replay | Date/stock controls, ranked candidates, pre-reveal chart, explanations, outcome reveal |
| Trade explorer | Executed and skipped signals, filters, entry/exit details, CSV export |

Any sidebar experiment changes create a new exploratory run; they do not overwrite frozen results. Version one primarily loads precomputed runs rather than retraining from a UI control.

Empty dates, insufficient samples, unknown symbols, invalid configurations, missing artifacts, and failed providers need clear messages. Avoid expensive recomputation on every dashboard interaction. Initial target: common saved-artifact interactions within about two seconds on the documented development machine; measure before making a performance claim.

## 12. Technology stack

| Layer | Choice | Purpose |
|---|---|---|
| Language | Python 3.12 | Shared research, modeling, application code |
| Environment | uv + pyproject.toml + committed lockfile | Repeatable dependency setup |
| Tabular computing | pandas, NumPy | Time series, features, event tables |
| Data access | yfinance adapter; CSV/Parquet import | Initial research ingestion and provider replacement |
| Storage | PyArrow/Parquet; standard-library SQLite | Datasets/artifacts; run registry |
| Calendar | exchange-calendars | Trading-session boundaries and horizons |
| Modeling | scikit-learn, XGBoost | Baselines, pipelines, metrics, boosted trees |
| Explanation | SHAP | Tree-model local/global explanations |
| Configuration | Pydantic + YAML | Validated experiment settings |
| CLI | Typer | Repeatable pipeline commands |
| Visualization | Plotly, Streamlit | Interactive charts and replay |
| Research | Jupyter | Exploratory analysis and narrative notebooks |
| Verification | pytest, Ruff, GitHub Actions | Behavioral checks, linting, continuous integration |
| Reporting | Markdown, static figures, CSV/JSON | Portable research evidence |

Resolve compatible library versions during setup and lock them together. Use a CPU-only local workflow. No GPU, paid infrastructure, orchestration cluster, separate REST API, or MLflow server is required. Local manifests and SQLite provide enough experiment tracking for version one.

## 13. Architecture and artifacts

Pipeline:

```text
Provider/import → immutable snapshot → validated canonical bars
                                         ↓
                                  breakout events
                                         ↓
                             features + future labels
                                         ↓
                    date splits + purging + training pipelines
                                         ↓
               saved out-of-sample scores + explanations
                                         ↓
                      portfolio simulation + evaluation
                                         ↓
                         report + interactive replay
```

The feature path cannot depend on labels. Notebooks call reusable package functions; they are not required to run in an undocumented order. The dashboard reads versioned artifacts and does not own research logic.

Suggested repository:

```text
configs/                 universe, base assumptions, experiment settings
src/momentum_breakout/
  data/                  adapters, calendar, validation, snapshots
  signals/               candidate generation
  features/              formulas and training transformations
  labels/                horizon and outcome construction
  validation/            event-time splits and purging
  models/                fitting, scoring, calibration, explanations
  backtest/              orders, portfolio ledger, costs
  evaluation/            metrics, comparisons, robustness
  artifacts/             manifests and run registry
  cli.py
app/                     Streamlit views
notebooks/               numbered exploratory notebooks
tests/                   synthetic fixtures and behavioral tests
docs/                    methodology, feature dictionary, findings
data/                    ignored downloaded/canonical datasets
artifacts/               ignored local runs; publishable examples separately
reports/                 curated figures and final report
README.md
PROJECT_SPECIFICATION.md
pyproject.toml
```

Core artifact schemas:

| Artifact | Essential fields |
|---|---|
| Bars | symbol, session, OHLC, volume, convention, source/snapshot ID |
| Events | event ID, symbol, signal date, reference level, relative volume, eligibility |
| Features | event ID, as-of timestamp, feature version, feature columns |
| Labels | event ID, entry/exit sessions, gross/net return, label, completion status |
| Predictions | event ID, split/fold, training cutoff, model/calibrator IDs, raw score, probability |
| Trades | strategy/run, event ID, fill prices, units, fees, exit, P&L |
| Decisions | event ID, selected/skipped status and reason, rank, threshold |
| Equity | run/strategy, session, cash, positions value, equity, exposure |
| Manifest | config/data/code/dependency hashes, dates, seeds, attempts, artifact paths |

Planned CLI operations: fetch, validate-data, build-events, build-features, build-labels, audit-splits, train, evaluate, backtest, report. A documented orchestration command runs the full pipeline from a configuration. Network access is optional after a valid local snapshot exists.

## 14. Step-by-step milestones

The estimates are planning ranges for focused implementation and study, not deadlines. Allow roughly 60–95 hours plus provider/setup delays; approximately 8–12 part-time weeks at 6–10 hours per week. Keep a working deliverable after each stage.

### M0 — Foundations and frozen research contract · 4–6 hours

Tasks: set up the package/environment; choose the initial universe and dates; write feature/target definitions; define data conventions, development/holdout boundaries, metrics, and experiment budget.

Learn: bars versus returns, decision timestamps, supervised event labels, research versus execution assumptions.

Done when: a fresh environment imports the package, config validation works, the research contract is saved, and a hand-worked example shows the exact signal/entry/exit sequence.

### M1 — Data ingestion and audit · 6–10 hours

Tasks: implement provider/import adapters, snapshot caching, exchange sessions, adjustment checks, canonical schema, and coverage report. Pilot a few symbols before the full universe.

Learn: corporate actions, missing data, universe bias, reproducibility.

Done when: the same snapshot rebuilds identical canonical data, anomalies are visible, split treatment has been checked on an example, and the dataset is usable without repeated downloads.

### M2 — Breakout events and baseline simulator · 10–14 hours

Tasks: generate candidates, build ten-session labels, implement the cash/position ledger, costs, ranking, constraints, and baseline results.

Learn: look-ahead bias, execution timing, event returns versus portfolio returns, mark-to-market accounting.

Done when: synthetic cases reconcile by hand, no trade enters on its signal close, overlapping same-stock positions are prevented, and a baseline report runs end to end. Audit event counts and split support before adding ML. If sparse, expand to 100 stocks or extend history and freeze a revised contract before inspecting model results.

### M3 — Features and chronological evaluation · 8–12 hours

Tasks: implement the feature dictionary, development-only EDA, date-based folds, label-interval purging, and fitted preprocessing.

Learn: feature leakage, cross-stock temporal dependence, why random splitting is inappropriate here.

Done when: future-bar mutation leaves earlier features unchanged, all symbols share split boundaries, label overlap checks pass, and the final holdout remains unused.

### M4 — Models and controlled experiments · 10–16 hours

Tasks: train constant/logistic/tree models; run the fixed search budget; produce development predictions; evaluate calibration; select the threshold and final pipeline; log feature-family ablations.

Learn: regularization, boosting, class prevalence, PR metrics, probability calibration, selection bias.

Done when: both learned models have comparable out-of-sample development results, every attempted configuration is logged, and model/threshold choices are frozen before final evaluation.

### M5 — Final evaluation and research findings · 8–12 hours

Tasks: score the final holdout, compare all strategies, analyze costs/exposure/failures, compute uncertainty summaries, and write findings with limitations.

Learn: prediction versus economic usefulness, robustness, dependent samples, honest negative results.

Done when: a report answers the research question, documents uncertainty, includes unfavorable findings, and reproduces from saved artifacts. Positive performance is not required.

### M6 — Explainable market replay · 10–16 hours

Tasks: save explanations; build dashboard views; implement before/after reveal, ranked candidates, trade inspection, and provenance. Show logistic contributions and tree SHAP with explicit units.

Learn: local explanations, calibration versus raw score, effective communication of model uncertainty.

Done when: a visitor can inspect an unseen-period decision and reveal its outcome; automated checks verify that pre-reveal chart payloads exclude future bars; the entire eligible test set is browsable.

### M7 — Portfolio packaging and reproducibility · 4–8 hours

Tasks: finish README and report, create architecture figure and screenshots, add a short demo, verify a clean installation, and run CI. Use synthetic or appropriately licensed data for published fixtures.

Learn: reproducible research delivery and concise technical storytelling.

Done when: a reviewer can understand the hypothesis quickly, reproduce a small offline example, inspect tests, and follow the full-data workflow with their own permitted data access.

## 15. Required verification

Use small synthetic series with known outcomes for financial logic. Model success is not a test assertion.

- Current-session high/volume are excluded from reference windows.
- Future-bar changes do not alter earlier events or features.
- Label horizons count exchange sessions and handle incomplete outcomes.
- Training labels end before evaluation begins across every symbol.
- Preprocessors/calibrators never fit final-test data.
- Single-trade returns match event-label calculations, including fees.
- Cash, units, valuation, exits, capacity, and tie-breaking reconcile by hand.
- Adjustment conventions do not double-count dividends or splits.
- Missing executable data is surfaced and cannot silently erase a loss.
- Replay payloads mask future observations and outcomes before reveal.
- Fixed inputs/seeds reproduce splits, predictions, trades, and metrics within documented numerical tolerances.
- An offline integration fixture runs from canonical bars to saved report artifacts.

CI runs the offline fixture, logic tests, and linting without live market downloads or secrets. Dashboard appearance is reviewed manually; critical replay masking and artifact selection are covered by behavioral tests.

## 16. Completion checklist and portfolio presentation

The project is complete when it contains:

1. A frozen, explicit hypothesis and a data-quality report.
2. A reproducible baseline and two learned-model experiments.
3. Leakage checks, chronological validation, and a genuinely held-out result.
4. Costs, exposure, capacity, and data limitations in the comparison.
5. An explainable replay with visible provenance and failure examples.
6. A clean repository, offline fixture, useful tests, and setup commands.
7. A concise research report answering: what was tested, what happened, what remains uncertain, and what would be tested next.

Suggested interview demonstration: explain the hypothesis → inspect one replay signal → reveal a failure as well as a success → compare final-test results → explain one design tradeoff and one limitation.

Do not claim a deployable trading edge, historical investability, or calibrated certainty beyond what the actual data and experiment support.

## 17. Future extensions, in priority order

1. Point-in-time constituents, delisted stocks, and licensed historical data.
2. Verified raw-price corporate-action accounting and more detailed execution scenarios.
3. A locked rolling-retraining protocol evaluated on a fresh holdout.
4. Alternative labels or expected-return regression, compared without repeatedly reusing the final test.
5. A secondary holding horizon and explicit regime-generalization experiments.
6. Similar historical-event retrieval using only records observable at prediction time.
7. Scheduled research scans and paper-trading integration.

These are separate research questions or infrastructure upgrades, not prerequisites for finishing version one.
