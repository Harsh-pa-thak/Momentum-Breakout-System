# Progress against PROJECT_SPECIFICATION.md

The complete version-one specification is **not finished**. The application is a
working research prototype with a local own-data import and frozen-model scoring
workflow. A working dashboard does not complete the research experiment.

| Milestone | Status | Implemented evidence | Work still required |
|---|---|---|---|
| M0 Foundations and contract | Implemented | Python package, locked environment, documented universe/features, worked example, frozen version 1.0.0 model-search/calibration/threshold/robustness contract and offline structural validation | Consume the contract in subsequent M4/M5 runners; structural validation is not sample-support evidence |
| M1 Data ingestion and audit | Partial | yfinance, CSV/Parquet adapter, combined CSV upload, immutable snapshots, canonical validation, corporate-action/coverage reports, full development split/class-support audit | Broader provider edge cases, SQLite run index |
| M2 Events and baseline simulator | Implemented | Price/volume detector, exchange-session labels, shared fills, daily cash/positions, fees, capacity/sizing, recorded skips, deterministic baselines, equity curves, hand reconciliation, end-to-end report and support audit | Extend existing engine to the later ML comparison under M4/M5 |
| M3 Features and chronological evaluation | Core implemented | All 17 features, development EDA, coverage/class-support tables, four purged expanding annual folds, training-only preprocessing, future-data tests and saved OOS results | Reuse the boundaries for later tree/calibration experiments |
| M4 Models and controlled experiments | Partial | Constant/fixed logistic evaluation plus six-setting logistic and twelve-setting CPU XGBoost search, separate purged calibration years, 72 verified base fits and 72 calibrators, model/calibrator selection, trial logs and dashboard inspection (#7, #8 and calibration portion of #9) | Threshold selection (#9) and feature-family ablations (#10) remain deferred |
| M5 Final evaluation | Not started | Final-period outcomes remain excluded from modeling | Freeze final pipeline, evaluate untouched holdout once, costs/exposure comparisons, resampling, failure analysis and final report |
| M6 Explainable replay | Partial | Streamlit charts, data/detection/prediction views, Research Results, logistic contributions, reveal masking/reset, own-data runs, portfolio ledger/trades/skips explorer | Final-holdout replay, XGBoost SHAP, integrate portfolio performance as of breakout replay date |
| M7 Packaging and reproducibility | Partial | README, research review, lockfile, CI, offline ingestion/scoring/portfolio/evaluation fixtures, install/build checks, dashboard checks | Final report, final clean-install/demo package and short demonstration |

## What the own-data feature adds

The Upload CSVs page accepts stock files and the SPY benchmark together. It maps
columns, previews data, validates a selected common date window, scores eligible
breakouts with a saved scaler/model, saves a separate run, and verifies that run
before display. Scoring does not fit or tune a model. The original research data
and models are retained.

This version supports daily US regular-session CSVs with compatible OHLC/adjusted
close and explicit action fields. Uploaded scoring dates follow the saved model's
training label cutoff; the existing 2024–2025 research holdout remains reserved.
Recent outcomes may remain unresolved. Uploaded runs do not inherit a claim that
the source model's development metrics apply to their dataset.

## Next research milestone

The daily baseline simulator is implemented and hand-reconciled; see
[the guide](portfolio_simulator.md) and [development result](../reports/portfolio_baseline.md).
The [support audit and expanding evaluation](expanding_evaluation.md) now cover
four development years; see [the saved result](../reports/expanding_evaluation.md).
The [frozen contract](research_contract.md) now records the bounded
logistic/XGBoost search, chronological calibration, threshold selection,
robustness and final evaluation gate. `validate-protocol` checks it without
accessing market data. The original fixed-C runners retain their recorded plan;
the [bounded-search/calibration runner](bounded_model_search.md) now implements
the model-selection portion on the same purged folds. CPU XGBoost 3.1.3 is locked,
and the [two-family development result](../reports/bounded_model_search.md)
records 72 base fits and 72 calibrators. This addresses #7/#8 and the calibration
portion of #9; #9 remains incomplete. Threshold selection stops at the
requested portfolio-comparison boundary:
its frozen objective requires ML and matched-volume portfolios. Later implement the
prespecified ML portfolio threshold rule, matched-volume comparator and robustness
checks before a final evaluation.
Prediction metrics alone do not answer the portfolio research question.
