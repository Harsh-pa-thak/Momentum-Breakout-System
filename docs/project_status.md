# Progress against PROJECT_SPECIFICATION.md

The complete version-one specification is **not finished**. The application is a
working research prototype with a local own-data import and frozen-model scoring
workflow. A working dashboard does not complete the research experiment.

| Milestone | Status | Implemented evidence | Work still required |
|---|---|---|---|
| M0 Foundations and contract | Partial | Python package, locked environment, validated settings, documented 50-stock universe, feature dictionary, worked example | Freeze complete experiment/split/threshold contract after the support audit |
| M1 Data ingestion and audit | Partial | yfinance, CSV/Parquet adapter, combined CSV upload, immutable snapshots, canonical validation, corporate-action and coverage reports | Full split/class-support report, broader provider edge cases, SQLite run index |
| M2 Events and baseline simulator | Partial | Price/volume detector, exchange-session labels, shared cost arithmetic, unresolved outcomes | Daily cash/position ledger, capacity and sizing, skips, deterministic portfolio baselines, equity curves |
| M3 Features and chronological evaluation | Partial | All 17 features, future-data checks, training-only scaling, one purged development split | Expanding annual folds, development EDA and full support audit |
| M4 Models and controlled experiments | Partial | Constant probability comparator, one regularized logistic setting, saved OOS development scores, attempts, calibration diagnostic | XGBoost, bounded searches, calibration fitting if selected, threshold selection, feature-family ablations |
| M5 Final evaluation | Not started | Final-period outcomes remain excluded from modeling | Freeze final pipeline, evaluate untouched holdout once, costs/exposure comparisons, resampling, failure analysis and final report |
| M6 Explainable replay | Partial | Streamlit charts, data/detection/prediction views, logistic contributions, reveal masking and reset, own-data saved runs | Final-holdout replay, XGBoost SHAP, executed/skipped trade explorer, portfolio performance as of replay date |
| M7 Packaging and reproducibility | Partial | README, research review, lockfile, CI, offline tests, install/build checks, manually checked dashboard | Final report, complete offline baseline/portfolio fixture, final clean-install/demo package and short demonstration |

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

Implement and hand-reconcile the daily baseline portfolio simulator before
adding more model families. It must account for cash, fees, position sizing,
capacity, same-stock overlap, scheduled exits, missing executable data, and daily
mark-to-market valuation. Prediction metrics alone do not answer the portfolio
research question.
