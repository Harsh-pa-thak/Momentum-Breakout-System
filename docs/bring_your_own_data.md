# Upload and score your own CSVs

Open the local dashboard and choose **Upload CSVs** in the sidebar.

1. Select an existing saved logistic model.
2. Upload one or more stock CSV files and a separate SPY benchmark CSV. A stock
   filename supplies the default symbol; edit it if necessary. Symbols must be
   unique. SPY is context, not a candidate stock.
3. Map the required fields to CSV columns. All selected files must use consistent
   column names; mappings support different names from the defaults.
4. Choose the common data window, preview the rows, identify the data source, and
   confirm the price/action convention.
5. Select **Validate dataset**. Every symbol must pass before scoring is enabled.
6. Choose a scoring date range and select **Score validated data**. This computes
   past-only features and uses the saved scaler and coefficients without fitting.
7. Select **Open scored experiment**. The saved run is available in the experiment
   selector, with data exploration, detection tables, probabilities, downloads,
   independent verification, and historical replay.

Required fields:

```csv
Date,Open,High,Low,Close,Adj Close,Volume,Dividends,Stock Splits
```

Use daily US regular-session bars, preferably dates in YYYY-MM-DD form. The
adapter applies Adj Close / Close once to OHLC. Supply genuine action information;
zero means no action, not unknown. Volume basis remains marked unverified, with
split-affected volume windows excluded. Missing expected sessions are reported,
not filled. Input CSV bytes and their hashes are retained locally.

At least 252 earlier stock sessions are required for model eligibility. Raw rule
hits with insufficient feature history remain visible but are not scored. A valid
dataset with no eligible hits produces an empty saved prediction table and an
explanation. Future bars are unnecessary for a probability; a ten-session outcome
stays unresolved until its complete permitted horizon is present.

Scoring must occur strictly after the chosen model's training label cutoff.
2024–2025 remain reserved for this project's existing final holdout. This version
accepts scoring windows in 2023 or 2026 onward, when sufficient history is present.
Warm-up history may precede those windows. The original research model-training
prototype still uses its declared 2016–2022 / 2023 protocol; this feature adds
arbitrary-date frozen-model scoring rather than arbitrary-date retraining.

Files and validated datasets are isolated under data/own_data. Scored runs live
under artifacts/own_data. The original research latest pointer and source model
files are not replaced. Changing files, mappings, data dates, source description,
or model invalidates the wizard's validation selection. Changing scoring dates
requires scoring again; each score operation saves a separate run.

New-data scores are uncalibrated experimental estimates. Source-model development
metrics are kept separately in provenance and are not presented as performance
on the uploaded data. Scoring produces no brokerage actions. After saving a run,
open **Portfolios** and click **Run baseline simulation** to inspect cash, positions,
fees, trades, skips and equity curves for its scoring window. These are historical
simulations; predictions do not select the baseline trades. See
[the simulator guide](portfolio_simulator.md). Other exchanges, intraday bars, and alternative benchmarks require an
explicit modeling/calendar extension.

See [the project status](project_status.md) for outstanding specification work.
