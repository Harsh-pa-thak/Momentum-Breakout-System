# Foundation research contract

Status: **draft**, implementing the starting assumptions in
[PROJECT_SPECIFICATION.md](../PROJECT_SPECIFICATION.md). This is a reproducible
research project, not an execution platform or a claim of a trading edge.

## Rules represented in configuration

| Setting | Starting assumption |
|---|---|
| Calendar | XNYS exchange sessions |
| Benchmark | SPY, excluded from stock candidates |
| Prices | Consistently dividend-and-split-adjusted synthetic research units |
| Volume | Normalize to a consistent split basis or exclude affected feature windows |
| Warm-up | At least 252 earlier sessions |
| Breakout reference | Maximum high over the previous 20 sessions, excluding today |
| Relative-volume reference | Mean volume over the same previous 20 sessions |
| Candidate | Close strictly above reference high and relative volume at least 1.5 |
| Signal availability | After the completed signal-session close |
| Entry | Following exchange session's open |
| Exit | Tenth holding session's close; entry session counts as one |
| Slippage | 5 basis points per side, adverse |
| Fee | 2 basis points per side, proportional |
| Positive label | Net event return strictly greater than zero |
| Initial portfolio cash | 100,000 synthetic currency units |
| Position capacity | Ten, with at most one per stock |
| Target entry size | 10% of pre-entry equity, capped by cash including fees |

Do not add dividends or split adjustments again to the adjusted ledger. These
prices are proxies rather than historical executable dollar quotes. The
[baseline simulator](portfolio_simulator.md) implements these portfolio settings.

The simulator and event labels share the same per-side execution arithmetic.
Isolated portfolio trades reconcile with `calculate_trade_return`. The reference
example remains independent of the provider and canonical-data pipeline.

## Decisions still open

- The initial 50-stock universe was documented before the first download or
  strategy-outcome inspection. See [the selection record](universe_selection.md).
  The sample does not represent historical constituents or include delisted stocks.
- Propose approximately ten complete calendar years plus warm-up history.
  Audit coverage, event counts, and class support, then freeze exact study and
  holdout dates before modeling. Reserve approximately the last two complete
  years for the untouched final holdout.
- Define the exact feature dictionary, temporal folds, threshold-selection
  objective/grid/minimum-trade rule, calibration boundaries, and prespecified
  experiment configurations before their respective experiments.

The first exploratory prototype implements [17 exact feature formulas](feature_dictionary.md),
one regularized logistic setting, training-only scaling, and a purged 2016–2022 /
2023 development split. It excludes 2024–2025 entirely from labeling and modeling.
The later [expanding evaluation](expanding_evaluation.md) adds a recorded support
audit and four annual 2020–2023 validation blocks with training expanding from
2016. It retains the fixed C=1 setting and exposes all fold/trial results. This
does not complete final model selection, calibration, threshold selection, ML
portfolio comparisons, or final holdout. Attempts are retained locally.

The local dashboard now exposes this saved development run, including a masked
historical replay and methodology view. It gates display on an independent
formula/artifact audit; this is an internal consistency check, not confirmation
of the research hypothesis. See [the literature review](research_review.md) for
the distinction between momentum evidence and this project's exact assumptions.

Changing YAML `status` to `frozen` requires a nonempty, unique universe, selection
documentation, and ordered study/holdout dates. That structural check is only one
part of freezing a research contract. It cannot replace the audit or review of
the remaining experimental decisions above.

The specification already fixes the research question, primary prediction
evidence (precision–recall AUC relative to prevalence and calibration), baseline
comparisons, and search budgets (at most six logistic and twelve tree settings).
Do not change those after examining final-holdout outcomes. Named development
experiments must record changes to the starting numerical assumptions.
