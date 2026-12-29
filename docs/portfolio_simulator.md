# Baseline portfolio simulator

The **Portfolios** dashboard page simulates the selected saved experiment. Click
**Run baseline simulation**, or run:

```sh
uv run momentum-breakout backtest --run artifacts/prototypes/<run-id>
```

Without `--run`, the CLI selects the latest saved experiment, including uploaded
CSV experiments. Original prototypes use their recorded development year;
uploaded runs use their saved scoring dates. The 2024–2025 research holdout remains
reserved. Simulations save a new directory under the experiment's
`portfolios/<id>/`; they do not refit a model or overwrite predictions.

## Candidate and execution rules

Both breakout baselines receive feature-eligible detected events in the recorded
scoring window. Neither probabilities nor outcomes select trades. The
all-breakout baseline processes simultaneous signals alphabetically; the volume
baseline sorts descending by relative volume, breaking ties alphabetically.
Capacity can therefore produce different accepted trades.

Each portfolio starts with 100,000 synthetic currency units, earns zero interest,
allows fractional units, holds at most ten stocks and never borrows. One stock
can have only one position. Prices are dividend-and-split-adjusted research
units; the simulator adds no separate dividend cash or split adjustment.

For a signal at session `t` close, entry is `t+1` open and exit is `t+10` close.
The entry session counts as holding day one. Exchange sessions determine these
dates, including holidays. Signals before the window start are excluded. A signal
whose entire holding horizon cannot fit by the final session is recorded as
`incomplete_horizon`, even if prices outside the window exist.

At each open:

1. Mark existing holdings to that session's open. Freeze equity for the day's
   complete entry batch: `E_open = cash + sum(units × open)`.
2. Process signals in the strategy's fixed order. Skip held stocks, full position
   capacity or unavailable cash, recording a reason for each candidate.
3. Each new order targets `0.10 × E_open`, capped by remaining cash **including
   its entry fee**. Later orders retain the same equity target; it does not shrink
   with earlier orders' cash usage.

With slippage `s = 0.0005` and fee `f = 0.0002` per side:

```text
entry effective price = entry open × (1+s)
entry outlay per unit = entry effective price × (1+f)
budget = min(0.10 × frozen morning equity, available cash)
units = budget / entry outlay per unit

exit effective price = exit close × (1-s)
exit proceeds = units × exit effective price × (1-f)
net trade return = exit proceeds / entry outlay − 1
```

At close, value every live position, then execute scheduled exits and deduct exit
fees. Closing proceeds cannot fund that morning's entries. A stock held until
today's close cannot also enter at today's open. Missing or invalid executable
bars abort the run; the engine does not drop the trade or forward-fill prices.

Slippage already changes the fill price. Its reported cost is a diagnostic and
is never deducted a second time. Unexited positions are marked at the reference
close, without deducting hypothetical future exit fees.

## A hand-checkable trade

With 100,000 cash, one order targets 10,000. An entry open of 100 gives:

```text
entry effective price = 100 × 1.0005 = 100.05
outlay per unit = 100.05 × 1.0002 = 100.07001
units = 10,000 / 100.07001
cash after entry = 90,000
```

If that first session closes at 105, equity is already
`90,000 + units × 105`, despite no completed trade. If holding session ten closes
at 110, exit proceeds are `units × 110 × 0.9995 × 0.9998`, and final equity is
`90,000 + exit proceeds`. The unit return exactly reconciles with the existing
event-label return function. Tests also check multiple orders, cash exhaustion,
priority ties, overlaps and close-versus-open timing.

## Ledgers and metrics

Each strategy saves CSV and Parquet tables for daily balances, closing position
snapshots, cash transactions, completed trades and every eligible signal's
execution/skip decision. A JSON manifest binds them to the data, feature,
configuration and source-experiment hashes, with code/dependency hashes and all
performance metrics. The dashboard verifies these files before displaying them.

An independent accounting pass rebuilds cash and inventory from transactions,
checks fill fees and slippage, reconciles daily equity and drawdown, checks
capacity and same-stock overlaps, reconciles each event return and verifies final
equity against total realized P&L. Empty portfolios remain cash-only and produce
zero return. Undefined ratios are `null`, with an explicit list in the metrics.

Conventions:

- Closing equity = cash + closing position value, after scheduled exits.
- Daily return = today's closing equity / prior closing equity − 1; the first
  session uses initial cash as its denominator, including first-session costs.
- Drawdown = closing equity / highest prior-or-current closing equity − 1. The
  peak starts at initial cash. Maximum drawdown is the most negative value.
- Annual return = `(final equity / initial cash)^(252 / session count) − 1`.
- Annual volatility = sample standard deviation of daily returns × `sqrt(252)`.
- Sharpe = mean daily return × `252` / annual volatility, with zero risk-free
  return. Zero or unavailable volatility produces an undefined Sharpe.
- Exposure = closing position value / closing equity, after exits. Mean exposure
  averages all sessions; it does not measure intraday exposure on exit days.
- Two-sided turnover = total effective entry-plus-exit notional / mean closing
  equity. Annualized turnover multiplies this by `252 / session count`.
- Hit rate counts strictly positive net trade returns. Mean/median returns,
  winning/losing means and 5/25/50/75/95 percentiles describe completed trades.

The benchmark buys with all starting cash at the first session's open and sells
at the last session's close with the same per-side costs. It has different
exposure and holding duration, so it is displayed as market context.

## Limits and remaining research

The [saved 2023 development result](../reports/portfolio_baseline.md) demonstrates
the engine on the existing dataset. It does not establish an investment edge.
The convenience universe, adjusted retrospective prices and one development
year constrain interpretation. No ML selection threshold has been chosen.
ML-filtered and exposure-matched portfolios, zero/double/four-times cost
sensitivities, yearly/context slices, block resampling and final-holdout
evaluation remain separate research tasks.
