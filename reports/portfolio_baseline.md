# Baseline portfolio verification and development result

Source: saved experiment `20261226T073351-3dc1226d`, original 50-stock convenience
universe and SPY benchmark. Data is the retained Yahoo/yfinance canonical dataset,
not simulated prices. The run uses only the 2023 development window; 2024–2025
outcomes remain reserved. The hand-checkable test cases use synthetic prices.

Canonical dataset SHA-256:
`d804bc40afb5a0e1c32753c8aee910d63564f68738c3ee13b7706e6ed2d5270a`.

200 feature-eligible signals, 250 exchange sessions. Initial cash 100,000;
maximum ten stocks; 10% morning-equity target per entry, capped by cash; entry
next open and exit at holding-session ten close. Per-side slippage is 5 bps and
the proportional fee is 2 bps.

| Strategy | Trades | Final equity | Net return | Maximum drawdown | Mean closing exposure | Fees |
|---|---:|---:|---:|---:|---:|---:|
| All breakouts, alphabetical capacity order | 127 | 101,314.84 | 1.31% | −13.34% | 45.71% | 507.19 |
| Relative volume, descending | 128 | 100,403.71 | 0.40% | −13.34% | 46.06% | 505.20 |
| SPY buy-and-hold, market context | 1 | 125,363.32 | 25.36% | −9.97% | 99.60% | 45.07 |

The alphabetical strategy skips 42 signals for an existing position, 23 for full
capacity and eight for an incomplete year-end horizon. The volume strategy skips
41 for an existing position, 23 for capacity and the same eight year-end signals.
Each strategy's accepted trades plus recorded skips equals all 200 candidates.

Closing exposure is measured after exits. For example, the benchmark has no
position after its final closing sale, hence 99.60% mean closing exposure rather
than exactly 100%. Its longer holding period and different capital exposure make
it market context, not a matched test of selection skill.

Both strategies reconcile cash flows, fees/slippage, position inventory, daily
valuation, capacity, daily returns/drawdowns, individual event returns and final
equity versus realized P&L. The saved uploaded SBUX/SPY experiment also runs end
to end: seven eligible signals produce four trades and final equity 100,200.49
under either baseline. Its recorded scoring window starts 2022-12-30, so its
benchmark window differs from the original 2023 experiment.

Validation includes an independently calculated isolated trade, intrahorizon
valuation, frozen morning sizing, cash caps including fees, overlap/exit-day
rules, deterministic ranking/ties, missing executable data failures, incomplete
horizons, future-price isolation, zero-trade metrics, benchmark costs, saved-file
tamper detection, CLI generation and dashboard rendering for original and
uploaded data. Full metric definitions and reproduction commands are in
[the simulator guide](../docs/portfolio_simulator.md).

These are exploratory results for one development year. ML-filtered selection,
exposure-matched comparisons and the specification's robustness studies are
still pending. No profitability or model-skill conclusion is claimed.
