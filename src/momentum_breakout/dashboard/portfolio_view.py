"""Saved portfolio curves, balances, executions, and skipped-event explanations."""

import pandas as pd
import plotly.express as px
import streamlit as st

from momentum_breakout.dashboard.artifacts import SavedRun
from momentum_breakout.portfolio.artifacts import (
    available_portfolios,
    build_baselines,
    load_portfolio,
    portfolio_window,
)

NAMES = {
    "all_breakouts": "All breakouts · alphabetical",
    "relative_volume": "Relative volume · highest first",
    "benchmark_buy_hold": "Benchmark buy-and-hold · market context",
}


def _download(frame, filename):
    st.download_button(
        "Download CSV",
        frame.to_csv(index=False).encode(),
        file_name=filename,
        mime="text/csv",
        key=f"portfolio-{filename}",
    )


def render_portfolio(run: SavedRun):
    st.title("Baseline portfolios")
    start, end = portfolio_window(run)
    st.caption(
        f"{start.date()} to {end.date()} · adjusted synthetic currency units · "
        "historical development simulation"
    )
    settings = run.config.portfolio
    execution = run.config.execution
    st.write(
        f"Start with {settings.initial_cash:,.0f}; "
        f"hold at most {settings.maximum_positions} stocks. "
        f"Each new order targets {settings.target_entry_equity_fraction:.0%} of that morning’s "
        f"equity, capped by cash including fees. Buy at the next session’s open and exit at the "
        f"close of holding session {execution.holding_sessions}. "
        f"Slippage: {execution.slippage_bps_per_side:g} bps per side; "
        f"fee: {execution.fee_bps_per_side:g} bps per side."
    )
    if st.button("Run baseline simulation", key="build-portfolios"):
        try:
            with st.spinner("Verifying the source experiment and reconciling baseline ledgers…"):
                path, _ = build_baselines(run)
            st.session_state["portfolio-run"] = path
            st.success("Saved both baselines and the benchmark; accounting checks passed.")
        except (ValueError, OSError, KeyError) as error:
            st.error(f"Cannot build portfolios: {error}")
    paths = available_portfolios(run)
    if not paths:
        st.info("Run the simulation to save equity curves, daily balances, trades and skips.")
        return
    if st.session_state.get("portfolio-run") not in paths:
        st.session_state["portfolio-run"] = paths[0]
    path = st.selectbox(
        "Saved portfolio run", paths, format_func=lambda item: item.name, key="portfolio-run"
    )
    try:
        report, results = load_portfolio(run, path)
    except (ValueError, OSError, KeyError) as error:
        st.error(f"Portfolio verification failed: {error}")
        return
    st.caption(
        f"Verified cash flows, holdings, costs and returns · {report['eligible_events']} eligible "
        f"signals from {report['raw_detections']} raw detections. Both baselines use the same "
        "eligible signals and capital rules. Predictions do not control these portfolios."
    )
    comparison = pd.DataFrame(
        [
            {
                "Strategy": NAMES[name],
                **{k: value for k, value in metrics.items() if not isinstance(value, (dict, list))},
            }
            for name, metrics in report["metrics"].items()
        ]
    )
    displayed = comparison[
        [
            "Strategy",
            "final_equity",
            "net_total_return",
            "annualized_return",
            "maximum_drawdown",
            "sharpe_zero_risk_free",
            "mean_close_exposure",
            "trade_count",
            "hit_rate",
            "total_fees",
        ]
    ].copy()
    percentages = [
        "net_total_return",
        "annualized_return",
        "maximum_drawdown",
        "mean_close_exposure",
        "hit_rate",
    ]
    displayed[percentages] *= 100
    st.dataframe(
        displayed,
        hide_index=True,
        width="stretch",
        column_config={
            name: st.column_config.NumberColumn(format="%.2f%%") for name in percentages
        },
    )
    st.caption(
        "CSV exports retain raw decimal fractions (0.10 = 10%). Undefined ratios appear blank. "
        "Benchmark exposure differs from "
        "the breakout strategies; its return is market context, not evidence of model skill."
    )
    curves = pd.concat(
        [result.daily.assign(strategy=NAMES[name]) for name, result in results.items()],
        ignore_index=True,
    )
    # Include initial cash before the first open so entry costs appear in the curve.
    anchor = pd.DataFrame(
        [
            {
                "session": start - pd.Timedelta(days=1),
                "equity": settings.initial_cash,
                "strategy": NAMES[name],
            }
            for name in results
        ]
    )
    equity = pd.concat([anchor, curves], ignore_index=True).sort_values("session")
    st.plotly_chart(
        px.line(
            equity,
            x="session",
            y="equity",
            color="strategy",
            title="Daily net equity · open positions marked to market",
        ),
        width="stretch",
    )
    st.plotly_chart(
        px.line(
            curves,
            x="session",
            y="drawdown",
            color="strategy",
            title="Drawdown from prior closing peak or starting capital",
        ),
        width="stretch",
    )
    strategy = st.selectbox(
        "Inspect strategy", list(results), format_func=NAMES.get, key="portfolio-strategy"
    )
    result = results[strategy]
    metrics = report["metrics"][strategy]
    with st.expander("All performance metrics and trade-return distribution"):
        st.json(metrics)
        if len(result.trades):
            st.plotly_chart(
                px.histogram(
                    result.trades, x="net_return", nbins=25, title="Net return per completed trade"
                ),
                width="stretch",
            )
        _download(comparison, "portfolio_metrics.csv")
    st.plotly_chart(
        px.line(
            result.daily,
            x="session",
            y=["cash", "positions_value"],
            title="Cash and marked position value",
        ),
        width="stretch",
    )
    st.plotly_chart(
        px.line(
            result.daily,
            x="session",
            y="exposure",
            title="Closing stock exposure · position value / equity",
        ),
        width="stretch",
    )
    session = st.select_slider(
        "Inspect closing balances",
        options=result.daily["session"].tolist(),
        value=result.daily["session"].iloc[-1],
        format_func=lambda item: str(item.date()),
        key=f"portfolio-session-{path.name}-{strategy}",
    )
    day = result.daily.loc[result.daily["session"].eq(session)].iloc[0]
    columns = st.columns(4)
    for column, label, value in zip(
        columns,
        ["Cash", "Positions value", "Equity", "Open positions"],
        [day.cash, day.positions_value, day.equity, day.positions_count],
        strict=True,
    ):
        column.metric(label, f"{value:,.2f}" if label != "Open positions" else f"{value:.0f}")
    st.dataframe(
        result.positions.loc[result.positions["session"].eq(session)],
        hide_index=True,
        width="stretch",
    )
    tabs = st.tabs(["Trades", "Signal decisions and skips", "Cash transactions", "Daily ledger"])
    for tab, frame, name in zip(
        tabs,
        [result.trades, result.decisions, result.transactions, result.daily],
        ["trades", "decisions", "transactions", "daily"],
        strict=True,
    ):
        with tab:
            st.dataframe(frame, hide_index=True, width="stretch")
            _download(frame, f"{strategy}_{name}.csv")
    with st.expander("Accounting formulas and skip reasons"):
        st.markdown(
            "Morning equity = cash + existing units × current open. Freeze this value for "
            "the entire entry batch. Budget = min(target fraction × morning equity, cash). "
            "Units = budget / [open × (1 + slippage) × (1 + fee)].\n\n"
            "Exit cash = units × close × (1 − slippage) × (1 − fee). "
            "Closing equity = cash + remaining units × closing price. "
            "Slippage is already in fill prices; it is not deducted again.\n\n"
            "`already_held`: the stock is still held at the open, even if it exits that close. "
            "`no_position_slot`: maximum holdings reached. `insufficient_cash`: no cash left. "
            "`incomplete_horizon`: ten holding sessions cannot fit before the window ends.\n\n"
            "Daily returns include the first session relative to starting cash. Annualization "
            "uses 252 sessions; Sharpe uses zero risk-free return and sample daily volatility. "
            "Turnover is both sides’ effective traded notional / mean closing equity. Exposure "
            "is measured after closing exits; intraday exposure can be higher.\n\n"
            "ML portfolio selection, exposure-matched comparisons and cost sensitivities "
            "remain future research work. The proposed 2024–2025 final holdout stays reserved."
        )
