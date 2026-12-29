from dataclasses import replace

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from momentum_breakout.config import DataConfig, ExecutionConfig, PortfolioConfig, ResearchConfig
from momentum_breakout.labels.outcomes import build_labels
from momentum_breakout.portfolio.metrics import portfolio_metrics
from momentum_breakout.portfolio.simulator import simulate_portfolio
from momentum_breakout.portfolio.verification import verify_accounting


@pytest.fixture
def market():
    sessions = xcals.get_calendar("XNYS").sessions_in_range("2023-01-03", "2023-02-03")
    bars = pd.DataFrame(
        [
            {"symbol": symbol, "session": session, "open": 100.0, "close": 100.0, "bar_valid": True}
            for symbol in ("AAA", "BBB", "CCC", "SPY")
            for session in sessions
        ]
    )
    config = ResearchConfig(data=DataConfig(universe=("AAA", "BBB", "CCC")))
    return sessions, bars, config


def events(sessions, specifications):
    return pd.DataFrame(
        [
            {
                "event_id": f"{symbol}-{index}",
                "symbol": symbol,
                "signal_session": sessions[index],
                "relative_volume": volume,
            }
            for symbol, index, volume in specifications
        ],
        columns=["event_id", "symbol", "signal_session", "relative_volume"],
    )


def simulate(market, specifications, **kwargs):
    sessions, bars, config = market
    return simulate_portfolio(
        bars,
        events(sessions, specifications),
        config,
        start=sessions[0],
        end=sessions[-1],
        **kwargs,
    )


def test_single_trade_reconciles_cash_fees_daily_marks_and_event_label(market):
    sessions, bars, config = market
    bars.loc[(bars.symbol == "AAA") & bars.session.eq(sessions[1]), "close"] = 105.0
    bars.loc[(bars.symbol == "AAA") & bars.session.eq(sessions[10]), "close"] = 110.0
    result = simulate(market, [("AAA", 0, 2.0)])
    units = 10_000 / (100 * 1.0005 * 1.0002)
    proceeds = units * 110 * 0.9995 * 0.9998
    trade = result.trades.iloc[0]
    assert trade.entry_session == sessions[1]  # Never enter on the signal close.
    assert trade.exit_session == sessions[10]  # Entry is holding day one.
    assert trade.units == pytest.approx(units)
    assert trade.entry_outlay == pytest.approx(10_000)
    assert trade.entry_fee == pytest.approx(units * 100.05 * 0.0002)
    assert trade.exit_fee == pytest.approx(units * 109.945 * 0.0002)
    assert trade.exit_proceeds == pytest.approx(proceeds)
    assert result.daily.iloc[1].cash == pytest.approx(90_000)
    assert result.daily.iloc[1].positions_value == pytest.approx(units * 105)
    assert result.daily.iloc[1].equity == pytest.approx(90_000 + units * 105)
    assert result.daily.iloc[10].positions_count == 0
    assert result.daily.iloc[-1].equity == pytest.approx(90_000 + proceeds)
    label = build_labels(
        bars, events(sessions, [("AAA", 0, 2.0)]), config, cutoff=sessions[-1]
    ).iloc[0]
    assert trade.net_return == pytest.approx(label.net_return)
    assert trade.net_return == pytest.approx((110 * 0.9995 * 0.9998) / (100 * 1.0005 * 1.0002) - 1)
    assert verify_accounting(result, config)["status"] == "passed"


def test_sizing_equity_is_frozen_for_batch_and_cash_includes_entry_fee(market):
    sessions, bars, config = market
    config = config.model_copy(
        update={
            "portfolio": PortfolioConfig(
                initial_cash=1000.0, maximum_positions=3, target_entry_equity_fraction=0.6
            )
        }
    )
    result = simulate((sessions, bars, config), [("AAA", 0, 2.0), ("BBB", 0, 3.0)])
    assert result.decisions.sizing_equity.tolist() == [1000, 1000]
    assert result.decisions.target_outlay.tolist() == [600, 600]
    assert result.decisions.actual_outlay.tolist() == pytest.approx([600, 400])
    assert result.daily.cash.min() >= 0
    assert verify_accounting(result, config)["status"] == "passed"


def test_open_marks_existing_position_before_sizing_next_order(market):
    sessions, bars, config = market
    config = config.model_copy(
        update={
            "portfolio": PortfolioConfig(initial_cash=1000.0, target_entry_equity_fraction=0.25),
            "execution": ExecutionConfig(slippage_bps_per_side=0.0, fee_bps_per_side=0.0),
        }
    )
    bars.loc[(bars.symbol == "AAA") & bars.session.eq(sessions[2]), "open"] = 120
    result = simulate((sessions, bars, config), [("AAA", 0, 2.0), ("BBB", 1, 2.0)])
    second = result.decisions.iloc[1]
    assert second.sizing_equity == pytest.approx(750 + 2.5 * 120)
    assert second.actual_outlay == pytest.approx(1050 * 0.25)


def test_exit_close_does_not_fund_morning_entries_and_same_stock_cannot_reenter(market):
    sessions, bars, config = market
    config = config.model_copy(
        update={
            "portfolio": PortfolioConfig(
                initial_cash=1000.0, maximum_positions=3, target_entry_equity_fraction=0.6
            ),
            "execution": ExecutionConfig(
                holding_sessions=2, slippage_bps_per_side=0.0, fee_bps_per_side=0.0
            ),
        }
    )
    result = simulate(
        (sessions, bars, config),
        [
            ("AAA", 0, 2.0),
            ("BBB", 0, 2.0),
            ("AAA", 1, 2.0),
            ("CCC", 1, 2.0),
            ("CCC", 2, 2.0),
        ],
    )
    decisions = result.decisions.set_index("event_id")
    assert decisions.loc["AAA-1", "reason"] == "already_held"
    assert decisions.loc["CCC-1", "reason"] == "insufficient_cash"
    assert decisions.loc["CCC-2", "status"] == "executed"
    assert result.daily.iloc[2].cash == pytest.approx(1000)


def test_capacity_priority_and_tie_breaks_are_deterministic(market):
    sessions, bars, config = market
    config = config.model_copy(update={"portfolio": PortfolioConfig(maximum_positions=1)})
    case = (sessions, bars, config)
    candidates = [("BBB", 0, 3.0), ("AAA", 0, 2.0)]
    alphabetical = simulate(case, candidates)
    ranked = simulate(case, candidates, strategy="relative_volume")
    assert alphabetical.trades.symbol.tolist() == ["AAA"]
    assert ranked.trades.symbol.tolist() == ["BBB"]
    assert alphabetical.decisions.iloc[1].reason == "no_position_slot"
    tied = simulate(case, [("BBB", 0, 3.0), ("AAA", 0, 3.0)], strategy="relative_volume")
    assert tied.trades.symbol.tolist() == ["AAA"]
    repeated = simulate_portfolio(
        bars.sample(frac=1, random_state=2),
        events(sessions, candidates).iloc[::-1],
        config,
        start=sessions[0],
        end=sessions[-1],
        strategy="relative_volume",
    )
    for name in ("daily", "trades", "decisions", "positions", "transactions"):
        assert_frame_equal(getattr(ranked, name), getattr(repeated, name))


@pytest.mark.parametrize("mode", ["missing", "invalid", "nonfinite", "duplicate"])
def test_missing_or_invalid_executable_data_aborts_instead_of_dropping_trade(market, mode):
    sessions, bars, config = market
    mask = bars.symbol.eq("AAA") & bars.session.eq(sessions[5])
    if mode == "missing":
        bars = bars.loc[~mask]
    elif mode == "invalid":
        bars.loc[mask, "bar_valid"] = False
    elif mode == "nonfinite":
        bars.loc[mask, "close"] = np.nan
    else:
        bars = pd.concat([bars, bars.loc[mask]])
    with pytest.raises(ValueError, match="executable bar|unique"):
        simulate((sessions, bars, config), [("AAA", 0, 2.0)])


def test_end_boundary_rejects_incomplete_horizons_without_reading_future_prices(market):
    sessions, bars, config = market
    candidates = [("AAA", 0, 2.0), ("BBB", 2, 2.0)]
    result = simulate_portfolio(
        bars, events(sessions, candidates), config, start=sessions[0], end=sessions[10]
    )
    assert result.decisions.set_index("symbol").loc["BBB", "reason"] == "incomplete_horizon"
    changed = bars.copy()
    changed.loc[changed.session > sessions[10], ["open", "close"]] = np.nan
    after = simulate_portfolio(
        changed, events(sessions, candidates), config, start=sessions[0], end=sessions[10]
    )
    assert_frame_equal(result.daily, after.daily)
    assert_frame_equal(result.decisions, after.decisions)


def test_metrics_include_initial_capital_drawdown_and_flag_undefined_values(market):
    _, _, config = market
    empty = simulate(market, [])
    metrics = portfolio_metrics(empty, config.portfolio.initial_cash)
    assert metrics["net_total_return"] == 0
    assert metrics["maximum_drawdown"] == 0
    assert metrics["sharpe_zero_risk_free"] is None
    assert metrics["hit_rate"] is None
    assert metrics["turnover_two_sided"] == 0
    assert verify_accounting(empty, config)["status"] == "passed"
    traded = simulate(market, [("AAA", 0, 2.0)])
    metrics = portfolio_metrics(traded, config.portfolio.initial_cash)
    assert metrics["maximum_drawdown"] == pytest.approx(metrics["net_total_return"])
    assert metrics["maximum_drawdown"] < 0  # Flat prices still lose execution costs.
    assert metrics["total_fees"] == pytest.approx(traded.transactions.fee.sum())
    assert metrics["turnover_two_sided"] == pytest.approx(
        traded.transactions.notional.sum() / traded.daily.equity.mean()
    )
    assert metrics["annualized_daily_volatility"] == pytest.approx(
        traded.daily.daily_return.std(ddof=1) * np.sqrt(252)
    )


def test_benchmark_buys_first_open_exits_last_close_and_accounts_for_both_costs(market):
    sessions, bars, config = market
    result = simulate(market, [], strategy="benchmark_buy_hold")
    trade = result.trades.iloc[0]
    assert trade.symbol == "SPY"
    assert trade.entry_session == sessions[0]
    assert trade.exit_session == sessions[-1]
    assert trade.entry_outlay == config.portfolio.initial_cash
    assert result.daily.iloc[0].cash == pytest.approx(0)
    assert result.daily.iloc[0].positions_count == 1
    assert verify_accounting(result, config)["status"] == "passed"


def test_independent_accounting_detects_a_changed_saved_balance(market):
    result = simulate(market, [("AAA", 0, 2.0)])
    altered = result.daily.copy()
    altered.loc[4, "cash"] += 1
    with pytest.raises(ValueError, match="daily cash"):
        verify_accounting(replace(result, daily=altered), market[2])
