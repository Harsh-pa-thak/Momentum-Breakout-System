"""Next-open entries, fixed-session exits, and daily self-financing ledgers."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import exchange_calendars as xcals
import pandas as pd

from momentum_breakout.config import ResearchConfig
from momentum_breakout.execution import execution_fill

Strategy = Literal["all_breakouts", "relative_volume", "benchmark_buy_hold"]
BASELINES = ("all_breakouts", "relative_volume")
DECISION_COLUMNS = [
    "event_id",
    "symbol",
    "signal_session",
    "entry_session",
    "exit_session",
    "relative_volume",
    "status",
    "reason",
    "priority",
    "sizing_equity",
    "target_outlay",
    "actual_outlay",
    "units",
]
TRADE_COLUMNS = [
    "event_id",
    "symbol",
    "signal_session",
    "entry_session",
    "exit_session",
    "units",
    "entry_open",
    "entry_effective_price",
    "entry_fee",
    "entry_outlay",
    "exit_close",
    "exit_effective_price",
    "exit_fee",
    "exit_proceeds",
    "fees",
    "slippage_cost",
    "gross_return",
    "net_return",
    "net_pnl",
]
TRANSACTION_COLUMNS = [
    "session",
    "event_id",
    "symbol",
    "side",
    "units",
    "reference_price",
    "effective_price",
    "notional",
    "fee",
    "slippage_cost",
    "cash_delta",
    "cash_after",
]
POSITION_COLUMNS = [
    "session",
    "event_id",
    "symbol",
    "units",
    "close",
    "market_value",
    "entry_outlay",
    "unrealized_pnl",
    "exit_session",
]


@dataclass
class SimulationResult:
    strategy: str
    daily: pd.DataFrame
    positions: pd.DataFrame
    transactions: pd.DataFrame
    trades: pd.DataFrame
    decisions: pd.DataFrame


def simulate_portfolio(
    bars: pd.DataFrame,
    events: pd.DataFrame,
    config: ResearchConfig,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    strategy: Strategy = "all_breakouts",
) -> SimulationResult:
    """Events supplied here must already be feature eligible; no labels/scores are used.

    Signal dates are restricted to [start, end]. End is a known experiment boundary,
    used only to reject orders whose fixed holding horizon cannot fit. Executable
    prices are read when needed; missing/invalid bars abort rather than skip a loss.
    """
    if strategy not in (*BASELINES, "benchmark_buy_hold"):
        raise ValueError(f"Unknown portfolio strategy: {strategy}")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start.tz is not None or end.tz is not None or start > end:
        raise ValueError("Use ordered, timezone-naive portfolio dates.")
    if start != start.normalize() or end != end.normalize():
        raise ValueError("Portfolio boundaries must be dates, without intraday times.")
    calendar = xcals.get_calendar(
        config.data.calendar,
        start=start - pd.Timedelta(days=30),
        end=end + pd.Timedelta(days=3 * config.execution.holding_sessions + 30),
    )
    sessions = calendar.sessions_in_range(start, end)
    if sessions.empty:
        raise ValueError("The portfolio window contains no exchange sessions.")
    # Ignore out-of-window prices, including the reserved final-holdout data.
    window = bars.loc[bars["session"].between(sessions[0], sessions[-1])].copy()
    if window.duplicated(["symbol", "session"]).any():
        raise ValueError("Portfolio bars require unique symbol/session keys.")
    indexed = window.set_index(["symbol", "session"])

    def price(symbol: str, session: pd.Timestamp, column: str) -> float:
        key = (symbol, session)
        if key not in indexed.index:
            raise ValueError(f"Missing executable bar: {symbol} {session.date()}")
        row = indexed.loc[key]
        value = float(row[column])
        if not bool(row["bar_valid"]) or not isfinite(value) or value <= 0:
            raise ValueError(f"Invalid executable bar: {symbol} {session.date()} {column}")
        return value

    selected = events.loc[events["signal_session"].between(start, end)].copy()
    if (
        selected["event_id"].duplicated().any()
        or selected.duplicated(["symbol", "signal_session"]).any()
    ):
        raise ValueError("Portfolio candidates require unique events and symbol/signal keys.")
    decisions = []
    schedule: dict[pd.Timestamp, list[dict]] = {}
    if strategy == "benchmark_buy_hold":
        schedule[sessions[0]] = [
            {
                "event_id": "benchmark-buy-hold",
                "symbol": config.data.benchmark,
                "signal_session": pd.NaT,
                "entry_session": sessions[0],
                "exit_session": sessions[-1],
                "relative_volume": None,
            }
        ]
    else:
        for event in selected.sort_values(["signal_session", "symbol"]).itertuples(index=False):
            if event.symbol not in config.data.universe:
                raise ValueError(f"Candidate outside the stock universe: {event.symbol}")
            if not calendar.is_session(event.signal_session):
                raise ValueError(f"Signal is not an exchange session: {event.signal_session}")
            if not isfinite(event.relative_volume) or event.relative_volume <= 0:
                raise ValueError("Candidate relative volume must be finite and positive.")
            record = {
                "event_id": event.event_id,
                "symbol": event.symbol,
                "signal_session": event.signal_session,
                "entry_session": calendar.session_offset(event.signal_session, 1),
                "exit_session": calendar.session_offset(
                    event.signal_session, config.execution.holding_sessions
                ),
                "relative_volume": event.relative_volume,
            }
            if record["exit_session"] > sessions[-1]:
                decisions.append({**record, "status": "skipped", "reason": "incomplete_horizon"})
            else:
                schedule.setdefault(record["entry_session"], []).append(record)

    cash = config.portfolio.initial_cash
    previous_equity = cash
    peak_equity = cash
    cumulative_fees = cumulative_slippage = 0.0
    positions: dict[str, dict] = {}
    daily, snapshots, transactions, trades = [], [], [], []

    def transact(session, position, reference, *, entry):
        nonlocal cash, cumulative_fees, cumulative_slippage
        fill = execution_fill(reference, config.execution, entry=entry)
        units = position["units"]
        cash_delta = units * fill.cash_per_unit * (-1 if entry else 1)
        cash += cash_delta
        if cash < -config.portfolio.initial_cash * 1e-10:
            raise ValueError("Accounting error: negative cash / leverage.")
        cash = max(cash, 0.0)  # Remove sub-cent floating-point residue only.
        fee, slippage = units * fill.fee_per_unit, units * fill.slippage_per_unit
        cumulative_fees += fee
        cumulative_slippage += slippage
        transactions.append(
            {
                "session": session,
                "event_id": position["event_id"],
                "symbol": position["symbol"],
                "side": "buy" if entry else "sell",
                "units": units,
                "reference_price": reference,
                "effective_price": fill.effective_price,
                "notional": units * fill.effective_price,
                "fee": fee,
                "slippage_cost": slippage,
                "cash_delta": cash_delta,
                "cash_after": cash,
            }
        )
        return fill, fee, slippage

    for session in sessions:
        # Mark positions at the current open BEFORE sizing any order in the batch.
        open_equity = cash + sum(
            position["units"] * price(symbol, session, "open")
            for symbol, position in positions.items()
        )
        target_outlay = open_equity * (
            1.0
            if strategy == "benchmark_buy_hold"
            else config.portfolio.target_entry_equity_fraction
        )
        candidates = schedule.get(session, [])
        candidates.sort(
            key=(
                (lambda item: (-item["relative_volume"], item["symbol"]))
                if strategy == "relative_volume"
                else (lambda item: item["symbol"])
            )
        )
        for priority, record in enumerate(candidates, start=1):
            decision = {
                **record,
                "priority": priority,
                "sizing_equity": open_equity,
                "target_outlay": target_outlay,
            }
            symbol = record["symbol"]
            if symbol in positions:
                reason = "already_held"
            elif len(positions) >= config.portfolio.maximum_positions:
                reason = "no_position_slot"
            elif cash <= config.portfolio.initial_cash * 1e-12:
                reason = "insufficient_cash"
            else:
                reason = None
            if reason:
                decisions.append({**decision, "status": "skipped", "reason": reason})
                continue
            entry_open = price(symbol, session, "open")
            fill = execution_fill(entry_open, config.execution, entry=True)
            budget = min(target_outlay, cash)
            position = {
                **record,
                "units": budget / fill.cash_per_unit,
                "entry_open": entry_open,
                "entry_outlay": budget,
                "entry_effective_price": fill.effective_price,
            }
            _, fee, slippage = transact(session, position, entry_open, entry=True)
            position.update(entry_fee=fee, entry_slippage=slippage)
            positions[symbol] = position
            decisions.append(
                {
                    **decision,
                    "status": "executed",
                    "reason": None,
                    "actual_outlay": budget,
                    "units": position["units"],
                }
            )

        # Every live position needs a valid close, including positions exiting today.
        closes = {symbol: price(symbol, session, "close") for symbol in positions}
        for symbol in sorted(list(positions)):
            position = positions[symbol]
            if session != position["exit_session"]:
                continue
            close = closes[symbol]
            fill, fee, slippage = transact(session, position, close, entry=False)
            proceeds = position["units"] * fill.cash_per_unit
            trades.append(
                {
                    **{key: value for key, value in position.items() if key != "entry_slippage"},
                    "exit_close": close,
                    "exit_effective_price": fill.effective_price,
                    "exit_fee": fee,
                    "exit_proceeds": proceeds,
                    "fees": position["entry_fee"] + fee,
                    "slippage_cost": position["entry_slippage"] + slippage,
                    "gross_return": close / position["entry_open"] - 1,
                    "net_return": proceeds / position["entry_outlay"] - 1,
                    "net_pnl": proceeds - position["entry_outlay"],
                }
            )
            del positions[symbol]
        position_value = sum(positions[s]["units"] * closes[s] for s in positions)
        equity = cash + position_value
        peak_equity = max(peak_equity, equity)
        daily.append(
            {
                "session": session,
                "open_equity": open_equity,
                "cash": cash,
                "positions_value": position_value,
                "equity": equity,
                "positions_count": len(positions),
                "exposure": position_value / equity,
                "daily_return": equity / previous_equity - 1,
                "drawdown": equity / peak_equity - 1,
                "cumulative_fees": cumulative_fees,
                "cumulative_slippage": cumulative_slippage,
            }
        )
        for symbol, position in sorted(positions.items()):
            value = position["units"] * closes[symbol]
            snapshots.append(
                {
                    "session": session,
                    "event_id": position["event_id"],
                    "symbol": symbol,
                    "units": position["units"],
                    "close": closes[symbol],
                    "market_value": value,
                    "entry_outlay": position["entry_outlay"],
                    "unrealized_pnl": value - position["entry_outlay"],
                    "exit_session": position["exit_session"],
                }
            )
        previous_equity = equity
    if positions:
        raise ValueError("Accounting error: an open position remained after the experiment end.")
    return SimulationResult(
        strategy,
        pd.DataFrame(daily),
        pd.DataFrame(snapshots, columns=POSITION_COLUMNS),
        pd.DataFrame(transactions, columns=TRANSACTION_COLUMNS),
        pd.DataFrame(trades, columns=TRADE_COLUMNS),
        pd.DataFrame(decisions, columns=DECISION_COLUMNS)
        .sort_values(["entry_session", "priority", "symbol"], na_position="last")
        .reset_index(drop=True),
    )
