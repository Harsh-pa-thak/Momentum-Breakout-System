"""Reconcile saved ledgers independently of the simulator's internal cash state."""

import numpy as np
import pandas as pd

from momentum_breakout.config import ResearchConfig
from momentum_breakout.execution import calculate_trade_return
from momentum_breakout.portfolio.simulator import SimulationResult


def verify_accounting(result: SimulationResult, config: ResearchConfig) -> dict:
    """Raise on a reconciliation failure; no silent repair or dropped rows."""
    daily, transactions, trades = result.daily, result.transactions, result.trades

    def equal(left, right, description):
        if not np.allclose(left, right, rtol=1e-10, atol=1e-7):
            raise ValueError(f"Portfolio reconciliation failed: {description}")

    cash = config.portfolio.initial_cash
    inventory = {}
    accumulated_fees = accumulated_slippage = 0.0
    previous_equity = peak = cash
    for row in daily.itertuples(index=False):
        fills = transactions.loc[transactions["session"].eq(row.session)]
        for fill in fills.itertuples(index=False):
            entry = fill.side == "buy"
            s = config.execution.slippage_bps_per_side / 10_000
            f = config.execution.fee_bps_per_side / 10_000
            effective = fill.reference_price * (1 + s if entry else 1 - s)
            equal(fill.effective_price, effective, "effective fill price")
            equal(fill.notional, fill.units * effective, "fill notional")
            equal(fill.fee, fill.notional * f, "fill fee")
            equal(fill.slippage_cost, fill.units * fill.reference_price * s, "fill slippage")
            equal(
                fill.cash_delta,
                -(fill.notional + fill.fee) if entry else fill.notional - fill.fee,
                "cash flow",
            )
            if entry:
                if fill.symbol in inventory:
                    raise ValueError("Portfolio reconciliation failed: overlapping positions")
                inventory[fill.symbol] = fill.units
            else:
                equal(inventory.pop(fill.symbol), fill.units, "exit units")
            cash += fill.cash_delta
            equal(cash, fill.cash_after, "transaction cash balance")
            accumulated_fees += fill.fee
            accumulated_slippage += fill.slippage_cost
        snapshot = result.positions.loc[result.positions["session"].eq(row.session)]
        if set(snapshot["symbol"]) != set(inventory) or len(snapshot) != len(inventory):
            raise ValueError("Portfolio reconciliation failed: daily inventory")
        for position in snapshot.itertuples(index=False):
            equal(position.units, inventory[position.symbol], "position units")
            equal(position.market_value, position.units * position.close, "position valuation")
            equal(
                position.unrealized_pnl,
                position.market_value - position.entry_outlay,
                "unrealized P&L",
            )
        equal(row.positions_value, snapshot["market_value"].sum(), "positions value")
        equal(row.positions_count, len(inventory), "positions count")
        if cash < -1e-7 or len(inventory) > config.portfolio.maximum_positions:
            raise ValueError("Portfolio reconciliation failed: cash or capacity limit")
        equal(row.cash, cash, "daily cash")
        equal(row.equity, cash + row.positions_value, "daily equity")
        equal(row.exposure, row.positions_value / row.equity, "daily exposure")
        equal(row.cumulative_fees, accumulated_fees, "cumulative fees")
        equal(row.cumulative_slippage, accumulated_slippage, "cumulative slippage")
        equal(row.daily_return, row.equity / previous_equity - 1, "daily return")
        peak = max(peak, row.equity)
        equal(row.drawdown, row.equity / peak - 1, "drawdown")
        previous_equity = row.equity
    if inventory:
        raise ValueError("Portfolio reconciliation failed: positions remain at end")
    if len(transactions) != 2 * len(trades):
        raise ValueError("Portfolio reconciliation failed: trade/fill counts")
    for trade in trades.itertuples(index=False):
        reference = calculate_trade_return(trade.entry_open, trade.exit_close, config.execution)
        equal(trade.net_return, reference.net_return, "event/portfolio return")
        equal(trade.entry_outlay, trade.units * reference.entry_outlay_per_unit, "trade outlay")
        equal(trade.exit_proceeds, trade.units * reference.exit_proceeds_per_unit, "trade proceeds")
        equal(trade.net_pnl, trade.exit_proceeds - trade.entry_outlay, "realized P&L")
        if pd.notna(trade.signal_session):
            if trade.entry_session <= trade.signal_session:
                raise ValueError("Portfolio reconciliation failed: same-session entry")
    equal(
        daily["equity"].iloc[-1] - config.portfolio.initial_cash,
        trades["net_pnl"].sum(),
        "final equity and realized P&L",
    )
    return {
        "status": "passed",
        "sessions": len(daily),
        "trades": len(trades),
        "checks": [
            "cash flows",
            "fill costs",
            "position inventory",
            "daily valuation",
            "capacity",
            "daily returns and drawdowns",
            "event-return reconciliation",
            "final equity versus realized P&L",
        ],
    }
