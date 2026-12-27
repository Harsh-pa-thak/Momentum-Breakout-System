"""Shared arithmetic for a single trade in adjusted synthetic price units."""

from dataclasses import dataclass
from math import isfinite

from momentum_breakout.config import ExecutionConfig


@dataclass(frozen=True)
class TradeReturn:
    entry_effective_price: float
    exit_effective_price: float
    entry_fee_per_unit: float
    exit_fee_per_unit: float
    entry_outlay_per_unit: float
    exit_proceeds_per_unit: float
    gross_return: float
    net_return: float
    label: int


def calculate_trade_return(
    entry_open: float, exit_close: float, config: ExecutionConfig
) -> TradeReturn:
    """Apply adverse slippage and proportional fees exactly once per side."""
    if any(not isfinite(price) or price <= 0 for price in (entry_open, exit_close)):
        raise ValueError("Entry and exit prices must be finite and positive.")
    slippage = config.slippage_bps_per_side / 10_000
    fee = config.fee_bps_per_side / 10_000
    entry = entry_open * (1 + slippage)
    exit_ = exit_close * (1 - slippage)
    outlay = entry * (1 + fee)
    proceeds = exit_ * (1 - fee)
    net_return = proceeds / outlay - 1
    return TradeReturn(
        entry_effective_price=entry,
        exit_effective_price=exit_,
        entry_fee_per_unit=entry * fee,
        exit_fee_per_unit=exit_ * fee,
        entry_outlay_per_unit=outlay,
        exit_proceeds_per_unit=proceeds,
        gross_return=exit_close / entry_open - 1,
        net_return=net_return,
        label=int(net_return > 0),
    )
