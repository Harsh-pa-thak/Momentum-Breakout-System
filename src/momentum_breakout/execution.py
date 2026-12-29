"""Shared arithmetic for a single trade in adjusted synthetic price units."""

from dataclasses import dataclass
from math import isfinite

from momentum_breakout.config import ExecutionConfig


@dataclass(frozen=True)
class Fill:
    effective_price: float
    fee_per_unit: float
    cash_per_unit: float
    slippage_per_unit: float


def execution_fill(price: float, config: ExecutionConfig, *, entry: bool) -> Fill:
    """One side of a trade; cash includes fees and is positive on either side."""
    if not isfinite(price) or price <= 0:
        raise ValueError("Execution prices must be finite and positive.")
    slippage = config.slippage_bps_per_side / 10_000
    fee = config.fee_bps_per_side / 10_000
    effective = price * (1 + slippage if entry else 1 - slippage)
    fee_per_unit = effective * fee
    return Fill(
        effective,
        fee_per_unit,
        effective + fee_per_unit if entry else effective - fee_per_unit,
        price * slippage,
    )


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
    entry = execution_fill(entry_open, config, entry=True)
    exit_ = execution_fill(exit_close, config, entry=False)
    net_return = exit_.cash_per_unit / entry.cash_per_unit - 1
    return TradeReturn(
        entry_effective_price=entry.effective_price,
        exit_effective_price=exit_.effective_price,
        entry_fee_per_unit=entry.fee_per_unit,
        exit_fee_per_unit=exit_.fee_per_unit,
        entry_outlay_per_unit=entry.cash_per_unit,
        exit_proceeds_per_unit=exit_.cash_per_unit,
        gross_return=exit_close / entry_open - 1,
        net_return=net_return,
        label=int(net_return > 0),
    )
