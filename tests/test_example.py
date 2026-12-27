from dataclasses import replace
from datetime import date

import pytest

from momentum_breakout.config import ExecutionConfig, ResearchConfig, SignalConfig
from momentum_breakout.example import (
    build_example_bars,
    check_candidate,
    resolve_horizon,
    run_example,
)
from momentum_breakout.execution import calculate_trade_return


def test_worked_example_reconciles_with_hand_calculation():
    result = run_example(ResearchConfig())
    assert result["candidate"]["eligible"] is True
    assert result["candidate"]["reference_high"] == 100
    assert result["candidate"]["relative_volume"] == 1.5
    assert result["signal_session"] == "2024-12-20"
    assert result["entry_session"] == "2024-12-23"
    assert result["exit_session"] == "2025-01-07"
    outcome = result["outcome"]
    assert outcome["entry_effective_price"] == pytest.approx(103.0515)
    assert outcome["exit_effective_price"] == pytest.approx(107.946)
    assert outcome["entry_fee_per_unit"] == pytest.approx(0.0206103)
    assert outcome["exit_fee_per_unit"] == pytest.approx(0.0215892)
    assert outcome["entry_outlay_per_unit"] == pytest.approx(103.0721103)
    assert outcome["exit_proceeds_per_unit"] == pytest.approx(107.9244108)
    assert outcome["net_return"] == pytest.approx(107.9244108 / 103.0721103 - 1)
    assert outcome["label"] == 1


def test_holding_sessions_skip_holidays_and_weekends_but_include_short_session():
    assert run_example(ResearchConfig())["holding_sessions"] == [
        "2024-12-23",
        "2024-12-24",
        "2024-12-26",
        "2024-12-27",
        "2024-12-30",
        "2024-12-31",
        "2025-01-02",
        "2025-01-03",
        "2025-01-06",
        "2025-01-07",
    ]
    schedule = resolve_horizon(date(2024, 12, 20), holding_sessions=1)
    assert schedule.entry_session == schedule.exit_session == date(2024, 12, 23)


def test_current_high_and_volume_are_excluded_from_reference_windows():
    bars = build_example_bars()
    signal = replace(bars[20], high=999, volume=3000)
    result = check_candidate(bars[:20], signal, SignalConfig())
    assert result.reference_high == 100
    assert result.relative_volume == 3.0
    assert result.eligible


def test_price_must_be_strictly_above_reference():
    bars = build_example_bars()
    signal = replace(bars[20], close=100)
    assert not check_candidate(bars[:20], signal, SignalConfig()).eligible


def test_volume_threshold_includes_equality_but_rejects_lower_volume():
    bars = build_example_bars()
    assert check_candidate(bars[:20], bars[20], SignalConfig()).eligible
    signal = replace(bars[20], volume=1499)
    assert not check_candidate(bars[:20], signal, SignalConfig()).eligible


def test_zero_reference_volume_is_ineligible():
    bars = build_example_bars()
    result = check_candidate(
        [replace(bar, volume=0) for bar in bars[:20]], bars[20], SignalConfig()
    )
    assert not result.eligible
    assert result.relative_volume is None
    assert result.reason == "invalid_volume_denominator"


def test_future_bar_mutation_does_not_change_earlier_candidate():
    bars = build_example_bars()
    before = check_candidate(bars[:20], bars[20], SignalConfig())
    bars[21:] = [replace(bar, high=1_000_000, close=999_999, volume=1e12) for bar in bars[21:]]
    assert check_candidate(bars[:20], bars[20], SignalConfig()) == before


def test_flat_price_loses_money_after_costs_and_zero_return_label_is_negative():
    base = calculate_trade_return(100, 100, ExecutionConfig())
    assert base.net_return < 0
    assert base.label == 0
    zero_cost = ExecutionConfig(slippage_bps_per_side=0, fee_bps_per_side=0)
    flat = calculate_trade_return(100, 100, zero_cost)
    assert flat.net_return == 0
    assert flat.label == 0
    assert calculate_trade_return(100, 110, zero_cost).net_return == pytest.approx(0.1)


@pytest.mark.parametrize("price", [0, -1, float("nan"), float("inf")])
def test_invalid_trade_prices_are_rejected(price):
    with pytest.raises(ValueError, match="finite and positive"):
        calculate_trade_return(price, 100, ExecutionConfig())
    with pytest.raises(ValueError, match="finite and positive"):
        calculate_trade_return(100, price, ExecutionConfig())


def test_calendar_rejects_a_holiday_signal():
    with pytest.raises(ValueError, match="exchange session"):
        resolve_horizon(date(2024, 12, 25))
