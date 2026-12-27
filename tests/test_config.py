from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from momentum_breakout.config import DataConfig, ExecutionConfig, ResearchConfig, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_base_config_preserves_specification_and_draft_status():
    config = load_config(ROOT / "configs/base.yaml")
    assert config.status == "draft"
    assert len(config.data.universe) == 50
    assert config.data.benchmark not in config.data.universe
    assert config.data.universe_snapshot_date == date(2026, 12, 26)
    assert config.data.holdout_start is None
    assert config.signal.lookback_sessions == 20
    assert config.signal.minimum_relative_volume == 1.5
    assert config.execution.holding_sessions == 10
    assert config.execution.slippage_bps_per_side == 5
    assert config.execution.fee_bps_per_side == 2


@pytest.mark.parametrize("cost", [-1.0, 10_000.0, float("nan"), float("inf")])
def test_invalid_costs_are_rejected(cost):
    with pytest.raises(ValidationError):
        ExecutionConfig(fee_bps_per_side=cost)


def test_misspelled_yaml_key_is_not_silently_ignored(tmp_path):
    config = tmp_path / "bad.yaml"
    config.write_text("signal:\n  lookbak_sessions: 20\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="lookbak_sessions"):
        load_config(config)


def test_empty_yaml_is_rejected(tmp_path):
    config = tmp_path / "empty.yaml"
    config.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(config)


def test_draft_cannot_be_declared_frozen_without_research_decisions():
    with pytest.raises(ValidationError, match="Frozen contract is missing"):
        ResearchConfig(status="frozen")


@pytest.mark.parametrize("universe", [("AAPL", "AAPL"), ("AAPL", "SPY")])
def test_duplicate_symbols_and_benchmark_candidates_are_rejected(universe):
    with pytest.raises(ValidationError):
        DataConfig(universe=universe)


def test_reversed_dates_are_rejected():
    with pytest.raises(ValidationError, match="signal_start"):
        DataConfig(signal_start=date(2024, 1, 1), signal_end=date(2023, 1, 1))


def test_holdout_cannot_start_after_study_ends():
    with pytest.raises(ValidationError, match="signal_end"):
        DataConfig(signal_end=date(2024, 12, 31), holdout_start=date(2025, 1, 1))


def test_documented_dates_and_universe_can_be_loaded_from_yaml(tmp_path):
    path = tmp_path / "contract.yaml"
    path.write_text(
        "status: frozen\ndata:\n"
        "  universe: [AAPL, MSFT]\n"
        "  universe_snapshot_date: 2024-01-01\n"
        "  universe_rationale: Synthetic config-validation example only\n"
        "  signal_start: 2014-01-01\n"
        "  signal_end: 2023-12-31\n"
        "  holdout_start: 2022-01-01\n",
        encoding="utf-8",
    )
    config = load_config(path)
    assert config.status == "frozen"
    assert config.data.universe == ("AAPL", "MSFT")
    assert config.data.holdout_start == date(2022, 1, 1)
