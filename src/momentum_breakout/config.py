"""Validated research assumptions; a draft is not a frozen experiment."""

from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Symbol = Annotated[str, StringConstraints(pattern=r"^[A-Z][A-Z0-9.-]*$")]


class StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)


class DataConfig(StrictConfig):
    calendar: Literal["XNYS"] = "XNYS"
    benchmark: Symbol = "SPY"
    price_convention: Literal["dividend_split_adjusted_synthetic"] = (
        "dividend_split_adjusted_synthetic"
    )
    volume_policy: Literal["normalize_split_basis_or_exclude_affected_windows"] = (
        "normalize_split_basis_or_exclude_affected_windows"
    )
    warmup_sessions: int = Field(default=252, ge=252)
    universe: tuple[Symbol, ...] = ()
    universe_snapshot_date: date | None = None
    universe_rationale: str | None = None
    download_start: date | None = None
    download_end_exclusive: date | None = None
    signal_start: date | None = None
    signal_end: date | None = None
    holdout_start: date | None = None

    @model_validator(mode="after")
    def validate_research_dates_and_universe(self) -> Self:
        if (
            self.download_start
            and self.download_end_exclusive
            and self.download_start >= self.download_end_exclusive
        ):
            raise ValueError("download_start must precede download_end_exclusive.")
        if len(self.universe) != len(set(self.universe)):
            raise ValueError("Universe must contain unique symbols.")
        if self.benchmark in self.universe:
            raise ValueError("Benchmark must not appear in the stock universe.")
        if self.signal_start and self.signal_end and self.signal_start >= self.signal_end:
            raise ValueError("signal_start must precede signal_end.")
        if self.holdout_start:
            if self.signal_start and self.holdout_start <= self.signal_start:
                raise ValueError("holdout_start must follow signal_start.")
            if self.signal_end and self.holdout_start > self.signal_end:
                raise ValueError("holdout_start must not follow signal_end.")
        return self


class SignalConfig(StrictConfig):
    lookback_sessions: int = Field(default=20, ge=1)
    minimum_relative_volume: float = Field(default=1.5, gt=0)


class ExecutionConfig(StrictConfig):
    holding_sessions: int = Field(default=10, ge=1)
    slippage_bps_per_side: float = Field(default=5.0, ge=0, lt=10_000)
    fee_bps_per_side: float = Field(default=2.0, ge=0, lt=10_000)


class PortfolioConfig(StrictConfig):
    initial_cash: float = Field(default=100_000.0, gt=0)
    maximum_positions: int = Field(default=10, ge=1)
    target_entry_equity_fraction: float = Field(default=0.10, gt=0, le=1)


class ResearchConfig(StrictConfig):
    schema_version: Literal[1] = 1
    name: str = Field(default="v1-foundations", min_length=1)
    status: Literal["draft", "frozen"] = "draft"
    random_seed: int = Field(default=42, ge=0)
    data: DataConfig = Field(default_factory=DataConfig)
    signal: SignalConfig = Field(default_factory=SignalConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    portfolio: PortfolioConfig = Field(default_factory=PortfolioConfig)

    @model_validator(mode="after")
    def require_frozen_contract_fields(self) -> Self:
        if self.status == "frozen":
            required = (
                "universe",
                "universe_snapshot_date",
                "universe_rationale",
                "signal_start",
                "signal_end",
                "holdout_start",
            )
            missing = [field for field in required if not getattr(self.data, field)]
            if missing:
                raise ValueError("Frozen contract is missing: " + ", ".join(missing))
        return self


def load_config(path: str | Path) -> ResearchConfig:
    """Read YAML without silently accepting misspelled keys or coerced strings."""
    with Path(path).open(encoding="utf-8") as handle:
        try:
            values = yaml.safe_load(handle)
        except yaml.YAMLError as error:
            raise ValueError(f"Invalid YAML: {error}") from error
    if not isinstance(values, dict):
        raise ValueError("Configuration must be a YAML mapping.")
    # YAML has lists, whereas the in-memory universe is immutable.
    data = values.get("data")
    if isinstance(data, dict) and isinstance(data.get("universe"), list):
        data["universe"] = tuple(data["universe"])
    return ResearchConfig.model_validate(values)
