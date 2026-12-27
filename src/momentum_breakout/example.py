"""Small offline reference example, not the production data/event pipeline."""

from dataclasses import asdict, dataclass
from datetime import date
from math import isfinite

import exchange_calendars as xcals

from momentum_breakout.config import ResearchConfig, SignalConfig
from momentum_breakout.execution import calculate_trade_return


@dataclass(frozen=True)
class ExampleBar:
    session: date
    open: float
    high: float
    low: float
    close: float
    volume: float

    def __post_init__(self) -> None:
        prices = (self.open, self.high, self.low, self.close)
        if any(not isfinite(price) or price <= 0 for price in prices):
            raise ValueError("OHLC must be finite and positive.")
        if not self.low <= min(self.open, self.close) <= max(self.open, self.close) <= self.high:
            raise ValueError("OHLC values are inconsistent.")
        if not isfinite(self.volume) or self.volume < 0:
            raise ValueError("Volume must be finite and nonnegative.")


@dataclass(frozen=True)
class CandidateCheck:
    eligible: bool
    reference_high: float | None
    relative_volume: float | None
    reason: str


def check_candidate(
    prior_bars: list[ExampleBar], current: ExampleBar, config: SignalConfig
) -> CandidateCheck:
    """Inspect only the prior window and current completed bar."""
    if len(prior_bars) != config.lookback_sessions:
        raise ValueError("Supply exactly one prior lookback window.")
    sessions = [bar.session for bar in [*prior_bars, current]]
    if sessions != sorted(set(sessions)):
        raise ValueError("Bars must have unique, increasing sessions.")
    reference_high = max(bar.high for bar in prior_bars)
    mean_volume = sum(bar.volume for bar in prior_bars) / len(prior_bars)
    if mean_volume <= 0:
        return CandidateCheck(False, reference_high, None, "invalid_volume_denominator")
    relative_volume = current.volume / mean_volume
    eligible = current.close > reference_high and relative_volume >= config.minimum_relative_volume
    return CandidateCheck(
        eligible, reference_high, relative_volume, "candidate" if eligible else "rule"
    )


@dataclass(frozen=True)
class Horizon:
    entry_session: date
    exit_session: date


def resolve_horizon(signal_session: date, holding_sessions: int = 10) -> Horizon:
    """Schedule by exchange sessions; this does not certify observed data coverage."""
    if holding_sessions < 1:
        raise ValueError("holding_sessions must be positive.")
    calendar = xcals.get_calendar("XNYS")
    if not calendar.is_session(signal_session.isoformat()):
        raise ValueError("Signal date must be an exchange session.")
    entry = calendar.session_offset(signal_session.isoformat(), 1).date()
    exit_ = calendar.session_offset(signal_session.isoformat(), holding_sessions).date()
    return Horizon(entry, exit_)


def build_example_bars() -> list[ExampleBar]:
    """Synthetic prices on real sessions, including the year-end holidays."""
    calendar = xcals.get_calendar("XNYS")
    dates = calendar.sessions_in_range("2024-11-21", "2025-01-07")
    bars = []
    for timestamp in dates:
        session = timestamp.date()
        if session < date(2024, 12, 20):
            bar = ExampleBar(session, 98, 100, 97, 99, 1000)
        elif session == date(2024, 12, 20):
            bar = ExampleBar(session, 100, 103, 99, 102, 1500)
        elif session == date(2025, 1, 7):
            bar = ExampleBar(session, 107, 109, 106, 108, 1000)
        else:
            bar = ExampleBar(session, 103, 105, 102, 104, 1000)
        bars.append(bar)
    return bars


def run_example(config: ResearchConfig) -> dict:
    """Return inspectable evidence using only the fixed foundation assumptions."""
    if config.signal.lookback_sessions != 20 or config.execution.holding_sessions != 10:
        raise ValueError(
            "The hand-worked fixture requires a 20-session lookback and 10-session hold."
        )
    bars = build_example_bars()
    signal = bars[20]
    candidate = check_candidate(bars[:20], signal, config.signal)
    horizon = resolve_horizon(signal.session, config.execution.holding_sessions)
    by_session = {bar.session: bar for bar in bars}
    entry = by_session[horizon.entry_session]
    exit_ = by_session[horizon.exit_session]
    result = calculate_trade_return(entry.open, exit_.close, config.execution)
    return {
        "synthetic": True,
        "config_name": config.name,
        "config_status": config.status,
        "signal_session": signal.session.isoformat(),
        "signal_close": signal.close,
        "prior_window_start": bars[0].session.isoformat(),
        "prior_window_end": bars[19].session.isoformat(),
        "candidate": asdict(candidate),
        "entry_session": entry.session.isoformat(),
        "exit_session": exit_.session.isoformat(),
        "holding_sessions": [bar.session.isoformat() for bar in bars[21:]],
        "entry_open": entry.open,
        "exit_close": exit_.close,
        "outcome": asdict(result),
    }
