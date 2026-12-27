"""Detect real-data events without using labels or future returns."""

from hashlib import sha256

import exchange_calendars as xcals
import pandas as pd

from momentum_breakout.config import ResearchConfig


def detect_breakouts(bars: pd.DataFrame, config: ResearchConfig) -> pd.DataFrame:
    required = {
        "symbol",
        "session",
        "close",
        "high",
        "volume",
        "bar_valid",
        "volume_window_eligible",
        "snapshot_id",
    }
    if required - set(bars.columns):
        raise ValueError(f"Missing canonical columns: {sorted(required - set(bars.columns))}")
    if bars.duplicated(["symbol", "session"]).any():
        raise ValueError("Duplicate symbol/session keys.")
    lookback = config.signal.lookback_sessions
    events = []
    for symbol, stock in bars.groupby("symbol", sort=True):
        if symbol == config.data.benchmark:
            continue
        if symbol not in config.data.universe:
            raise ValueError(f"{symbol} is not in the recorded universe.")
        stock = stock.sort_values("session").set_index("session")
        calendar = xcals.get_calendar(
            "XNYS", start=str(stock.index.min().date()), end=str(stock.index.max().date())
        )
        expected = calendar.sessions_in_range(stock.index.min(), stock.index.max())
        if len(expected.difference(stock.index)):
            raise ValueError(f"{symbol}: missing sessions; resolve the audit before detection.")
        if not stock["bar_valid"].all():
            raise ValueError(f"{symbol}: invalid bars; resolve the audit before detection.")
        reference = stock["high"].shift(1).rolling(lookback, min_periods=lookback).max()
        denominator = stock["volume"].shift(1).rolling(lookback, min_periods=lookback).mean()
        relative_volume = stock["volume"].div(denominator.where(denominator > 0))
        valid = (
            stock["volume_window_eligible"]
            & stock["close"].gt(reference)
            & relative_volume.ge(config.signal.minimum_relative_volume)
        )
        for session, row in stock.loc[valid].iterrows():
            event_key = (
                f"breakout-v1|{symbol}|{session.date().isoformat()}|"
                f"{lookback}|{config.signal.minimum_relative_volume}"
            )
            events.append(
                {
                    "event_id": sha256(event_key.encode()).hexdigest()[:24],
                    "symbol": symbol,
                    "signal_session": session,
                    "signal_close": row["close"],
                    "reference_high": reference.loc[session],
                    "relative_volume": relative_volume.loc[session],
                    "snapshot_id": row["snapshot_id"],
                    "signal_version": "1",
                }
            )
    columns = [
        "event_id",
        "symbol",
        "signal_session",
        "signal_close",
        "reference_high",
        "relative_volume",
        "snapshot_id",
        "signal_version",
    ]
    return (
        pd.DataFrame(events, columns=columns)
        .sort_values(["signal_session", "symbol"])
        .reset_index(drop=True)
    )
