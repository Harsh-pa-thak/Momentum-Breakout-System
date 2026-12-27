"""Adjustment and coverage checks, without filling missing executable bars."""

import numpy as np
import pandas as pd
import exchange_calendars as xcals

from momentum_breakout.data.snapshots import Snapshot

CANONICAL_VERSION = "1"
REQUIRED = ("Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits")


def canonicalize(snapshot: Snapshot, volume_lookback: int = 20) -> tuple[pd.DataFrame, dict]:
    frame = snapshot.frame.copy()
    missing_fields = sorted(set(REQUIRED) - set(frame.columns))
    if missing_fields:
        raise ValueError(f"Missing provider fields: {', '.join(missing_fields)}")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("Provider index must contain datetime sessions.")
    index = frame.index
    if index.tz is not None:
        index = index.tz_convert("America/New_York").tz_localize(None)
    if not (index == index.normalize()).all():
        raise ValueError("Daily provider sessions must be dated at local midnight.")
    frame.index = index
    if index.has_duplicates:
        raise ValueError("Duplicate symbol/session keys in provider response.")
    if not index.is_monotonic_increasing:
        raise ValueError("Provider sessions are not sorted.")
    request = snapshot.metadata["request"]
    calendar = xcals.get_calendar(
        "XNYS",
        start=pd.Timestamp(request["start"]) - pd.Timedelta(days=7),
        end=pd.Timestamp(request["end_exclusive"]) + pd.Timedelta(days=7),
    )
    expected = calendar.sessions_in_range(
        request["start"], pd.Timestamp(request["end_exclusive"]) - pd.Timedelta(days=1)
    )
    if expected.tz is not None:
        expected = expected.tz_localize(None)
    if not index.isin(expected).all():
        raise ValueError("Provider has out-of-range or non-exchange-session rows.")
    numeric = frame[list(REQUIRED)].apply(pd.to_numeric, errors="coerce")
    finite = pd.Series(np.isfinite(numeric).all(axis=1), index=index)
    positive_prices = (numeric[["Open", "High", "Low", "Close", "Adj Close"]] > 0).all(axis=1)
    consistent = (
        (numeric["High"] >= numeric[["Open", "Close", "Low"]].max(axis=1))
        & (numeric["Low"] <= numeric[["Open", "Close", "High"]].min(axis=1))
    )
    actions_valid = (numeric["Dividends"] >= 0) & (numeric["Stock Splits"] >= 0)
    if "Capital Gains" in frame:
        capital_gains = pd.to_numeric(frame["Capital Gains"], errors="coerce")
        # No silent omission of an unsupported corporate-action cash series.
        actions_valid &= capital_gains.eq(0)
    valid = finite & positive_prices & consistent & (numeric["Volume"] >= 0) & actions_valid
    factor = numeric["Adj Close"].div(numeric["Close"].where(numeric["Close"] > 0))
    bars = pd.DataFrame(index=index)
    bars.index.name = "session"
    bars["symbol"] = request["symbol"]
    for source, target in (("Open", "open"), ("High", "high"), ("Low", "low"), ("Close", "close")):
        bars[target] = numeric[source] * factor
    bars["volume"] = numeric["Volume"]
    bars["adjustment_factor"] = factor
    bars["dividends"] = numeric["Dividends"]
    bars["stock_splits"] = numeric["Stock Splits"]
    bars["bar_valid"] = valid
    # Include the signal session: a split observable today invalidates today's
    # mixed-basis reference. A future split never changes an earlier mask.
    on_calendar = pd.DataFrame(index=expected)
    on_calendar["valid"] = valid.reindex(expected, fill_value=False)
    on_calendar["split"] = numeric["Stock Splits"].gt(0).reindex(expected, fill_value=False)
    window = volume_lookback + 1
    eligible = (
        on_calendar["valid"].rolling(window, min_periods=window).sum().eq(window)
        & on_calendar["split"].rolling(window, min_periods=window).sum().eq(0)
    )
    bars["volume_window_eligible"] = eligible.reindex(index, fill_value=False)
    bars["volume_basis"] = "provider_as_received_unverified"
    bars["price_convention"] = "dividend_split_adjusted_synthetic"
    bars["snapshot_id"] = snapshot.metadata["snapshot_id"]
    bars["canonical_version"] = CANONICAL_VERSION
    gaps = expected.difference(index)
    invalid_sessions = index[~valid]
    warmup = int((index < pd.Timestamp("2016-01-01")).sum())
    audit = {
        "symbol": request["symbol"],
        "status": "passed" if len(gaps) == 0 and valid.all() else "quarantined",
        "rows": len(bars),
        "expected_sessions": len(expected),
        "first_session": index.min().date().isoformat(),
        "last_session": index.max().date().isoformat(),
        "missing_sessions": [stamp.date().isoformat() for stamp in gaps],
        "invalid_sessions": [stamp.date().isoformat() for stamp in invalid_sessions],
        "sessions_before_2016": warmup,
        "split_events": [
            {"session": stamp.date().isoformat(), "ratio": float(ratio)}
            for stamp, ratio in numeric.loc[numeric["Stock Splits"] > 0, "Stock Splits"].items()
        ],
        "volume_window_ineligible_rows": int((~bars["volume_window_eligible"]).sum()),
        "snapshot_id": snapshot.metadata["snapshot_id"],
        "snapshot_path": str(snapshot.path),
        "provider_response_sha256": snapshot.metadata["response_sha256"],
        "canonical_version": CANONICAL_VERSION,
        "volume_policy": "split session plus next lookback sessions excluded; basis unverified",
    }
    return bars.reset_index(), audit
