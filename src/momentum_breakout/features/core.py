"""The prespecified 17 features; no fitted transformations or future labels."""

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from momentum_breakout.config import ResearchConfig

FEATURE_VERSION = "1"
FEATURE_COLUMNS = [
    "return_5",
    "return_20",
    "return_60",
    "close_sma20",
    "close_sma50",
    "sma20_change_10",
    "breakout_distance",
    "prior_range_width",
    "relative_volume",
    "volume_5_prior20",
    "return_std20",
    "atr14_close",
    "opening_gap",
    "close_location",
    "market_return_20",
    "market_std20",
    "relative_return_20",
]


def build_features(
    bars: pd.DataFrame, events: pd.DataFrame, config: ResearchConfig
) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame(
            {
                "event_id": pd.Series(dtype="str"),
                "symbol": pd.Series(dtype="str"),
                "signal_session": pd.Series(dtype="datetime64[ns]"),
                "feature_version": pd.Series(dtype="str"),
                "feature_eligible": pd.Series(dtype="bool"),
                **{name: pd.Series(dtype="float64") for name in FEATURE_COLUMNS},
            }
        )
    if bars.duplicated(["symbol", "session"]).any():
        raise ValueError("Features require unique canonical symbol/session keys.")
    if not bars["bar_valid"].all():
        raise ValueError("Features cannot use invalid canonical bars.")
    benchmark = (
        bars.loc[bars["symbol"] == config.data.benchmark]
        .sort_values("session")
        .set_index("session")
    )
    if benchmark.empty:
        raise ValueError("Benchmark bars are required for market-context features.")
    market_return = benchmark["close"].pct_change(20, fill_method=None)
    market_std = (
        benchmark["close"].pct_change(fill_method=None).rolling(20, min_periods=20).std(ddof=1)
    )
    tables = []
    for symbol, stock in bars.groupby("symbol", sort=True):
        if symbol == config.data.benchmark:
            continue
        stock = stock.sort_values("session").set_index("session")
        calendar = xcals.get_calendar(
            "XNYS",
            start=stock.index.min() - pd.Timedelta(days=7),
            end=stock.index.max() + pd.Timedelta(days=7),
        )
        expected = calendar.sessions_in_range(stock.index.min(), stock.index.max())
        if len(expected.difference(stock.index)):
            raise ValueError(
                f"{symbol}: missing sessions cannot be compressed into feature windows."
            )
        if not stock.index.isin(benchmark.index).all():
            raise ValueError(f"{symbol}: benchmark sessions do not align.")
        close, high, low, volume = (stock[column] for column in ("close", "high", "low", "volume"))
        previous = close.shift(1)
        sma20, sma50 = (
            close.rolling(20, min_periods=20).mean(),
            close.rolling(50, min_periods=50).mean(),
        )
        reference = (
            high.shift(1)
            .rolling(config.signal.lookback_sessions, min_periods=config.signal.lookback_sessions)
            .max()
        )
        prior_low = (
            low.shift(1)
            .rolling(config.signal.lookback_sessions, min_periods=config.signal.lookback_sessions)
            .min()
        )
        prior_volume = (
            volume.shift(1)
            .rolling(config.signal.lookback_sessions, min_periods=config.signal.lookback_sessions)
            .mean()
        )
        prior_volume = prior_volume.where(prior_volume > 0)
        true_range = pd.concat(
            [high - low, (high - previous).abs(), (low - previous).abs()], axis=1
        ).max(axis=1)
        frame = pd.DataFrame(index=stock.index)
        for horizon in (5, 20, 60):
            frame[f"return_{horizon}"] = close.pct_change(horizon, fill_method=None)
        frame["close_sma20"] = close / sma20 - 1
        frame["close_sma50"] = close / sma50 - 1
        frame["sma20_change_10"] = sma20 / sma20.shift(10) - 1
        frame["breakout_distance"] = close / reference - 1
        frame["prior_range_width"] = (reference - prior_low) / previous
        frame["relative_volume"] = volume / prior_volume
        frame["volume_5_prior20"] = volume.rolling(5, min_periods=5).mean() / prior_volume
        frame["return_std20"] = (
            close.pct_change(fill_method=None).rolling(20, min_periods=20).std(ddof=1)
        )
        frame["atr14_close"] = true_range.rolling(14, min_periods=14).mean() / close
        frame["opening_gap"] = stock["open"] / previous - 1
        frame["close_location"] = ((close - low) / (high - low).where(high > low)).fillna(0.5)
        frame["market_return_20"] = market_return.reindex(stock.index)
        frame["market_std20"] = market_std.reindex(stock.index)
        frame["relative_return_20"] = frame["return_20"] - frame["market_return_20"]
        frame["feature_eligible"] = (
            pd.Series(np.arange(len(stock)), index=stock.index).ge(config.data.warmup_sessions)
            & stock["volume_window_eligible"]
            & np.isfinite(frame[FEATURE_COLUMNS]).all(axis=1)
        )
        frame["symbol"] = symbol
        tables.append(frame.reset_index())
    columns = [
        "event_id",
        "symbol",
        "signal_session",
        "feature_version",
        "feature_eligible",
        *FEATURE_COLUMNS,
    ]
    if not tables:
        return pd.DataFrame(columns=columns)
    features = pd.concat(tables, ignore_index=True).rename(columns={"session": "signal_session"})
    result = events[["event_id", "symbol", "signal_session"]].merge(
        features, on=["symbol", "signal_session"], how="left", validate="one_to_one"
    )
    result["feature_version"] = FEATURE_VERSION
    result["feature_eligible"] = result["feature_eligible"].fillna(False).astype(bool)
    return result[columns]
