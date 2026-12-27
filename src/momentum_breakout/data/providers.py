"""Provider frames retain original column names and their session index."""

from datetime import date
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import Protocol

import pandas as pd


class ProviderError(RuntimeError):
    """A provider failed to supply the requested history."""


class BarProvider(Protocol):
    @property
    def provenance(self) -> dict: ...

    def fetch(self, symbol: str, start: date, end_exclusive: date) -> pd.DataFrame: ...


class YFinanceProvider:
    # Explicit options: never let changed downloader defaults change our convention.
    OPTIONS = {
        "interval": "1d",
        "auto_adjust": False,
        "back_adjust": False,
        "actions": True,
        "repair": False,
        "keepna": True,
        "rounding": False,
        "prepost": False,
        "timeout": 15,
    }

    @property
    def provenance(self) -> dict:
        return {"name": "yfinance", "version": version("yfinance"), "options": self.OPTIONS}

    def fetch(self, symbol: str, start: date, end_exclusive: date) -> pd.DataFrame:
        import yfinance as yf

        try:
            frame = yf.Ticker(symbol).history(
                start=start.isoformat(), end=end_exclusive.isoformat(), **self.OPTIONS
            )
        except Exception as error:
            raise ProviderError(f"{symbol}: {type(error).__name__}: {error}") from error
        if frame is None or frame.empty:
            raise ProviderError(f"{symbol}: provider returned no bars; no data was fabricated.")
        return frame


class FileProvider:
    """Import provider-shaped CSV/Parquet with an explicit Date/session column.

    Required price/action columns are checked during canonicalization. In
    particular, adjusted close is required; arbitrary OHLC is not assumed adjusted.
    """

    def __init__(self, path: Path):
        self.path = path.resolve()
        self.source_bytes = self.path.read_bytes()

    @property
    def provenance(self) -> dict:
        return {
            "name": "file",
            "filename": self.path.name,
            "source_sha256": sha256(self.source_bytes).hexdigest(),
        }

    def fetch(self, symbol: str, start: date, end_exclusive: date) -> pd.DataFrame:
        from io import BytesIO

        source = BytesIO(self.source_bytes)
        if self.path.suffix.lower() == ".csv":
            frame = pd.read_csv(source)
        elif self.path.suffix.lower() == ".parquet":
            frame = pd.read_parquet(source)
        else:
            raise ProviderError("Import supports .csv and .parquet only.")
        if "symbol" in frame and set(frame["symbol"].dropna()) != {symbol}:
            raise ProviderError("Import must contain exactly the requested symbol.")
        for column in ("Date", "session"):
            if column in frame:
                frame = frame.set_index(column)
                break
        if not isinstance(frame.index, pd.DatetimeIndex):
            if isinstance(frame.index, pd.RangeIndex):
                raise ProviderError("Import needs a Date/session column or a datetime index.")
            frame.index = pd.to_datetime(frame.index, errors="raise")
        return frame
