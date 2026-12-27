from datetime import date

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import pytest

from momentum_breakout.config import DataConfig, ResearchConfig
from momentum_breakout.data.pipeline import ingest


@pytest.fixture
def synthetic_batch(tmp_path):
    dates = xcals.get_calendar("XNYS").sessions_in_range("2015-01-02", "2025-12-31")
    index = np.arange(len(dates))
    phase = index % 40
    close = 100 + phase * 0.1
    close[phase == 21] = 110
    # Known alternating ten-session outcomes; tests never assert model skill.
    close[phase == 31] = np.where((index[phase == 31] // 40) % 2 == 0, 112, 90)
    open_ = np.r_[close[0], close[:-1]]
    raw = pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(open_, close) + 0.3,
            "Low": np.minimum(open_, close) - 0.3,
            "Close": close,
            "Adj Close": close,
            "Volume": np.where(phase == 21, 2000.0, 1000.0),
            "Dividends": 0.0,
            "Stock Splits": 0.0,
        },
        index=dates,
    )

    class SyntheticProvider:
        provenance = {"name": "synthetic-research-fixture", "version": "1"}

        def fetch(self, *args):
            return raw.copy()

    config = ResearchConfig(
        data=DataConfig(
            universe=("AAPL", "MSFT"),
            download_start=date(2015, 1, 1),
            download_end_exclusive=date(2026, 1, 1),
        )
    )
    batch, audit = ingest(config, SyntheticProvider(), tmp_path / "data", ["AAPL", "MSFT", "SPY"])
    assert audit["status"] == "passed"
    return batch, config, audit
