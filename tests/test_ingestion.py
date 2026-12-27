from datetime import date

import exchange_calendars as xcals
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from momentum_breakout.config import DataConfig, ResearchConfig
from momentum_breakout.data.canonical import canonicalize
from momentum_breakout.data.pipeline import ingest
from momentum_breakout.data.providers import FileProvider, ProviderError
from momentum_breakout.data.snapshots import SnapshotStore
from momentum_breakout.signals.breakouts import detect_breakouts


@pytest.fixture
def provider_frame():
    sessions = xcals.get_calendar("XNYS").sessions_in_range("2020-08-03", "2020-10-30")
    frame = pd.DataFrame(
        {
            "Open": 98.0,
            "High": 100.0,
            "Low": 97.0,
            "Close": 99.0,
            "Adj Close": 49.5,
            "Volume": 1000.0,
            "Dividends": 0.0,
            "Stock Splits": 0.0,
        },
        index=sessions,
    )
    frame.index.name = "Date"
    return frame


class FakeProvider:
    provenance = {"name": "synthetic-test", "version": "1"}

    def __init__(self, frame):
        self.frame = frame
        self.calls = 0

    def fetch(self, symbol, start, end_exclusive):
        self.calls += 1
        return self.frame.copy()


@pytest.fixture
def settings():
    return ResearchConfig(
        data=DataConfig(
            universe=("AAPL",),
            download_start=date(2020, 8, 1),
            download_end_exclusive=date(2020, 11, 1),
        )
    )


def snapshot(tmp_path, provider_frame):
    return SnapshotStore(tmp_path).get(
        FakeProvider(provider_frame), "AAPL", date(2020, 8, 1), date(2020, 11, 1)
    )


def test_snapshot_reuse_is_offline_and_refresh_preserves_old_response(tmp_path, provider_frame):
    store, provider = SnapshotStore(tmp_path), FakeProvider(provider_frame)
    args = (provider, "AAPL", date(2020, 8, 1), date(2020, 11, 1))
    first = store.get(*args)
    second = store.get(*args)
    assert provider.calls == 1
    assert first.path == second.path
    third = store.get(*args, refresh=True)
    assert provider.calls == 2
    assert first.path != third.path
    assert (first.path / "response.parquet").exists()
    assert_frame_equal(first.frame, third.frame)


def test_modified_snapshot_is_rejected(tmp_path, provider_frame):
    saved = snapshot(tmp_path, provider_frame)
    with (saved.path / "response.parquet").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        SnapshotStore.read(saved.path)


def test_adjustment_is_applied_once_and_rebuild_is_identical(tmp_path, provider_frame):
    saved = snapshot(tmp_path, provider_frame)
    bars, audit = canonicalize(saved)
    assert audit["status"] == "passed"
    assert bars.loc[0, "open"] == 49
    assert bars.loc[0, "close"] == 49.5
    assert bars.loc[0, "volume"] == 1000
    again, _ = canonicalize(SnapshotStore.read(saved.path))
    assert_frame_equal(bars, again)


def test_holiday_request_boundary_is_not_a_missing_expected_session(tmp_path, provider_frame):
    saved = snapshot(tmp_path, provider_frame)
    _, audit = canonicalize(saved)
    assert audit["status"] == "passed"
    assert "2020-09-07" not in audit["missing_sessions"]


def test_missing_executable_session_is_quarantined_and_not_filled(tmp_path, provider_frame):
    missing_session = provider_frame.index[25]
    saved = snapshot(tmp_path, provider_frame.drop(missing_session))
    bars, audit = canonicalize(saved)
    assert audit["status"] == "quarantined"
    assert audit["missing_sessions"] == [missing_session.date().isoformat()]
    assert missing_session not in set(bars["session"])
    assert not bars.loc[bars["session"] > missing_session, "volume_window_eligible"].iloc[0]


@pytest.mark.parametrize(
    "column,value", [("Low", 200.0), ("Volume", -1), ("Close", 0), ("Stock Splits", -2)]
)
def test_invalid_bars_and_actions_are_quarantined(tmp_path, provider_frame, column, value):
    provider_frame.loc[provider_frame.index[5], column] = value
    _, audit = canonicalize(snapshot(tmp_path, provider_frame))
    assert audit["status"] == "quarantined"
    assert audit["invalid_sessions"] == [provider_frame.index[5].date().isoformat()]


def test_duplicate_sessions_fail_without_erasing_the_snapshot(tmp_path, provider_frame):
    saved = snapshot(tmp_path, pd.concat([provider_frame, provider_frame.iloc[[0]]]))
    with pytest.raises(ValueError, match="Duplicate"):
        canonicalize(saved)
    assert (saved.path / "response.parquet").exists()


def test_split_blackout_uses_only_current_and_past_actions(tmp_path, provider_frame):
    split_at = 30
    provider_frame.loc[provider_frame.index[split_at], "Stock Splits"] = 4
    bars, audit = canonicalize(snapshot(tmp_path, provider_frame))
    assert audit["status"] == "passed"
    assert bars.loc[29, "volume_window_eligible"]
    assert not bars.loc[30:50, "volume_window_eligible"].any()
    assert bars.loc[51, "volume_window_eligible"]


def test_import_keeps_source_bytes_and_uses_same_canonicalization(tmp_path, provider_frame):
    source = tmp_path / "synthetic.csv"
    provider_frame.to_csv(source)
    saved = SnapshotStore(tmp_path / "cache").get(
        FileProvider(source), "AAPL", date(2020, 8, 1), date(2020, 11, 1)
    )
    assert (saved.path / "import_source.bin").read_bytes() == source.read_bytes()
    _, audit = canonicalize(saved)
    assert audit["status"] == "passed"


def test_import_does_not_guess_missing_adjusted_prices(tmp_path, provider_frame):
    source = tmp_path / "unadjusted.csv"
    provider_frame.drop(columns="Adj Close").to_csv(source)
    saved = SnapshotStore(tmp_path / "cache").get(
        FileProvider(source), "AAPL", date(2020, 8, 1), date(2020, 11, 1)
    )
    with pytest.raises(ValueError, match="Adj Close"):
        canonicalize(saved)


def test_failed_download_is_reported_without_fake_bars(tmp_path, settings, provider_frame):
    class FailingProvider(FakeProvider):
        def fetch(self, *args):
            raise ProviderError("test unavailable")

    _, report = ingest(settings, FailingProvider(provider_frame), tmp_path, ["AAPL", "SPY"])
    assert report["status"] == "incomplete"
    assert report["canonical_path"] is None
    assert len(report["results"]) == 2
    assert all(result["status"] == "failed" for result in report["results"])


def test_offline_ingestion_to_real_detector_is_reproducible(tmp_path, settings, provider_frame):
    at = provider_frame.index[25]
    provider_frame.loc[at, ["Close", "Adj Close", "High", "Volume"]] = [102, 51, 103, 1500]
    provider = FakeProvider(provider_frame)
    batch, report = ingest(settings, provider, tmp_path, ["AAPL", "SPY"])
    assert report["status"] == "passed"
    bars = pd.read_parquet(report["canonical_path"])
    events = detect_breakouts(bars, settings)
    assert len(events) == 1
    assert events.iloc[0]["signal_session"] == at
    assert events.iloc[0]["relative_volume"] == 1.5
    assert events.iloc[0]["reference_high"] == 50
    assert events.iloc[0]["symbol"] == "AAPL"
    other_batch, again = ingest(settings, provider, tmp_path, ["AAPL", "SPY"])
    assert provider.calls == 2  # One per symbol; second batch reused both snapshots.
    assert batch != other_batch
    assert_frame_equal(
        pd.read_parquet(report["canonical_path"]), pd.read_parquet(again["canonical_path"])
    )


def test_detector_rejects_a_gap_even_if_eligibility_flags_are_incorrect(
    tmp_path, settings, provider_frame
):
    bars, _ = canonicalize(snapshot(tmp_path, provider_frame))
    with pytest.raises(ValueError, match="missing sessions"):
        detect_breakouts(bars.drop(index=25), settings)


def test_future_prices_do_not_change_earlier_real_detector_events(
    tmp_path, settings, provider_frame
):
    at = provider_frame.index[25]
    provider_frame.loc[at, ["Close", "Adj Close", "High", "Volume"]] = [102, 51, 103, 1500]
    bars, _ = canonicalize(snapshot(tmp_path, provider_frame))
    before = detect_breakouts(bars, settings)
    bars.loc[bars["session"] > at, ["close", "high", "volume"]] = [999999, 999999, 1e12]
    after = detect_breakouts(bars, settings)
    assert_frame_equal(before, after.loc[after["signal_session"] <= at].reset_index(drop=True))
