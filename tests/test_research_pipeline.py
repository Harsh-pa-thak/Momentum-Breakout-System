import json
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from momentum_breakout.config import ResearchConfig
from momentum_breakout.data.snapshots import content_hash
from momentum_breakout.example import build_example_bars
from momentum_breakout.features.core import FEATURE_COLUMNS, build_features
from momentum_breakout.labels.outcomes import build_labels
from momentum_breakout.models.prototype import run_prototype


def example_data():
    bars = pd.DataFrame([asdict(bar) for bar in build_example_bars()])
    bars["session"] = pd.to_datetime(bars["session"])
    bars["symbol"] = "AAPL"
    bars["bar_valid"] = True
    events = pd.DataFrame(
        {
            "event_id": ["example"],
            "symbol": ["AAPL"],
            "signal_session": [pd.Timestamp("2024-12-20")],
        }
    )
    return bars, events


def test_production_label_reconciles_with_the_hand_worked_example():
    bars, events = example_data()
    result = build_labels(bars, events, ResearchConfig(), cutoff=pd.Timestamp("2025-01-07")).iloc[0]
    assert result["status"] == "complete"
    assert result["entry_session"] == pd.Timestamp("2024-12-23")
    assert result["exit_session"] == pd.Timestamp("2025-01-07")
    assert result["net_return"] == pytest.approx(107.9244108 / 103.0721103 - 1)


def test_incomplete_horizon_remains_unresolved_even_if_future_data_exists():
    bars, events = example_data()
    result = build_labels(bars, events, ResearchConfig(), cutoff=pd.Timestamp("2025-01-06")).iloc[0]
    assert result["status"] == "unresolved"
    assert result["reason"] == "horizon_after_cutoff"
    assert pd.isna(result["label"])


def test_missing_middle_bar_does_not_compress_the_label_horizon():
    bars, events = example_data()
    bars = bars.loc[bars["session"] != pd.Timestamp("2025-01-03")]
    result = build_labels(bars, events, ResearchConfig(), cutoff=pd.Timestamp("2025-01-07")).iloc[0]
    assert result["status"] == "unresolved"
    assert result["reason"] == "missing_executable_bar"
    assert pd.isna(result["net_return"])


def test_features_have_17_columns_and_cannot_read_future_bars(synthetic_batch):
    _, config, audit = synthetic_batch
    bars = pd.read_parquet(audit["canonical_path"])
    session = pd.Timestamp("2020-01-02")
    events = pd.DataFrame(
        {"event_id": ["feature-check"], "symbol": ["AAPL"], "signal_session": [session]}
    )
    before = build_features(bars, events, config)
    assert len(FEATURE_COLUMNS) == 17
    assert before.iloc[0]["feature_eligible"]
    bars.loc[bars["session"] > session, ["open", "close", "high", "low", "volume"]] *= 100
    after = build_features(bars, events, config)
    assert_frame_equal(before, after)


def test_feature_windows_reject_missing_sessions(synthetic_batch):
    _, config, audit = synthetic_batch
    bars = pd.read_parquet(audit["canonical_path"])
    bars = bars.loc[~((bars["symbol"] == "AAPL") & (bars["session"] == pd.Timestamp("2019-01-02")))]
    events = pd.DataFrame(
        {"event_id": ["gap"], "symbol": ["AAPL"], "signal_session": [pd.Timestamp("2020-01-02")]}
    )
    with pytest.raises(ValueError, match="missing sessions"):
        build_features(bars, events, config)


def test_offline_prototype_purges_fits_only_training_and_ignores_final_holdout(
    synthetic_batch, tmp_path
):
    batch, config, audit = synthetic_batch
    destination, report = run_prototype(batch, config, tmp_path / "models")
    predictions = pd.read_parquet(destination / "predictions.parquet")
    assert report["holdout_used"] is False
    assert predictions["signal_session"].dt.year.eq(2023).all()
    assert predictions["training_label_end"].lt(pd.Timestamp("2023-01-01")).all()
    assert predictions["probability"].between(0, 1).all()
    features = pd.read_parquet(destination / "features.parquet")
    labels = pd.read_parquet(destination / "labels.parquet")
    joined = features.merge(labels, on="event_id")
    training = joined.loc[
        joined["feature_eligible"]
        & joined["status"].eq("complete")
        & joined["signal_session"].lt(pd.Timestamp("2023-01-01"))
        & joined["exit_session"].lt(pd.Timestamp("2023-01-01"))
    ]
    model = joblib.load(destination / "model.joblib")
    np.testing.assert_allclose(model["scale"].mean_, training[FEATURE_COLUMNS].mean().to_numpy())
    assert features["signal_session"].max() < pd.Timestamp("2024-01-01")
    # Changing the entire proposed final holdout cannot affect these predictions.
    bars = pd.read_parquet(audit["canonical_path"])
    bars.loc[
        bars["session"] >= pd.Timestamp("2024-01-01"), ["open", "high", "low", "close", "volume"]
    ] *= 100
    bars.to_parquet(audit["canonical_path"], index=False)
    audit["canonical_sha256"] = content_hash(Path(audit["canonical_path"]))
    (batch / "audit.json").write_text(json.dumps(audit))
    other, _ = run_prototype(batch, config, tmp_path / "models")
    second = pd.read_parquet(other / "predictions.parquet")
    assert_frame_equal(predictions.drop(columns="model_id"), second.drop(columns="model_id"))


def test_failed_prototype_attempt_is_logged(tmp_path):
    output = tmp_path / "models"
    with pytest.raises(FileNotFoundError):
        run_prototype(tmp_path / "missing-batch", ResearchConfig(), output)
    attempts = [json.loads(line) for line in (output / "attempts.jsonl").read_text().splitlines()]
    assert [attempt["status"] for attempt in attempts] == ["started", "failed"]
