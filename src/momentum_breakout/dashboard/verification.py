"""Independent NumPy/reference checks of saved data and financial formulas.

This deliberately does not call the production detector, feature builder, label
builder, or model prediction methods. It verifies internal consistency, not an
independent vendor's ground truth or the strategy's predictive usefulness.
"""

import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from momentum_breakout.dashboard.artifacts import SavedRun, local_path
from momentum_breakout.data.snapshots import SnapshotStore, content_hash
from momentum_breakout.features.core import FEATURE_COLUMNS


def reference_features(
    stock: pd.DataFrame, benchmark: pd.DataFrame, session: pd.Timestamp, lookback: int = 20
) -> np.ndarray:
    i = stock.index.get_loc(session)
    j = benchmark.index.get_loc(session)
    c, h, lo, v = (stock[key].to_numpy(dtype=float) for key in ("close", "high", "low", "volume"))
    m = benchmark["close"].to_numpy(dtype=float)
    previous_high = np.max(h[i - lookback : i])
    previous_volume = np.mean(v[i - lookback : i])
    tr = [
        max(h[k] - lo[k], abs(h[k] - c[k - 1]), abs(lo[k] - c[k - 1])) for k in range(i - 13, i + 1)
    ]
    market_return = m[j] / m[j - 20] - 1
    range_ = h[i] - lo[i]
    return np.array(
        [
            c[i] / c[i - 5] - 1,
            c[i] / c[i - 20] - 1,
            c[i] / c[i - 60] - 1,
            c[i] / np.mean(c[i - 19 : i + 1]) - 1,
            c[i] / np.mean(c[i - 49 : i + 1]) - 1,
            np.mean(c[i - 19 : i + 1]) / np.mean(c[i - 29 : i - 9]) - 1,
            c[i] / previous_high - 1,
            (previous_high - np.min(lo[i - lookback : i])) / c[i - 1],
            v[i] / previous_volume,
            np.mean(v[i - 4 : i + 1]) / previous_volume,
            np.std(c[i - 19 : i + 1] / c[i - 20 : i] - 1, ddof=1),
            np.mean(tr) / c[i],
            stock["open"].iloc[i] / c[i - 1] - 1,
            (c[i] - lo[i]) / range_ if range_ else 0.5,
            market_return,
            np.std(m[j - 19 : j + 1] / m[j - 20 : j] - 1, ddof=1),
            c[i] / c[i - 20] - 1 - market_return,
        ]
    )


def _average_precision(y: np.ndarray, probability: np.ndarray) -> float:
    order = np.argsort(-probability, kind="stable")
    targets, scores = y[order], probability[order]
    endings = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    true_positives = np.cumsum(targets)[endings]
    recall = true_positives / targets.sum()
    precision = true_positives / (endings + 1)
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def verify_run(run: SavedRun) -> dict:
    checks = []
    groups = {
        symbol: frame.sort_values("session").set_index("session")
        for symbol, frame in run.bars.groupby("symbol")
    }
    benchmark = groups[run.config.data.benchmark]
    lookback = run.config.signal.lookback_sessions
    cutoff = pd.Timestamp("2023-12-31")
    calendar = xcals.get_calendar(
        "XNYS",
        start=run.bars["session"].min() - pd.Timedelta(days=7),
        end=run.bars["session"].max() + pd.Timedelta(days=45),
    )
    sessions = calendar.sessions

    def check(name, function):
        try:
            detail = function()
            checks.append({"check": name, "status": "passed", "detail": detail})
        except (AssertionError, ValueError, KeyError, OSError, IndexError) as error:
            checks.append(
                {"check": name, "status": "failed", "detail": str(error) or "Values differ."}
            )

    def data_check():
        assert not run.bars.duplicated(["symbol", "session"]).any(), "Duplicate canonical keys."
        assert set(groups) == set(run.audit["passed_symbols"]), (
            "Symbol coverage differs from audit."
        )
        config_text = (run.batch / "config.json").read_text().strip()
        assert sha256(config_text.encode()).hexdigest() == run.audit["config_sha256"], (
            "Config content hash mismatch."
        )
        for record in run.audit["results"]:
            stock = groups[record["symbol"]]
            source = SnapshotStore.read(local_path(run.root, record["snapshot_path"]))
            raw = source.frame.copy()
            raw.index = pd.DatetimeIndex([pd.Timestamp(value.date()) for value in raw.index])
            np.testing.assert_array_equal(
                stock.index.as_unit("ns").to_numpy(), raw.index.as_unit("ns").to_numpy()
            )
            expected = calendar.sessions_in_range(
                source.metadata["request"]["start"],
                pd.Timestamp(source.metadata["request"]["end_exclusive"]) - pd.Timedelta(days=1),
            )
            assert stock.index.as_unit("ns").equals(expected.as_unit("ns")), (
                f"{record['symbol']}: missing/extra exchange sessions."
            )
            factor = raw["Adj Close"].to_numpy() / raw["Close"].to_numpy()
            for source_name, name in (
                ("Open", "open"),
                ("High", "high"),
                ("Low", "low"),
                ("Close", "close"),
            ):
                np.testing.assert_allclose(
                    stock[name], raw[source_name].to_numpy() * factor, rtol=1e-11, atol=1e-11
                )
            np.testing.assert_allclose(stock["volume"], raw["Volume"])
            np.testing.assert_allclose(stock["dividends"], raw["Dividends"])
            np.testing.assert_allclose(stock["stock_splits"], raw["Stock Splits"])
            np.testing.assert_allclose(stock["adjustment_factor"], factor)
            assert np.isfinite(stock[["open", "high", "low", "close", "volume"]]).all().all()
            assert (stock[["open", "high", "low", "close"]] > 0).all().all()
            assert (stock[["volume", "dividends", "stock_splits"]] >= 0).all().all()
            assert stock["bar_valid"].all()
            assert (stock[["open", "close", "low"]].max(axis=1) <= stock["high"]).all()
            assert (stock[["open", "close", "high"]].min(axis=1) >= stock["low"]).all()
            splits = raw["Stock Splits"].to_numpy()
            expected_mask = [
                i >= lookback and not np.any(splits[i - lookback : i + 1] > 0)
                for i in range(len(stock))
            ]
            np.testing.assert_array_equal(stock["volume_window_eligible"], expected_mask)
            assert (
                content_hash(local_path(run.root, record["canonical_path"]))
                == record["canonical_sha256"]
            )
            pd.testing.assert_frame_equal(
                stock.reset_index(), pd.read_parquet(local_path(run.root, record["canonical_path"]))
            )
        return (
            f"{len(run.bars):,} bars; {len(groups)} snapshots; adjustments, sessions, "
            "OHLC, volume, and split masks reconciled."
        )

    check("Provider → canonical reconciliation", data_check)

    def detector_check():
        expected = {}
        for symbol, stock in groups.items():
            if symbol == run.config.data.benchmark:
                continue
            highs, closes, volumes, splits = (
                stock[column].to_numpy() for column in ("high", "close", "volume", "stock_splits")
            )
            for i in range(lookback, len(stock)):
                reference = float(np.max(highs[i - lookback : i]))
                denominator = float(np.mean(volumes[i - lookback : i]))
                split_free = not np.any(splits[i - lookback : i + 1] > 0)
                if (
                    split_free
                    and denominator > 0
                    and closes[i] > reference
                    and volumes[i] / denominator >= run.config.signal.minimum_relative_volume
                ):
                    expected[(symbol, stock.index[i])] = (
                        reference,
                        volumes[i] / denominator,
                    )
        actual = {
            (row.symbol, row.signal_session): row for row in run.events.itertuples(index=False)
        }
        assert len(actual) == len(run.events) and actual.keys() == expected.keys(), (
            "Missing, duplicate, or extra detected rule hits."
        )
        for key, (reference, relative_volume) in expected.items():
            np.testing.assert_allclose(
                [actual[key].reference_high, actual[key].relative_volume],
                [reference, relative_volume],
                rtol=1e-11,
            )
            assert actual[key].snapshot_id == groups[key[0]].loc[key[1], "snapshot_id"]
        csv = pd.read_csv(
            run.batch / "events.csv", parse_dates=["signal_session"], dtype={"signal_version": str}
        )
        pd.testing.assert_frame_equal(
            csv, run.events, check_dtype=False, check_exact=False, rtol=1e-11
        )
        return (
            f"All {len(actual):,} hits independently reconstructed; "
            "no current-bar high/volume in reference windows."
        )

    check("Breakout formulas and complete event set", detector_check)

    if run.manifest.get("kind") == "own_data_scoring":
        check(
            "Uploaded features, frozen scoring, and outcome timing",
            lambda: verify_uploaded_details(run, groups, benchmark, sessions),
        )
        return {
            "status": "passed" if all(item["status"] == "passed" for item in checks) else "failed",
            "verified_at_utc": datetime.now(UTC).isoformat(),
            "run": str(run.path),
            "batch": str(run.batch),
            "data_sha256": run.manifest["data_sha256"],
            "checks": checks,
            "scope": (
                "User-provided data; internal consistency only. "
                "No new training or trading-performance claim."
            ),
        }

    def feature_check():
        expected_ids = set(
            run.events.loc[run.events["signal_session"].between("2016-01-01", cutoff), "event_id"]
        )
        assert set(run.features["event_id"]) == expected_ids
        for row in run.features.itertuples(index=False):
            stock = groups[row.symbol]
            expected = reference_features(stock, benchmark, row.signal_session, lookback)
            np.testing.assert_allclose(
                [getattr(row, feature) for feature in FEATURE_COLUMNS],
                expected,
                rtol=1e-9,
                atol=1e-11,
            )
            eligible = (
                stock.index.get_loc(row.signal_session) >= run.config.data.warmup_sessions
                and stock.loc[row.signal_session, "volume_window_eligible"]
                and np.isfinite(expected).all()
            )
            assert bool(row.feature_eligible) == bool(eligible)
        return (
            f"{len(run.features):,} events × 17 formulas independently checked "
            "with explicit NumPy slices."
        )

    check("All 17 feature formulas and warm-up eligibility", feature_check)

    def label_check():
        events = run.events.set_index("event_id")
        assert set(run.labels["event_id"]) == set(run.features["event_id"])
        slip, fee = (
            run.config.execution.slippage_bps_per_side / 10000,
            run.config.execution.fee_bps_per_side / 10000,
        )
        for row in run.labels.itertuples(index=False):
            event = events.loc[row.event_id]
            location = sessions.get_loc(event["signal_session"])
            entry, exit_ = (
                sessions[location + 1],
                sessions[location + run.config.execution.holding_sessions],
            )
            assert row.entry_session == entry and row.exit_session == exit_
            if exit_ > cutoff:
                assert row.status == "unresolved" and pd.isna(row.label) and pd.isna(row.net_return)
            else:
                stock = groups[event["symbol"]]
                gross = stock.loc[exit_, "close"] / stock.loc[entry, "open"] - 1
                net = (
                    stock.loc[exit_, "close"]
                    * (1 - slip)
                    * (1 - fee)
                    / (stock.loc[entry, "open"] * (1 + slip) * (1 + fee))
                    - 1
                )
                assert row.status == "complete" and row.label == int(net > 0)
                np.testing.assert_allclose(
                    [row.gross_return, row.net_return], [gross, net], atol=1e-12
                )
        return (
            f"{len(run.labels):,} horizons, entry/exit sessions, costs, labels, and censored "
            "outcomes checked; no 2024–2025 returns read."
        )

    check("Labels, execution timing, fees, and censoring", label_check)

    def prediction_check():
        data = run.features.merge(run.labels, on="event_id", validate="one_to_one")
        train = data.loc[
            data["feature_eligible"]
            & data["status"].eq("complete")
            & data["signal_session"].lt("2023-01-01")
            & data["exit_session"].lt("2023-01-01")
        ]
        score = data.loc[
            data["feature_eligible"] & data["signal_session"].ge("2023-01-01")
        ].set_index("event_id")
        predictions = run.predictions.set_index("event_id")
        assert predictions.index.is_unique and set(predictions.index) == set(score.index)
        assert predictions["signal_session"].dt.year.eq(2023).all()
        assert predictions["training_label_end"].eq(train["exit_session"].max()).all()
        assert train["exit_session"].max() < pd.Timestamp("2023-01-01")
        scaler, model = run.model["scale"], run.model["logistic"]
        assert list(scaler.feature_names_in_) == FEATURE_COLUMNS
        coefficients = pd.read_csv(run.path / "coefficients.csv")
        assert coefficients["feature"].tolist() == FEATURE_COLUMNS
        np.testing.assert_allclose(
            coefficients["standardized_coefficient"], model.coef_[0], atol=1e-12
        )
        x = train[FEATURE_COLUMNS].to_numpy()
        np.testing.assert_allclose(scaler.mean_, np.mean(x, axis=0), rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(scaler.var_, np.var(x, axis=0), rtol=1e-8, atol=1e-12)
        assert scaler.n_samples_seen_ == len(train) == run.manifest["training_events"]
        for key in (
            "symbol",
            "signal_session",
            "status",
            "reason",
            "exit_session",
            "net_return",
            "label",
        ):
            pd.testing.assert_series_equal(
                predictions[key],
                score.loc[predictions.index, key],
                check_names=False,
                check_dtype=False,
            )
        standardized = (
            score.loc[predictions.index, FEATURE_COLUMNS].to_numpy() - scaler.mean_
        ) / scaler.scale_
        margin = standardized @ model.coef_[0] + model.intercept_[0]
        probability = 1 / (1 + np.exp(-margin))
        np.testing.assert_allclose(predictions["raw_margin"], margin, atol=1e-11)
        np.testing.assert_allclose(predictions["probability"], probability, atol=1e-12)
        assert predictions["model_id"].eq(run.manifest["model_id"]).all()
        assert predictions["calibrator_id"].eq("none").all()
        complete = predictions["status"].eq("complete")
        p, y = (
            probability[complete.to_numpy()],
            predictions.loc[complete, "label"].to_numpy(dtype=float),
        )
        prevalence = train["label"].mean()
        np.testing.assert_allclose(predictions["constant_probability"], prevalence)
        np.testing.assert_allclose(
            [
                run.manifest["average_precision"],
                run.manifest["brier_score"],
                run.manifest["constant_brier_score"],
                run.manifest["evaluation_prevalence"],
            ],
            [
                _average_precision(y, p),
                np.mean((p - y) ** 2),
                np.mean((prevalence - y) ** 2),
                np.mean(y),
            ],
            atol=1e-12,
        )
        csv = pd.read_csv(
            run.path / "predictions.csv",
            parse_dates=["signal_session", "exit_session", "training_label_end"],
            dtype={"feature_version": str},
        )
        pd.testing.assert_frame_equal(
            csv, run.predictions, check_dtype=False, check_exact=False, rtol=1e-11
        )
        return (
            f"{len(train):,} training events and {len(predictions)} probabilities; "
            "scaling, purging, logits, CSVs, and metrics reconciled."
        )

    check("Saved model, probabilities, temporal split, and metrics", prediction_check)
    return {
        "status": "passed" if all(item["status"] == "passed" for item in checks) else "failed",
        "verified_at_utc": datetime.now(UTC).isoformat(),
        "run": str(run.path),
        "batch": str(run.batch),
        "data_sha256": run.manifest["data_sha256"],
        "checks": checks,
        "scope": (
            "Internal consistency and formulas, not independent-vendor certification "
            "or evidence of a trading edge."
        ),
    }


def write_verification(report: dict, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")


def verify_uploaded_details(run, groups, benchmark, sessions):
    """Independently verify arbitrary-date frozen scoring, without fitting anything."""
    from momentum_breakout.dashboard.artifacts import load_saved_run

    manifest = run.manifest
    source = load_saved_run(run.root, local_path(run.root, manifest["source_model_run"]))
    assert manifest["model_sha256"] == source.manifest["model_sha256"]
    assert manifest["model_id"] == source.manifest["model_id"]
    assert (
        run.config.signal == source.config.signal
        and run.config.execution == source.config.execution
    )
    assert set(run.features["event_id"]) == set(run.events["event_id"])
    for row in run.features.itertuples(index=False):
        stock = groups[row.symbol]
        i = stock.index.get_loc(row.signal_session)
        eligible = False
        if i >= 60:
            expected = reference_features(
                stock, benchmark, row.signal_session, run.config.signal.lookback_sessions
            )
            np.testing.assert_allclose(
                [getattr(row, key) for key in FEATURE_COLUMNS],
                expected,
                rtol=1e-9,
                atol=1e-11,
                equal_nan=True,
            )
            eligible = (
                i >= run.config.data.warmup_sessions
                and stock.loc[row.signal_session, "volume_window_eligible"]
                and np.isfinite(expected).all()
            )
        assert bool(row.feature_eligible) == bool(eligible)
    selected = run.features.loc[
        run.features["feature_eligible"]
        & run.features["signal_session"].between(manifest["scoring_start"], manifest["scoring_end"])
    ].set_index("event_id")
    predictions = run.predictions.set_index("event_id")
    labels = run.labels.set_index("event_id")
    assert predictions.index.is_unique and set(predictions.index) == set(selected.index) == set(
        labels.index
    )
    if len(predictions):
        assert (
            predictions["signal_session"]
            .gt(pd.Timestamp(source.manifest["training_label_end"]))
            .all()
        )
        assert not predictions["signal_session"].between("2024-01-01", "2025-12-31").any()
        x = selected.loc[predictions.index, FEATURE_COLUMNS].to_numpy()
        scaler, model = source.model["scale"], source.model["logistic"]
        margin = ((x - scaler.mean_) / scaler.scale_) @ model.coef_[0] + model.intercept_[0]
        np.testing.assert_allclose(predictions["raw_margin"], margin, atol=1e-11)
        np.testing.assert_allclose(
            predictions["probability"], 1 / (1 + np.exp(-margin)), atol=1e-12
        )
        assert (
            predictions["training_label_end"]
            .eq(pd.Timestamp(source.manifest["training_label_end"]))
            .all()
        )
        assert predictions["model_id"].eq(source.manifest["model_id"]).all()
    events = run.events.set_index("event_id")
    cutoff = pd.Timestamp(manifest["outcome_cutoff"])
    slip, fee = (
        run.config.execution.slippage_bps_per_side / 10000,
        run.config.execution.fee_bps_per_side / 10000,
    )
    for key, label in labels.iterrows():
        event = events.loc[key]
        i = sessions.get_loc(event["signal_session"])
        entry, exit_ = sessions[i + 1], sessions[i + run.config.execution.holding_sessions]
        assert label["entry_session"] == entry and label["exit_session"] == exit_
        if exit_ > cutoff:
            assert (
                label["status"] == "unresolved"
                and pd.isna(label["label"])
                and pd.isna(label["net_return"])
            )
        else:
            stock = groups[event["symbol"]]
            net = (
                stock.loc[exit_, "close"]
                * (1 - slip)
                * (1 - fee)
                / (stock.loc[entry, "open"] * (1 + slip) * (1 + fee))
                - 1
            )
            assert label["status"] == "complete" and label["label"] == int(net > 0)
            np.testing.assert_allclose(label["net_return"], net, atol=1e-12)
        for field in ("status", "label", "net_return", "exit_session"):
            left, right = predictions.loc[key, field], label[field]
            assert (pd.isna(left) and pd.isna(right)) or left == right
    return (
        f"All features, {len(predictions)} frozen-model scores, dates, and outcomes "
        "reconciled; source model unchanged."
    )
