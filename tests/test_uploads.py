import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from momentum_breakout.dashboard.artifacts import load_saved_run
from momentum_breakout.dashboard.replay import replay_payload
from momentum_breakout.dashboard.verification import verify_run
from momentum_breakout.data.canonical import REQUIRED
from momentum_breakout.data.uploads import score_uploads, validate_uploads
from momentum_breakout.models.prototype import run_prototype


@pytest.fixture
def upload_case(synthetic_batch, tmp_path):
    batch, config, audit = synthetic_batch
    from momentum_breakout.signals.breakouts import detect_breakouts

    events = detect_breakouts(pd.read_parquet(audit["canonical_path"]), config)
    events.to_parquet(batch / "events.parquet", index=False)
    events.to_csv(batch / "events.csv", index=False)
    model, _ = run_prototype(batch, config, tmp_path / "artifacts/prototypes")
    files = {}
    for record in audit["results"]:
        raw = pd.read_parquet(Path(record["snapshot_path"]) / "response.parquet")
        raw.index.name = "Date"
        files[record["symbol"]] = raw.to_csv().encode()
    mapping = {key: key for key in ("Date", *REQUIRED)}
    return tmp_path, model, files, mapping


def test_combined_csv_scoring_roundtrip_and_no_refitting(upload_case, monkeypatch):
    root, model, files, mapping = upload_case
    batch, audit = validate_uploads(
        root,
        model,
        files,
        mapping,
        pd.Timestamp("2015-01-01").date(),
        pd.Timestamp("2025-12-31").date(),
        "Synthetic CSV test",
    )
    assert audit["status"] == "passed"
    from sklearn.pipeline import Pipeline

    def forbidden(*args, **kwargs):
        raise AssertionError("Scoring must not fit")

    monkeypatch.setattr(Pipeline, "fit", forbidden)
    path = score_uploads(
        root, model, batch, pd.Timestamp("2023-01-01").date(), pd.Timestamp("2023-12-31").date()
    )
    run = load_saved_run(root, path)
    report = verify_run(run)
    assert report["status"] == "passed", report
    assert (
        run.manifest["model_sha256"]
        == json.loads((model / "report.json").read_text())["model_sha256"]
    )
    assert len(run.predictions) > 0
    for row in run.predictions.itertuples(index=False):
        payload = replay_payload(run, row.event_id)
        assert payload["chart"]["session"].max() <= row.signal_session
        assert payload["outcome"] is None
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app/dashboard.py"), default_timeout=45
    )
    monkeypatch.setenv("MOMENTUM_PROJECT_ROOT", str(root))
    app.session_state["selected-run"] = path
    app.run()
    assert not app.exception
    assert app.title[0].value == "Your uploaded experiment"
    for page in ["Predictions", "Market explorer", "Breakout replay", "Data quality", "Portfolios"]:
        app.radio(key="navigation").set_value(page).run()
        assert not app.exception, (page, app.exception)
    app.button(key="build-portfolios").click().run()
    assert not app.exception
    assert app.success
    from momentum_breakout.portfolio.artifacts import available_portfolios, load_portfolio

    portfolio_report, portfolios = load_portfolio(run, available_portfolios(run)[0])
    assert portfolio_report["eligible_events"] == len(run.predictions)
    assert portfolio_report["source_run"] == str(path.resolve())
    assert portfolios["all_breakouts"].daily.session.max() < pd.Timestamp("2024-01-01")
    app.radio(key="navigation").set_value("Research Results").run()
    assert not app.exception
    assert any("frozen-model" in message.value for message in app.info)
    app.button(key="research-source").click().run()
    assert not app.exception
    assert app.selectbox(key="selected-run").value == model


def test_validation_blocks_missing_sessions(upload_case):
    root, model, files, mapping = upload_case
    frame = pd.read_csv(__import__("io").BytesIO(files["AAPL"])).drop(index=30)
    files["AAPL"] = frame.to_csv(index=False).encode()
    batch, audit = validate_uploads(
        root,
        model,
        files,
        mapping,
        pd.Timestamp("2015-01-01").date(),
        pd.Timestamp("2025-12-31").date(),
        "test",
    )
    assert audit["status"] == "incomplete"
    with pytest.raises(ValueError, match="validation"):
        score_uploads(
            root, model, batch, pd.Timestamp("2023-01-01").date(), pd.Timestamp("2023-12-31").date()
        )


def test_missing_benchmark_and_training_or_holdout_scoring_rejected(upload_case):
    root, model, files, mapping = upload_case
    with pytest.raises(ValueError, match="benchmark"):
        validate_uploads(
            root,
            model,
            {"AAPL": files["AAPL"]},
            mapping,
            pd.Timestamp("2015-01-01").date(),
            pd.Timestamp("2025-12-31").date(),
            "test",
        )
    batch, _ = validate_uploads(
        root,
        model,
        files,
        mapping,
        pd.Timestamp("2015-01-01").date(),
        pd.Timestamp("2025-12-31").date(),
        "test",
    )
    for start, end in [("2022-01-01", "2022-12-31"), ("2024-01-01", "2024-12-31")]:
        with pytest.raises(ValueError):
            score_uploads(root, model, batch, pd.Timestamp(start).date(), pd.Timestamp(end).date())


def test_future_scoring_dates_and_censoring(upload_case):
    root, model, files, mapping = upload_case
    import exchange_calendars as xcals

    dates = xcals.get_calendar("XNYS").sessions_in_range("2025-01-02", "2026-12-24")
    # Reuse price patterns on a different valid exchange calendar, not timestamp-shifted weekdays.
    for symbol, raw in files.items():
        frame = pd.read_csv(__import__("io").BytesIO(raw)).iloc[: len(dates)].copy()
        frame["Date"] = dates.strftime("%Y-%m-%d")
        files[symbol] = frame.to_csv(index=False).encode()
    batch, audit = validate_uploads(
        root,
        model,
        files,
        mapping,
        pd.Timestamp("2025-01-01").date(),
        pd.Timestamp("2026-12-24").date(),
        "test",
    )
    assert audit["status"] == "passed"
    path = score_uploads(
        root, model, batch, pd.Timestamp("2026-01-01").date(), pd.Timestamp("2026-12-24").date()
    )
    run = load_saved_run(root, path)
    assert len(run.predictions) > 0
    assert run.predictions["signal_session"].dt.year.eq(2026).all()
    assert verify_run(run)["status"] == "passed"
    case = run.predictions.iloc[-1]
    assert replay_payload(run, case["event_id"], reveal=True)["chart"][
        "session"
    ].max() <= pd.Timestamp("2026-12-24")


def test_upload_wizard_validate_score_and_open(upload_case, monkeypatch):
    root, model, files, _ = upload_case

    class Upload:
        def __init__(self, symbol):
            self.name = f"{symbol}.csv"
            self.symbol = symbol

        def getvalue(self):
            return files[self.symbol]

    import streamlit as st

    monkeypatch.setattr(
        st,
        "file_uploader",
        lambda label, **kwargs: (
            [Upload("AAPL"), Upload("MSFT")]
            if kwargs.get("accept_multiple_files")
            else Upload("SPY")
        ),
    )
    monkeypatch.setenv("MOMENTUM_PROJECT_ROOT", str(root))
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app/dashboard.py"), default_timeout=45
    )
    app.session_state["navigation"] = "Upload CSVs"
    app.run()
    assert not app.exception
    app.checkbox(key="upload-convention").check().run()
    app.button(key="validate-upload").click().run()
    assert not app.exception
    assert not app.error, [item.value for item in app.error]
    app.button(key="score-upload").click().run()
    assert not app.exception
    assert not app.error, [item.value for item in app.error]
    end_key = next(item.key for item in app.date_input if item.key.startswith("score-end-"))
    previous_end = app.date_input(key=end_key).value
    app.date_input(key=end_key).set_value(
        pd.Timestamp(previous_end).date() - pd.Timedelta(days=1)
    ).run()
    assert not any(item.key == "open-upload" for item in app.button)
    app.date_input(key=end_key).set_value(previous_end).run()
    app.button(key="open-upload").click().run()
    assert not app.exception
    assert app.title[0].value == "Your uploaded experiment"


def test_short_history_saves_empty_scores_without_crashing(upload_case):
    root, model, files, mapping = upload_case
    batch, audit = validate_uploads(
        root,
        model,
        files,
        mapping,
        pd.Timestamp("2023-01-01").date(),
        pd.Timestamp("2023-06-30").date(),
        "short test",
    )
    assert audit["status"] == "passed"
    path = score_uploads(
        root, model, batch, pd.Timestamp("2023-01-01").date(), pd.Timestamp("2023-06-30").date()
    )
    run = load_saved_run(root, path)
    assert run.predictions.empty
    assert verify_run(run)["status"] == "passed"
