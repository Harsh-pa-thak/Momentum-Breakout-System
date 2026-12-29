import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from streamlit.testing.v1 import AppTest

from momentum_breakout.dashboard.artifacts import load_saved_run, local_path
from momentum_breakout.dashboard.replay import replay_payload
from momentum_breakout.dashboard.verification import verify_run
from momentum_breakout.models.prototype import run_prototype
from momentum_breakout.signals.breakouts import detect_breakouts

APP = Path(__file__).resolve().parents[1] / "app/dashboard.py"


def test_old_absolute_data_paths_resolve_after_moving_the_workspace(tmp_path):
    root = tmp_path / "Momentum Breakout System"
    bars = root / "data/own_data/bars.parquet"
    bars.parent.mkdir(parents=True)
    bars.write_bytes(b"retained data")
    old = Path("/previous/location/Momentum Breakout System/data/own_data/bars.parquet")
    assert local_path(root, str(old)) == bars
    assert local_path(root, "data/own_data/bars.parquet") == bars
    unrelated = "/unrelated/project/data/own_data/bars.parquet"
    assert local_path(root, unrelated) == Path(unrelated)


@pytest.fixture
def saved_run(synthetic_batch, tmp_path):
    batch, config, audit = synthetic_batch
    events = detect_breakouts(pd.read_parquet(audit["canonical_path"]), config)
    events.to_parquet(batch / "events.parquet", index=False)
    events.to_csv(batch / "events.csv", index=False)
    path, _ = run_prototype(batch, config, tmp_path / "artifacts/prototypes")
    return load_saved_run(tmp_path, path)


def test_independent_audit_accepts_consistent_synthetic_run(saved_run):
    report = verify_run(saved_run)
    assert report["status"] == "passed", report["checks"]
    assert len(report["checks"]) == 5


@pytest.mark.parametrize("artifact", ["features", "labels", "predictions"])
def test_independent_audit_detects_altered_financial_values(saved_run, artifact):
    modified = getattr(saved_run, artifact).copy()
    field = {"features": "return_5", "labels": "net_return", "predictions": "probability"}[artifact]
    modified.loc[modified[field].first_valid_index(), field] += 0.1
    report = verify_run(replace(saved_run, **{artifact: modified}))
    assert report["status"] == "failed"
    assert any(check["status"] == "failed" for check in report["checks"])


def test_replay_payloads_hide_future_prices_and_outcomes_and_reconcile_contributions(saved_run):
    forbidden = {
        "label",
        "net_return",
        "exit_session",
        "entry_open",
        "exit_close",
        "status",
        "reason",
    }
    for prediction in saved_run.predictions.itertuples(index=False):
        before = replay_payload(saved_run, prediction.event_id)
        assert before["outcome"] is None
        assert before["chart"]["session"].max() <= prediction.signal_session
        assert not forbidden.intersection(before["prediction"])
        assert not forbidden.intersection(before["candidates"].columns)
        margin = (
            before["intercept_log_odds"] + before["contributions"]["contribution_log_odds"].sum()
        )
        assert margin == pytest.approx(prediction.raw_margin)
        assert 1 / (1 + np.exp(-margin)) == pytest.approx(prediction.probability)
        after = replay_payload(saved_run, prediction.event_id, reveal=True)
        assert after["chart"]["session"].max() <= min(
            prediction.exit_session, pd.Timestamp("2023-12-31")
        )
        if prediction.status == "complete":
            assert after["outcome"]["net_return"] == pytest.approx(prediction.net_return)


def test_future_bar_changes_cannot_change_unrevealed_replay(saved_run):
    prediction = saved_run.predictions.iloc[0]
    before = replay_payload(saved_run, prediction["event_id"])
    changed = saved_run.bars.copy()
    changed.loc[
        changed["session"] > prediction["signal_session"],
        ["open", "high", "low", "close", "volume"],
    ] *= 100
    after = replay_payload(replace(saved_run, bars=changed), prediction["event_id"])
    assert_frame_equal(before["chart"], after["chart"])
    assert_frame_equal(before["prior_window"], after["prior_window"])
    assert before["prediction"] == after["prediction"]


def test_dashboard_views_and_reveal_reset_use_synthetic_artifacts(saved_run, monkeypatch):
    monkeypatch.setenv("MOMENTUM_PROJECT_ROOT", str(saved_run.root))
    at = AppTest.from_file(str(APP), default_timeout=45).run()
    assert not at.exception
    for page in [
        "Market explorer",
        "Predictions",
        "Data quality",
        "Learn the method",
        "Breakout replay",
    ]:
        at.radio(key="navigation").set_value(page).run()
        assert not at.exception, (page, at.exception)
    chart = json.loads(at.get("plotly_chart")[0].proto.spec)
    signal = pd.Timestamp(at.selectbox(key="replay-date").value)
    assert max(pd.to_datetime(chart["data"][0]["x"])) <= signal
    assert all(
        not {"label", "net_return", "entry_open", "exit_close"}.intersection(frame.value.columns)
        for frame in at.dataframe
    )
    at.checkbox(key="reveal_future").check().run()
    assert not at.exception
    dates = sorted(saved_run.predictions["signal_session"].unique())
    at.selectbox(key="replay-date").set_value(dates[1]).run()
    assert not at.exception
    assert at.checkbox(key="reveal_future").value is False
    chart = json.loads(at.get("plotly_chart")[0].proto.spec)
    assert max(pd.to_datetime(chart["data"][0]["x"])) <= pd.Timestamp(dates[1])
    at.radio(key="navigation").set_value("Predictions").run()
    at.checkbox(key="prediction-outcomes").check().run()
    assert not at.exception
    assert len(at.get("plotly_chart")) == 1


def test_dashboard_handles_missing_artifacts_without_a_traceback(tmp_path, monkeypatch):
    monkeypatch.setenv("MOMENTUM_PROJECT_ROOT", str(tmp_path))
    at = AppTest.from_file(str(APP), default_timeout=15).run()
    assert not at.exception
    assert any("No supported saved prediction run" in error.value for error in at.error)


def test_portfolio_dashboard_build_cli_roundtrip_and_tamper_protection(saved_run, monkeypatch):
    from typer.testing import CliRunner

    from momentum_breakout.cli import app
    from momentum_breakout.portfolio.artifacts import available_portfolios, load_portfolio

    monkeypatch.setenv("MOMENTUM_PROJECT_ROOT", str(saved_run.root))
    at = AppTest.from_file(str(APP), default_timeout=45).run()
    at.radio(key="navigation").set_value("Portfolios").run()
    assert not at.exception
    assert any("Run the simulation" in message.value for message in at.info)
    at.button(key="build-portfolios").click().run()
    assert not at.exception
    assert at.success
    paths = available_portfolios(saved_run)
    assert len(paths) == 1
    report, results = load_portfolio(saved_run, paths[0])
    assert report["eligible_events"] == len(saved_run.predictions)
    assert all(
        result.daily.session.max() < pd.Timestamp("2024-01-01") for result in results.values()
    )
    assert len(at.get("plotly_chart")) >= 4
    at.selectbox(key="portfolio-strategy").set_value("relative_volume").run()
    assert not at.exception
    monkeypatch.chdir(saved_run.root)
    command = CliRunner().invoke(app, ["backtest", "--run", str(saved_run.path)])
    assert command.exit_code == 0, command.output
    assert "Verified portfolio artifacts" in command.output
    assert len(available_portfolios(saved_run)) == 2
    file = paths[0] / "all_breakouts_daily.csv"
    file.write_text(file.read_text() + "tampered\n")
    with pytest.raises(ValueError, match="content hash mismatch"):
        load_portfolio(saved_run, paths[0])


def test_research_audit_cli_evaluation_dashboard_and_saved_integrity(
    saved_run, monkeypatch, tmp_path
):
    from sklearn.pipeline import Pipeline
    from typer.testing import CliRunner

    from momentum_breakout.cli import app
    from momentum_breakout.evaluation.artifacts import available_evaluations, load_evaluation

    monkeypatch.chdir(saved_run.root)
    monkeypatch.setenv("MOMENTUM_PROJECT_ROOT", str(saved_run.root))
    plan = tmp_path / "evaluation.yaml"
    original = (APP.parents[1] / "configs/evaluation.yaml").read_text()
    plan.write_text(
        original.replace("minimum_validation_per_class: 5", "minimum_validation_per_class: 1")
    )
    args = ["evaluate", "--run", str(saved_run.path), "--plan", str(plan)]

    def forbidden(*args, **kwargs):
        raise AssertionError("Audit and dashboard reads must not fit")

    with monkeypatch.context() as context:
        context.setattr(Pipeline, "fit", forbidden)
        audit = CliRunner().invoke(app, [*args, "--audit-only"])
        assert audit.exit_code == 0, audit.output
        audit_result = load_evaluation(saved_run, available_evaluations(saved_run)[0])
        assert audit_result.manifest["status"] == "audit_only"
        assert not audit_result.models
        assert audit_result.tables["trials"].status.eq("not_run").all()
        at = AppTest.from_file(str(APP), default_timeout=45).run()
        at.radio(key="navigation").set_value("Research Results").run()
        assert not at.exception
        assert any("Audit-only" in message.value for message in at.info)
    evaluated = CliRunner().invoke(app, args)
    assert evaluated.exit_code == 0, evaluated.output
    paths = available_evaluations(saved_run)
    assert len(paths) == 2
    result = load_evaluation(saved_run, paths[0])
    assert result.manifest["completed_folds"] == 4
    assert result.manifest["status"] == "evaluated"
    assert result.tables["coverage"].missing_sessions.sum() == 0
    # The existing 2023 prototype is reproduced by the corresponding fold.
    new = (
        result.tables["predictions"]
        .loc[result.tables["predictions"].fold.eq("2023")]
        .set_index("event_id")
    )
    old = saved_run.predictions.set_index("event_id").loc[new.index]
    np.testing.assert_allclose(new.probability, old.probability, rtol=1e-10, atol=1e-12)
    with monkeypatch.context() as context:
        context.setattr(Pipeline, "fit", forbidden)
        at = AppTest.from_file(str(APP), default_timeout=45).run()
        at.radio(key="navigation").set_value("Research Results").run()
        assert not at.exception
        assert len(at.get("plotly_chart")) >= 7
        at.selectbox(key="research-fold").set_value("pooled").run()
        assert not at.exception
        assert at.selectbox(key="research-evaluation").value == paths[0]
        at.selectbox(key="research-evaluation").set_value(paths[1]).run()
        assert not at.exception
    damaged = paths[0] / "predictions.csv"
    damaged.write_text(damaged.read_text() + "changed\n")
    with pytest.raises(ValueError, match="content hash mismatch"):
        load_evaluation(saved_run, paths[0])


def test_research_pipeline_blocks_training_when_support_is_insufficient(saved_run, monkeypatch):
    from sklearn.pipeline import Pipeline

    from momentum_breakout.evaluation.artifacts import load_evaluation, run_evaluation
    from momentum_breakout.evaluation.plan import EvaluationPlan

    calls = []

    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError("Unsupported folds must not fit")

    monkeypatch.setattr(Pipeline, "fit", forbidden)
    path, report = run_evaluation(saved_run, EvaluationPlan(minimum_training_events=10000))
    assert report["status"] == "blocked_insufficient_support"
    assert report["usable_folds"] == 0 and report["completed_folds"] == 0
    assert report["blockers"] == ["fewer_than_minimum_usable_folds"]
    result = load_evaluation(saved_run, path)
    assert len(result.tables["folds"]) == 4
    assert result.tables["trials"].status.eq("skipped_insufficient_support").all()
    assert not calls
