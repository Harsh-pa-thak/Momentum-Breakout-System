from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from momentum_breakout.evaluation.protocol import ResearchProtocol, load_protocol
from momentum_breakout.evaluation.search import (
    run_search,
    select_candidates,
    settings,
)
from momentum_breakout.evaluation.search_support import search_support
from momentum_breakout.evaluation.search_verification import verify_search
from momentum_breakout.features.core import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def protocol():
    original = load_protocol(ROOT / "configs/research_protocol.yaml")
    search = original.search.model_copy(
        update={
            "logistic_c": (0.1, 1.0),
            "tree_settings": original.search.tree_settings[:1],
        }
    )
    return ResearchProtocol.model_validate_json(
        original.model_copy(update={"search": search}).model_dump_json()
    )


@pytest.fixture(scope="module")
def dataset():
    rng = np.random.default_rng(982)
    rows = []
    for year in range(2016, 2024):
        sessions = list(pd.date_range(f"{year}-01-04", periods=40, freq="7D"))
        sessions.append(pd.Timestamp(year, 12, 28))
        for index, signal in enumerate(sessions):
            features = rng.normal(size=len(FEATURE_COLUMNS))
            rows.append(
                {
                    "event_id": f"{year}-{index}",
                    "symbol": "AAPL" if index % 2 else "MSFT",
                    "signal_session": signal,
                    "entry_session": signal + pd.Timedelta(days=1),
                    "exit_session": signal + pd.Timedelta(days=14),
                    "feature_eligible": True,
                    "status": "complete",
                    "label": float(index % 2),
                    "net_return": 0.02 if index % 2 else -0.02,
                    **dict(zip(FEATURE_COLUMNS, features, strict=True)),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def searched(dataset, protocol):
    return run_search(dataset, protocol)


def test_frozen_budget_retains_six_logistic_and_twelve_tree_settings():
    contract = load_protocol(ROOT / "configs/research_protocol.yaml")
    values = settings(contract)
    assert len(values) == 18
    assert len({value["setting_id"] for value in values}) == 18
    assert [value["C"] for value in values[:6]] == list(contract.search.logistic_c)


def test_both_boundaries_purge_label_intervals_and_mask_year_end(dataset, protocol):
    membership, folds = search_support(dataset, protocol)
    first = membership.loc[membership.fold.eq("2020")].set_index("event_id")
    assert first.loc["2018-40", "role"] == "purged_fit"
    assert first.loc["2019-40", "role"] == "purged_calibration"
    assert first.loc["2020-40", "role"] == "evaluation"
    assert not first.loc["2020-40", "evaluation_eligible"]
    assert first.loc["2019-0", "role"] == "calibration"
    assert first.loc["2018-0", "role"] == "fit"
    assert folds.support_status.eq("usable").all()
    assert folds.calibration_support.all()
    for partition in protocol.partitions[:-1]:
        assigned = membership.loc[membership.fold.eq(partition.name)].set_index("event_id")
        indexed = dataset.set_index("event_id")
        fit = indexed.loc[assigned.index[assigned.role.eq("fit")]]
        calibration = indexed.loc[assigned.index[assigned.role.eq("calibration")]]
        assert fit.exit_session.max() < pd.Timestamp(partition.calibration_start)
        assert calibration.exit_session.max() < pd.Timestamp(partition.evaluation_start)


@pytest.mark.parametrize("change", ["holdout", "duplicate", "nonfinite", "nonbinary"])
def test_search_rejects_invalid_input_before_fitting(dataset, protocol, change, monkeypatch):
    changed = dataset.copy()
    if change == "holdout":
        changed.loc[0, "signal_session"] = pd.Timestamp("2024-01-02")
    elif change == "duplicate":
        changed = pd.concat([changed, changed.iloc[:1]], ignore_index=True)
    elif change == "nonfinite":
        changed.loc[0, FEATURE_COLUMNS[0]] = np.inf
    else:
        changed.loc[0, "label"] = 2

    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid input must not fit")

    monkeypatch.setattr(Pipeline, "fit", forbidden)
    with pytest.raises(ValueError):
        run_search(changed, protocol)


def test_predictions_preprocessing_and_arithmetic_verify_without_refitting(
    dataset, protocol, searched, monkeypatch
):
    def forbidden(*args, **kwargs):
        raise AssertionError("Verification must not refit")

    monkeypatch.setattr(Pipeline, "fit", forbidden)
    monkeypatch.setattr(LogisticRegression, "fit", forbidden)
    assert verify_search(dataset, searched, protocol)["status"] == "passed"
    frame = searched.tables["predictions"]
    assert frame.loc[~frame.evaluation_eligible, ["label", "net_return"]].isna().all().all()
    assert frame.loc[frame.method.eq("none"), "calibration_label_end"].isna().all()
    assert searched.selection["threshold_status"] == "pending_portfolio_comparisons"
    assert not searched.selection["final_evaluation_ready"]
    assert not searched.selection["holdout_used"]


def test_calibrator_fits_only_held_out_margins_and_base_model_never_refits(
    dataset, protocol, monkeypatch
):
    fit_calls, calibration_calls = [], []
    original_pipeline, original_logistic = Pipeline.fit, LogisticRegression.fit

    def track_base(model, x, y, *args, **kwargs):
        fit_calls.append(x.index.tolist())
        return original_pipeline(model, x, y, *args, **kwargs)

    def track_calibration(model, x, y, *args, **kwargs):
        if np.shape(x)[1] == 1:
            calibration_calls.append(y.index.tolist())
        return original_logistic(model, x, y, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "fit", track_base)
    monkeypatch.setattr(LogisticRegression, "fit", track_calibration)
    result = run_search(dataset, protocol)
    membership = result.tables["membership"]
    expected_fit = [
        membership.loc[
            membership.fold.eq(str(year)) & membership.role.eq("fit"), "event_id"
        ].tolist()
        for year in protocol.development.validation_years
    ]
    expected_cal = [
        membership.loc[
            membership.fold.eq(str(year)) & membership.role.eq("calibration"), "event_id"
        ].tolist()
        for year in protocol.development.validation_years
    ]
    assert fit_calls == expected_fit * len(protocol.search.logistic_c)
    assert calibration_calls[:8] == expected_cal * len(protocol.search.logistic_c)
    assert len(calibration_calls) == len(result.calibrators)


def test_calibration_feature_changes_do_not_refit_base_models(dataset, protocol, searched):
    changed = dataset.copy()
    changed.loc[changed.signal_session.dt.year.eq(2019), FEATURE_COLUMNS] *= 100
    after = run_search(changed, protocol)
    for sid in ("logistic-01", "logistic-02"):
        key = f"{sid}__2020"
        np.testing.assert_array_equal(
            searched.models[key]["logistic"].coef_, after.models[key]["logistic"].coef_
        )
        np.testing.assert_array_equal(
            searched.models[key]["scale"].mean_, after.models[key]["scale"].mean_
        )
        before_predictions = searched.tables["predictions"]
        after_predictions = after.tables["predictions"]
        mask = before_predictions.model_id.eq(key) & before_predictions.method.eq("none")
        after_mask = after_predictions.model_id.eq(key) & after_predictions.method.eq("none")
        assert_frame_equal(
            before_predictions.loc[mask].reset_index(drop=True),
            after_predictions.loc[after_mask].reset_index(drop=True),
        )


def test_later_features_cannot_change_earlier_fold(dataset, protocol, searched):
    changed = dataset.copy()
    changed.loc[changed.signal_session.ge("2021-01-01"), FEATURE_COLUMNS] *= 20
    after = run_search(changed, protocol)
    for result in (searched, after):
        assert result.selection["common_folds"] == ["2020", "2021", "2022", "2023"]
    assert_frame_equal(
        searched.tables["predictions"]
        .loc[lambda table: table.fold.eq("2020")]
        .reset_index(drop=True),
        after.tables["predictions"].loc[lambda table: table.fold.eq("2020")].reset_index(drop=True),
    )


def test_one_calibration_shortfall_disables_sigmoid_globally(dataset, protocol):
    changed = dataset.copy()
    changed.loc[changed.signal_session.dt.year.eq(2019), "label"] = 1.0
    result = run_search(changed, protocol)
    assert result.selection["common_folds"] == ["2020", "2021", "2022", "2023"]
    assert not result.selection["sigmoid_enabled"]
    assert not result.calibrators
    assert result.tables["trials"].loc[lambda t: t.stage.eq("sigmoid")].status.eq("skipped").all()
    assert not result.tables["candidates"].loc[lambda t: t.method.eq("sigmoid")].eligible.any()
    assert verify_search(changed, result, protocol)["status"] == "passed"


@pytest.mark.parametrize("mode", ["audit", "coverage", "class_support"])
def test_preflight_blocks_all_fits(dataset, protocol, mode, monkeypatch):
    changed = dataset.copy()
    if mode == "class_support":
        changed["label"] = 1.0

    def forbidden(*args, **kwargs):
        raise AssertionError("Preflight must block fitting")

    monkeypatch.setattr(Pipeline, "fit", forbidden)
    monkeypatch.setattr(LogisticRegression, "fit", forbidden)
    result = run_search(
        changed,
        protocol,
        audit_only=mode == "audit",
        blockers=["incomplete_development_coverage"] if mode == "coverage" else [],
    )
    assert not result.models and not result.calibrators
    assert result.tables["predictions"].empty
    assert result.tables["trials"].status.eq("skipped").all()
    assert len(result.tables["trials"]) == 3 * 4 * 2
    assert verify_search(changed, result, protocol)["status"] == "passed"


def test_a_failed_calibration_fold_excludes_method_across_all_common_folds(
    dataset, protocol, monkeypatch
):
    original, calls = LogisticRegression.fit, []

    def fail_once(model, x, y, *args, **kwargs):
        if np.shape(x)[1] == 1:
            calls.append(True)
            if len(calls) == 1:
                raise ValueError("deliberate calibration failure")
        return original(model, x, y, *args, **kwargs)

    monkeypatch.setattr(LogisticRegression, "fit", fail_once)
    log = []
    result = run_search(dataset, protocol, record_trial=log.append)
    trials = result.tables["trials"]
    assert (
        trials.loc[trials.status.eq("failed"), "error"]
        .str.contains("deliberate calibration failure")
        .any()
    )
    row = (
        result.tables["candidates"]
        .loc[lambda t: t.setting_id.eq("logistic-01") & t.method.eq("sigmoid")]
        .iloc[0]
    )
    assert not row.eligible and row.completed_folds == 3
    assert (
        result.selection["families"]["logistic"]["setting_id"] != "logistic-01"
        or result.selection["families"]["logistic"]["method"] == "none"
    )
    assert any(record["status"] == "started" for record in log)
    assert verify_search(dataset, result, protocol)["status"] == "passed"


def test_selection_ties_use_none_then_setting_order_then_logistic(protocol):
    rows = []
    for setting in settings(protocol):
        for method in ("none", "sigmoid"):
            rows.append(
                {
                    **setting,
                    "method": method,
                    "eligible": True,
                    "macro_ap_lift": 0.1,
                    "macro_brier": 0.25,
                }
            )
    candidates = pd.DataFrame(rows)
    selection = select_candidates(candidates, protocol)
    assert selection["families"]["logistic"]["setting_id"] == "logistic-01"
    assert selection["families"]["logistic"]["method"] == "none"
    assert selection["primary_family"] == "logistic"
    # Better calibration Brier wins even when its AP differs; AP ranks settings after calibration.
    candidates.loc[
        candidates.setting_id.eq("logistic-01") & candidates.method.eq("sigmoid"),
        ["macro_brier", "macro_ap_lift"],
    ] = [0.20, 0.12]
    selection = select_candidates(candidates, protocol)
    assert selection["families"]["logistic"]["method"] == "sigmoid"
    assert selection["primary_family"] == "logistic"
    candidates.loc[candidates.family.eq("xgboost"), "macro_ap_lift"] = 0.13
    assert select_candidates(candidates, protocol)["primary_family"] == "xgboost"


def test_unsupported_fold_is_shared_and_never_silently_reintroduced(dataset, protocol):
    changed = dataset.copy()
    changed.loc[changed.signal_session.dt.year.eq(2020), "label"] = 1.0
    result = run_search(changed, protocol)
    assert result.selection["common_folds"] == ["2021", "2022", "2023"]
    assert result.tables["trials"].loc[lambda t: t.fold.eq("2020")].status.eq("skipped").all()
    eligible = result.tables["candidates"].loc[lambda t: t.eligible]
    assert eligible.completed_folds.eq(3).all()
    assert eligible.required_folds.eq(3).all()
    assert verify_search(changed, result, protocol)["status"] == "passed"


def test_verifier_detects_modified_scaler_predictions_and_selection(dataset, protocol, searched):
    import copy

    modified = copy.deepcopy(searched)
    modified.models["logistic-01__2020"]["scale"].mean_[0] += 1
    with pytest.raises(ValueError, match="scaler means"):
        verify_search(dataset, modified, protocol)
    modified = copy.deepcopy(searched)
    modified.tables["predictions"].loc[0, "probability"] += 0.1
    with pytest.raises(ValueError, match="probability arithmetic"):
        verify_search(dataset, modified, protocol)
    modified = copy.deepcopy(searched)
    modified.selection["holdout_used"] = True
    with pytest.raises(ValueError, match="holdout_used"):
        verify_search(dataset, modified, protocol)


def test_actual_cpu_xgboost_roundtrip_uses_frozen_tree_budget(dataset, protocol, tmp_path):
    import joblib

    result = run_search(dataset, protocol)
    assert result.selection["status"] == "models_selected"
    assert len(result.models) == 12 and len(result.calibrators) == 12
    assert verify_search(dataset, result, protocol)["status"] == "passed"
    model = result.models["xgboost-01__2020"]
    assert model.get_params()["n_jobs"] == 1
    assert model.get_params()["device"] == "cpu"
    assert model.get_booster().num_boosted_rounds() == 100
    assert list(model.feature_names_in_) == FEATURE_COLUMNS
    with pytest.raises(ValueError, match="feature_names mismatch"):
        model.predict_proba(dataset[list(reversed(FEATURE_COLUMNS))])
    file = tmp_path / "tree.joblib"
    joblib.dump(model, file)
    np.testing.assert_array_equal(
        model.predict_proba(dataset[FEATURE_COLUMNS]),
        joblib.load(file).predict_proba(dataset[FEATURE_COLUMNS]),
    )


@pytest.fixture(scope="module")
def search_experiment(protocol, tmp_path_factory):
    import exchange_calendars as xcals

    from momentum_breakout.dashboard.artifacts import load_saved_run
    from momentum_breakout.data.pipeline import ingest
    from momentum_breakout.models.prototype import run_prototype
    from momentum_breakout.signals.breakouts import detect_breakouts

    root = tmp_path_factory.mktemp("bounded-search")
    data_config = protocol.research.data.model_copy(
        update={"universe": protocol.research.data.universe[:8]}
    )
    config = protocol.research.model_copy(update={"data": data_config})
    contract = ResearchProtocol.model_validate_json(
        protocol.model_copy(update={"research": config}).model_dump_json()
    )
    dates = xcals.get_calendar("XNYS").sessions_in_range("2015-01-02", "2025-12-31")
    index = np.arange(len(dates))
    phase = index % 40
    close = 100 + phase * 0.1
    close[phase == 21] = 110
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

    class Provider:
        provenance = {"name": "synthetic-search-fixture", "version": "1"}

        def fetch(self, *args):
            return raw.copy()

    batch, audit = ingest(config, Provider(), root / "data", [*config.data.universe, "SPY"])
    assert audit["status"] == "passed"
    events = detect_breakouts(pd.read_parquet(audit["canonical_path"]), config)
    events.to_parquet(batch / "events.parquet", index=False)
    events.to_csv(batch / "events.csv", index=False)
    path, _ = run_prototype(batch, config, root / "artifacts/prototypes")
    return load_saved_run(root, path), contract


@pytest.fixture(scope="module")
def saved_search(search_experiment):
    from momentum_breakout.evaluation.search_artifacts import build_search

    run, contract = search_experiment
    path, report = build_search(run, contract)
    return path, report


def test_saved_search_roundtrip_rebuilds_results_without_fitting(
    search_experiment, saved_search, monkeypatch
):
    import json

    from momentum_breakout.evaluation.search_artifacts import available_searches, load_search

    run, _ = search_experiment
    path, report = saved_search
    before = (run.path / "report.json").read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError("Loading saved results must not fit")

    monkeypatch.setattr(Pipeline, "fit", forbidden)
    monkeypatch.setattr(LogisticRegression, "fit", forbidden)
    saved = load_search(run, path)
    assert saved.manifest == report
    assert path in available_searches(run)
    assert saved.result.selection["common_folds"] == ["2020", "2021", "2022", "2023"]
    assert report["verification"]["status"] == "passed"
    assert before == (run.path / "report.json").read_bytes()
    assert (
        not report["holdout_used"]
        and not report["portfolio_comparisons_run"]
        and not report["robustness_run"]
    )
    log = [json.loads(line) for line in (path.parent / "attempts.jsonl").read_text().splitlines()]
    assert log[0]["state"] == "started" and log[-1]["state"] == "completed"
    assert any(row.get("status") == "started" for row in log)


def test_saved_search_rejects_altered_exports_and_selection(search_experiment, saved_search):
    from momentum_breakout.evaluation.search_artifacts import load_search

    run, _ = search_experiment
    path, _ = saved_search
    for name in ("predictions.parquet", "predictions.csv", "selection.json", "protocol.yaml"):
        file = path / name
        original = file.read_bytes()
        try:
            file.write_bytes(original + b"tampered\n")
            with pytest.raises(ValueError, match="content hash mismatch"):
                load_search(run, path)
        finally:
            file.write_bytes(original)


def test_original_draft_study_dates_can_be_supplied_by_contract_but_conflicts_fail(
    search_experiment,
):
    from dataclasses import replace
    from datetime import date

    from momentum_breakout.evaluation.search_artifacts import _validate_source

    run, contract = search_experiment
    data = run.config.data.model_copy(
        update={"signal_start": None, "signal_end": None, "holdout_start": None}
    )
    draft = run.config.model_copy(update={"status": "draft", "data": data})
    _validate_source(replace(run, config=draft), contract)
    for changes in ({"holdout_start": date(2025, 1, 1)}, {"universe": ("AAPL",)}):
        conflicting = draft.model_copy(update={"data": data.model_copy(update=changes)})
        with pytest.raises(ValueError, match="differs"):
            _validate_source(replace(run, config=conflicting), contract)


def test_cli_audit_is_append_only_and_never_fits(search_experiment, tmp_path, monkeypatch):
    import yaml
    from typer.testing import CliRunner

    from momentum_breakout.cli import app

    run, contract = search_experiment
    protocol_file = tmp_path / "protocol.yaml"
    protocol_file.write_text(yaml.safe_dump(contract.model_dump(mode="python")))
    monkeypatch.chdir(run.root)

    def forbidden(*args, **kwargs):
        raise AssertionError("Audit must not fit")

    monkeypatch.setattr(Pipeline, "fit", forbidden)
    monkeypatch.setattr(LogisticRegression, "fit", forbidden)
    result = CliRunner().invoke(
        app,
        ["search-models", "--run", str(run.path), "--protocol", str(protocol_file), "--audit-only"],
    )
    assert result.exit_code == 0, result.output
    assert "audit_only" in result.output
    assert "holdout unused" in result.output
    assert len(list((run.path / "model_search").glob("*/manifest.json"))) >= 2


def test_search_dashboard_reads_saved_models_and_rejects_tampering(
    search_experiment, saved_search, monkeypatch
):
    from streamlit.testing.v1 import AppTest

    from momentum_breakout.dashboard.search_view import _saved_search

    run, _ = search_experiment
    path, _ = saved_search
    monkeypatch.setenv("MOMENTUM_PROJECT_ROOT", str(run.root))

    def forbidden(*args, **kwargs):
        raise AssertionError("Dashboard must not fit")

    monkeypatch.setattr(Pipeline, "fit", forbidden)
    monkeypatch.setattr(LogisticRegression, "fit", forbidden)
    at = AppTest.from_file(str(ROOT / "app/dashboard.py"), default_timeout=90).run()
    at.radio(key="navigation").set_value("Research Results").run()
    at.radio(key="research-mode").set_value("Bounded model search").run()
    at.selectbox(key="search-run").set_value(path).run()
    assert not at.exception, at.exception
    assert at.selectbox(key="search-candidate")
    at.selectbox(key="search-candidate").set_value("logistic-02/none").run()
    at.selectbox(key="search-fold").set_value("pooled").run()
    assert not at.exception
    assert len(at.get("plotly_chart")) == 3
    file = path / "predictions.csv"
    original = file.read_bytes()
    try:
        file.write_bytes(original + b"tampered\n")
        _saved_search.clear()
        at.run()
        assert not at.exception
        assert any("Cannot verify this model search" in error.value for error in at.error)
    finally:
        file.write_bytes(original)
        _saved_search.clear()
