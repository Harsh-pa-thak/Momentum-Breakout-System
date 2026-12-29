from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.pipeline import Pipeline

from momentum_breakout.evaluation.metrics import (
    aggregate_metrics,
    diagnostic_tables,
    probability_metrics,
)
from momentum_breakout.evaluation.models import fit_folds
from momentum_breakout.evaluation.plan import EvaluationPlan, load_plan
from momentum_breakout.evaluation.splits import assign_folds
from momentum_breakout.evaluation.support import development_dataset, support_tables
from momentum_breakout.evaluation.verification import verify_evaluation
from momentum_breakout.features.core import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]


def test_recorded_plan_keeps_the_reserved_holdout_and_requires_three_folds():
    plan = load_plan(ROOT / "configs/evaluation.yaml")
    assert plan.validation_years == (2020, 2021, 2022, 2023)
    for changes in [
        {"validation_years": (2022, 2021, 2023)},
        {"validation_years": (2022, 2023, 2024)},
        {"development_end": date(2024, 12, 31)},
        {"holdout_start": date(2025, 1, 1)},
        {"minimum_usable_folds": 2},
    ]:
        with pytest.raises(ValueError):
            EvaluationPlan(**changes)


def boundary_events():
    records = [
        ("early", "AAA", "2019-12-12", "2019-12-27", True),
        ("late-a", "AAA", "2019-12-20", "2020-01-07", True),
        ("late-b", "BBB", "2019-12-20", "2020-01-07", True),
        ("validation", "AAA", "2020-01-02", "2020-01-16", True),
        ("tail", "BBB", "2020-12-28", "2021-01-12", True),
        ("ineligible", "BBB", "2020-02-03", "2020-02-18", False),
    ]
    frame = pd.DataFrame(
        records,
        columns=["event_id", "symbol", "signal_session", "exit_session", "feature_eligible"],
    )
    frame["signal_session"] = pd.to_datetime(frame["signal_session"])
    frame["entry_session"] = frame["signal_session"] + pd.Timedelta(days=1)
    frame["exit_session"] = pd.to_datetime(frame["exit_session"])
    frame["status"], frame["label"] = "complete", 1.0
    return frame


def test_purging_uses_label_end_dates_shared_by_all_stocks_and_censors_year_end():
    membership = assign_folds(boundary_events(), EvaluationPlan())
    first = membership.loc[membership.fold.eq("2020")].set_index("event_id")
    assert first.loc["early", "role"] == "train"
    assert first.loc[["late-a", "late-b"], "role"].tolist() == ["purged", "purged"]
    assert first.loc["validation", "evaluation_eligible"]
    assert first.loc["tail", "role"] == "validation"
    assert not first.loc["tail", "evaluation_eligible"]
    assert first.loc["ineligible", "reason"] == "feature_ineligible"
    next_year = membership.loc[membership.fold.eq("2021")].set_index("event_id")
    assert next_year.loc["late-a", "role"] == "train"
    assert next_year.loc["tail", "role"] == "purged"


def test_splitter_rejects_holdout_events_and_duplicate_keys():
    frame = boundary_events()
    with pytest.raises(ValueError, match="unique"):
        assign_folds(pd.concat([frame, frame]), EvaluationPlan())
    frame.loc[0, "signal_session"] = pd.Timestamp("2024-01-02")
    with pytest.raises(ValueError, match="Holdout"):
        assign_folds(frame, EvaluationPlan())


@pytest.fixture
def evaluation_case(synthetic_batch):
    _, config, audit = synthetic_batch
    bars = pd.read_parquet(audit["canonical_path"])
    # Smaller validation-class floor is explicit for this tiny two-stock fixture.
    plan = EvaluationPlan(minimum_validation_per_class=1)
    development, dataset, warmup = development_dataset(bars, config, plan)
    tables = {"dataset": dataset, **support_tables(development, dataset, config, plan)}
    return bars, config, plan, tables, warmup


def fitted_tables(case):
    _, config, plan, tables, _ = case
    predictions, trials, models = fit_folds(
        tables["dataset"],
        tables["membership"],
        tables["folds"],
        plan,
        random_seed=config.random_seed,
        attempt_id="test",
    )
    curves, calibration = diagnostic_tables(predictions)
    return (
        tables
        | {
            "predictions": predictions,
            "trials": trials,
            "pr_curves": curves,
            "calibration": calibration,
        },
        models,
        aggregate_metrics(predictions),
    )


def test_holdout_price_mutations_cannot_change_audit_features_labels_or_membership(evaluation_case):
    bars, config, plan, tables, warmup = evaluation_case
    changed = bars.copy()
    changed.loc[changed.session >= "2024-01-01", ["open", "high", "low", "close", "volume"]] = (
        np.nan
    )
    changed.loc[changed.session >= "2024-01-01", "bar_valid"] = False
    development, dataset, after_warmup = development_dataset(changed, config, plan)
    assert warmup == after_warmup
    assert_frame_equal(tables["dataset"], dataset)
    for name, frame in support_tables(development, dataset, config, plan).items():
        assert_frame_equal(tables[name], frame)
    assert tables["dataset"].signal_session.max() < pd.Timestamp("2024-01-01")


def test_scaling_and_constant_probabilities_use_only_purged_training_rows(
    evaluation_case, monkeypatch
):
    _, _, plan, tables, _ = evaluation_case
    original_fit, observed = Pipeline.fit, []

    def tracked_fit(model, x, y, *args, **kwargs):
        observed.append(x.index.tolist())
        return original_fit(model, x, y, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "fit", tracked_fit)
    fitted, models, metrics = fitted_tables(evaluation_case)
    assert len(models) == len(observed) == 4
    assert verify_evaluation(fitted, models, metrics, plan)["status"] == "passed"
    for fold, ids in zip(plan.validation_years, observed, strict=True):
        expected = tables["membership"].loc[
            tables["membership"].fold.eq(str(fold)) & tables["membership"].role.eq("train"),
            "event_id",
        ]
        assert ids == expected.tolist()
    unresolved = fitted["predictions"].loc[~fitted["predictions"].evaluation_eligible]
    assert len(unresolved)
    assert unresolved[["label", "net_return"]].isna().all().all()
    assert metrics["pooled"]["events"] == int(fitted["predictions"].evaluation_eligible.sum())


def test_future_validation_feature_changes_cannot_change_an_earlier_fitted_fold(evaluation_case):
    _, config, plan, tables, _ = evaluation_case
    fitted, models, _ = fitted_tables(evaluation_case)
    changed = tables["dataset"].copy()
    changed.loc[changed.signal_session >= "2021-01-01", FEATURE_COLUMNS] *= 100
    predictions, _, after_models = fit_folds(
        changed,
        tables["membership"],
        tables["folds"],
        plan,
        random_seed=config.random_seed,
        attempt_id="test",
    )
    assert_frame_equal(
        fitted["predictions"].loc[fitted["predictions"].fold.eq("2020")],
        predictions.loc[predictions.fold.eq("2020")],
    )
    np.testing.assert_array_equal(
        models["2020"]["scale"].mean_, after_models["2020"]["scale"].mean_
    )
    np.testing.assert_array_equal(
        models["2020"]["logistic"].coef_, after_models["2020"]["logistic"].coef_
    )


def test_insufficient_class_support_is_explicit_and_never_fits(evaluation_case, monkeypatch):
    bars, config, plan, original_tables, _ = evaluation_case
    dataset = original_tables["dataset"].copy()
    dataset.loc[dataset.status.eq("complete"), "label"] = 1.0
    tables = support_tables(bars.loc[bars.session < "2024-01-01"], dataset, config, plan)
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError("No fitting without class support")

    monkeypatch.setattr(Pipeline, "fit", forbidden)
    predictions, trials, models = fit_folds(
        dataset,
        tables["membership"],
        tables["folds"],
        plan,
        random_seed=42,
        attempt_id="blocked",
        block_reason="support",
    )
    assert not calls and not models and predictions.empty
    assert len(trials) == 4
    assert trials.status.eq("skipped_insufficient_support").all()
    assert tables["folds"].support_reasons.str.contains("class_support").all()


def test_failed_fitting_attempts_remain_visible(evaluation_case, monkeypatch):
    _, _, plan, tables, _ = evaluation_case

    def failed(*args, **kwargs):
        raise ValueError("deliberate fixture failure")

    monkeypatch.setattr(Pipeline, "fit", failed)
    predictions, trials, models = fit_folds(
        tables["dataset"],
        tables["membership"],
        tables["folds"],
        plan,
        random_seed=42,
        attempt_id="failed",
    )
    assert trials.status.eq("failed").all()
    assert trials.error.str.contains("deliberate fixture failure").all()
    assert predictions.empty and not models


def test_probability_metrics_and_inclusive_calibration_bins_reconcile_by_hand():
    predictions = pd.DataFrame(
        {
            "fold": ["2020", "2020"],
            "evaluation_eligible": [True, True],
            "label": [0.0, 1.0],
            "probability": [0.2, 0.8],
            "constant_probability": [0.25, 0.25],
        }
    )
    metrics = probability_metrics(predictions)
    assert metrics["brier_score"] == pytest.approx(0.04)
    assert metrics["constant_brier_score"] == pytest.approx(0.3125)
    assert metrics["average_precision"] == 1
    assert metrics["constant_average_precision"] == 0.5
    predictions["probability"] = [0.0, 1.0]
    _, calibration = diagnostic_tables(predictions)
    logistic = calibration.loc[calibration.model.eq("logistic") & calibration.fold.eq("2020")]
    assert logistic["count"].sum() == 2
    assert logistic.set_index("bin").loc[[0, 9], "count"].tolist() == [1, 1]
    assert logistic.loc[logistic["count"].eq(0), "positive_rate"].isna().all()
    # Pooled comparator scores vary with each fold's TRAINING prevalence.
    pooled = pd.DataFrame(
        {
            "fold": ["2020"] * 3 + ["2021"] * 3,
            "evaluation_eligible": [True] * 6,
            "label": [1, 1, 0, 0, 0, 1],
            "probability": [0.8, 0.8, 0.8, 0.2, 0.2, 0.2],
            "constant_probability": [0.8, 0.8, 0.8, 0.2, 0.2, 0.2],
        }
    )
    assert aggregate_metrics(pooled)["pooled"]["constant_average_precision"] == pytest.approx(
        11 / 18
    )


def test_empty_development_events_produce_zero_support_and_undefined_metrics(evaluation_case):
    bars, config, plan, tables, _ = evaluation_case
    empty = tables["dataset"].iloc[:0]
    support = support_tables(bars.loc[bars.session < "2024-01-01"], empty, config, plan)
    predictions, trials, models = fit_folds(
        empty, support["membership"], support["folds"], plan, random_seed=42, attempt_id="empty"
    )
    curves, calibration = diagnostic_tables(predictions)
    all_tables = {
        "dataset": empty,
        **support,
        "predictions": predictions,
        "trials": trials,
        "pr_curves": curves,
        "calibration": calibration,
    }
    metrics = aggregate_metrics(predictions)
    assert metrics["pooled"]["average_precision"] is None
    assert support["year_support"].raw_events.sum() == 0
    assert verify_evaluation(all_tables, models, metrics, plan)["status"] == "passed"


def test_verification_detects_validation_statistics_in_the_scaler(evaluation_case):
    _, _, plan, _, _ = evaluation_case
    tables, models, metrics = fitted_tables(evaluation_case)
    models["2020"]["scale"].mean_[0] += 1
    with pytest.raises(ValueError, match="scaler means"):
        verify_evaluation(tables, models, metrics, plan)
