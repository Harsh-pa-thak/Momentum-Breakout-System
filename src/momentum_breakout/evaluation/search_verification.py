"""Rebuild search membership, prediction arithmetic and selection without fitting."""

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from momentum_breakout.evaluation.schema import normalize_dates
from momentum_breakout.evaluation.search import (
    make_model,
    raw_margin,
    select_candidates,
    settings,
    summarize_predictions,
)
from momentum_breakout.evaluation.search_support import search_support
from momentum_breakout.evaluation.verification import _numpy_ap
from momentum_breakout.features.core import FEATURE_COLUMNS


def verify_search(dataset, result, protocol):
    dataset = normalize_dates(dataset)
    tables, models, calibrators = result.tables, result.models, result.calibrators

    def require(condition, message):
        if not condition:
            raise ValueError(f"Search verification failed: {message}")

    def equal(left, right, message, *, tolerance=1e-10):
        require(np.allclose(left, right, rtol=tolerance, atol=1e-12), message)

    membership, folds = search_support(dataset, protocol)
    assert_frame_equal(membership, tables["membership"])
    assert_frame_equal(folds, tables["folds"])
    predictions, trials = tables["predictions"], tables["trials"]
    common = folds.loc[folds.support_status.eq("usable"), "fold"].tolist()
    require(result.selection["common_folds"] == common, "common fold inventory")
    sigmoid_enabled = bool(common) and bool(
        folds.loc[folds.fold.isin(common), "calibration_support"].all()
    )
    require(result.selection["sigmoid_enabled"] == sigmoid_enabled, "calibration preflight")
    expected_trials = {
        (setting["setting_id"], fold, stage)
        for setting in settings(protocol)
        for fold in folds.fold
        for stage in ("base", "sigmoid")
    }
    require(not trials.duplicated(["setting_id", "fold", "stage"]).any(), "duplicate trial")
    require(
        set(trials[["setting_id", "fold", "stage"]].itertuples(index=False, name=None))
        == expected_trials,
        "complete bounded trial inventory",
    )
    require(trials.status.isin(["completed", "failed", "skipped"]).all(), "terminal trial states")
    require(
        trials.loc[~trials.status.eq("completed"), "error"].notna().all(), "missing failure reason"
    )
    base = trials.loc[trials.stage.eq("base") & trials.status.eq("completed")]
    calibrated = trials.loc[trials.stage.eq("sigmoid") & trials.status.eq("completed")]
    require(
        set(models) == {f"{r.setting_id}__{r.fold}" for r in base.itertuples()}, "model inventory"
    )
    require(
        set(calibrators) == {f"{r.setting_id}__{r.fold}" for r in calibrated.itertuples()},
        "calibrator inventory",
    )
    require(set(calibrators) <= set(models), "calibration without base model")
    if not sigmoid_enabled:
        require(not calibrators, "calibration despite insufficient support")
    if result.selection["blockers"] or result.selection["status"] == "audit_only":
        require(not models and not calibrators, "fitting despite preflight block")
    require(
        not predictions.duplicated(["setting_id", "method", "fold", "event_id"]).any(),
        "duplicate predictions",
    )
    expected_predictions = {(r.setting_id, r.fold, "none") for r in base.itertuples()} | {
        (r.setting_id, r.fold, "sigmoid") for r in calibrated.itertuples()
    }
    require(
        set(predictions[["setting_id", "fold", "method"]].itertuples(index=False, name=None))
        == expected_predictions,
        "prediction/model inventory",
    )
    indexed = dataset.set_index("event_id")
    definitions = {setting["setting_id"]: setting for setting in settings(protocol)}
    partitions = {partition.name: partition for partition in protocol.partitions}
    for key, model in models.items():
        sid, fold = key.split("__")
        family, partition = definitions[sid]["family"], partitions[fold]
        require(fold in common, "model trained on unsupported fold")
        assigned = membership.loc[membership.fold.eq(fold)].set_index("event_id")
        fit, cal, raw = [
            indexed.loc[assigned.index[assigned.role.eq(role)]]
            for role in ("fit", "calibration", "evaluation")
        ]
        require(
            fit.exit_session.lt(pd.Timestamp(partition.calibration_start)).all(),
            "fit labels cross calibration boundary",
        )
        require(
            cal.exit_session.lt(pd.Timestamp(partition.evaluation_start)).all(),
            "calibration labels cross evaluation boundary",
        )
        expected = make_model(definitions[sid], protocol)
        for name, value in expected.get_params().items():
            # Pipeline component objects have identity rather than parameter equality.
            if name in {"steps", "scale", "logistic"}:
                continue
            actual = model.get_params().get(name)
            same = actual == value or (
                isinstance(actual, float)
                and isinstance(value, float)
                and np.isnan(actual)
                and np.isnan(value)
            )
            require(same, f"frozen model parameter {name}")
        if family == "logistic":
            x = fit[FEATURE_COLUMNS].to_numpy(float)
            equal(model["scale"].mean_, x.mean(axis=0), "fit-only scaler means")
            equal(model["scale"].var_, x.var(axis=0), "fit-only scaler variance")
            variance, mean = x.var(axis=0), x.mean(axis=0)
            bound = (
                len(x) * np.finfo(float).eps * variance + (len(x) * mean * np.finfo(float).eps) ** 2
            )
            equal(
                model["scale"].scale_,
                np.where(variance <= bound, 1, np.sqrt(variance)),
                "fit-only scaler scale",
            )
            require(int(model["scale"].n_samples_seen_) == len(fit), "scaler fit count")
            require(list(model.feature_names_in_) == FEATURE_COLUMNS, "feature order")
            transformed = (raw[FEATURE_COLUMNS].to_numpy(float) - model["scale"].mean_) / model[
                "scale"
            ].scale_
            margin = transformed @ model["logistic"].coef_[0] + model["logistic"].intercept_[0]
        else:
            require(list(model.feature_names_in_) == FEATURE_COLUMNS, "tree feature order")
            require(
                model.get_booster().num_boosted_rounds() == definitions[sid]["n_estimators"],
                "tree count / forbidden early stopping",
            )
            margin = raw_margin(model, family, raw[FEATURE_COLUMNS])
        base_probability = np.exp(-np.logaddexp(0.0, -margin))
        for method in ("none", "sigmoid"):
            scored = predictions.loc[
                predictions.setting_id.eq(sid)
                & predictions.fold.eq(fold)
                & predictions.method.eq(method)
            ].set_index("event_id")
            if method == "sigmoid" and key not in calibrators:
                require(scored.empty, "missing calibrator")
                continue
            require(scored.index.equals(raw.index), "complete ordered evaluation coverage")
            require(
                scored.family.eq(family).all() and scored.model_id.eq(key).all(), "model provenance"
            )
            require(scored.feature_version.eq(protocol.feature_version).all(), "feature version")
            for column in ("symbol", "signal_session", "entry_session", "exit_session"):
                require(scored[column].equals(raw[column]), f"prediction {column}")
            valid = raw.status.eq("complete") & raw.exit_session.le(
                pd.Timestamp(partition.evaluation_end)
            )
            require(np.array_equal(scored.evaluation_eligible, valid), "evaluation outcome cutoff")
            require(
                scored.loc[~valid, ["label", "net_return"]].isna().all().all(),
                "unresolved outcomes exposed",
            )
            require(
                scored.status.eq(np.where(valid, "complete", "unresolved")).all(), "outcome status"
            )
            equal(scored.loc[valid, "label"], raw.loc[valid, "label"], "outcome labels")
            equal(scored.loc[valid, "net_return"], raw.loc[valid, "net_return"], "outcome returns")
            equal(scored.raw_margin, margin, "raw margin")
            equal(scored.base_probability, base_probability, "base probabilities", tolerance=2e-6)
            equal(scored.constant_probability, fit.label.mean(), "base-fit prevalence")
            require(scored.training_label_end.eq(fit.exit_session.max()).all(), "fit label cutoff")
            probability = base_probability
            if method == "sigmoid":
                calibrator = calibrators[key]
                require(
                    calibrator.C == protocol.calibration.sigmoid_c
                    and calibrator.max_iter == protocol.calibration.sigmoid_max_iter
                    and calibrator.solver == protocol.calibration.sigmoid_solver
                    and calibrator.random_state == protocol.research.random_seed
                    and calibrator.n_features_in_ == 1
                    and calibrator.fit_intercept
                    and calibrator.class_weight is None,
                    "sigmoid configuration",
                )
                probability = np.exp(
                    -np.logaddexp(
                        0.0, -(margin * calibrator.coef_[0, 0] + calibrator.intercept_[0])
                    )
                )
                require(
                    scored.calibration_label_end.eq(cal.exit_session.max()).all(),
                    "calibration cutoff",
                )
                require(scored.calibrator_id.eq(f"sigmoid-{key}").all(), "calibrator provenance")
            else:
                require(
                    scored.calibration_label_end.isna().all()
                    and scored.calibrator_id.eq("none").all(),
                    "uncalibrated provenance",
                )
            equal(scored.probability, probability, "probability arithmetic", tolerance=2e-6)
            require(
                np.isfinite(scored.probability).all() and scored.probability.between(0, 1).all(),
                "probability range",
            )
    candidates, metrics, curves, calibration = summarize_predictions(
        predictions, trials, folds, protocol
    )
    assert_frame_equal(candidates, tables["candidates"])
    assert_frame_equal(curves, tables["pr_curves"])
    assert_frame_equal(calibration, tables["calibration"])
    require(metrics == result.metrics, "saved metrics")
    for sid, method in (
        predictions[["setting_id", "method"]].drop_duplicates().itertuples(index=False, name=None)
    ):
        frame = predictions.loc[predictions.setting_id.eq(sid) & predictions.method.eq(method)]
        groups = [(str(fold), group) for fold, group in frame.groupby("fold")] + [("pooled", frame)]
        for fold, group in groups:
            completed = group.loc[group.evaluation_eligible]
            values = metrics[f"{sid}/{method}"]
            values = values["pooled"] if fold == "pooled" else values["folds"][fold]
            for column, prefix in (("probability", ""), ("constant_probability", "constant_")):
                y, p = completed.label.to_numpy(float), completed[column].to_numpy(float)
                if len(y):
                    equal(values[prefix + "brier_score"], np.mean((p - y) ** 2), "NumPy Brier")
                    if len(np.unique(y)) == 2:
                        equal(values[prefix + "average_precision"], _numpy_ap(y, p), "NumPy AP")
    selection = select_candidates(candidates, protocol)
    for name, value in selection.items():
        if name == "status" and result.selection["status"] in (
            "audit_only",
            "blocked_insufficient_support",
        ):
            continue
        require(result.selection[name] == value, f"selection {name}")
    return {
        "status": "passed",
        "models_checked": len(models),
        "calibrators_checked": len(calibrators),
        "checks": [
            "common-fold support",
            "both purged boundaries",
            "bounded trial inventory",
            "fit-only preprocessing",
            "complete score coverage",
            "outcome masking",
            "model and sigmoid arithmetic",
            "NumPy AP/Brier",
            "frozen selection rules",
            "holdout and portfolio boundary",
        ],
    }
