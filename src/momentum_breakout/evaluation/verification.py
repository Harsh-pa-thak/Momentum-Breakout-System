"""Reconcile temporal membership, fitted statistics, predictions and saved metrics."""

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from momentum_breakout.evaluation.metrics import aggregate_metrics, diagnostic_tables
from momentum_breakout.evaluation.plan import EvaluationPlan
from momentum_breakout.features.core import FEATURE_COLUMNS


def _numpy_ap(labels, scores):
    order = np.argsort(-scores, kind="stable")
    observed, ranked = labels[order], scores[order]
    # Evaluate at the end of each tied-score group, including the final group.
    ends = np.r_[np.flatnonzero(np.diff(ranked)), len(ranked) - 1]
    positive = np.cumsum(observed)[ends]
    recall = positive / observed.sum()
    precision = positive / (ends + 1)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def verify_evaluation(tables: dict, models: dict, metrics: dict, plan: EvaluationPlan) -> dict:
    dataset, membership = tables["dataset"], tables["membership"]
    predictions, trials = tables["predictions"], tables["trials"]

    def require(condition, message):
        if not condition:
            raise ValueError(f"Evaluation verification failed: {message}")

    def equal(left, right, message):
        require(np.allclose(left, right, rtol=1e-10, atol=1e-12), message)

    require(not dataset["event_id"].duplicated().any(), "duplicate development events")
    require(
        dataset["signal_session"].le(pd.Timestamp(plan.development_end)).all(), "holdout events"
    )
    require(
        dataset["signal_session"].ge(pd.Timestamp(plan.training_start)).all(),
        "pre-development events",
    )
    require(set(tables["folds"]["fold"]) == set(map(str, plan.validation_years)), "fold inventory")
    require(
        dataset.empty or set(membership["fold"]) == set(map(str, plan.validation_years)),
        "membership fold inventory",
    )
    require(not predictions.duplicated(["fold", "event_id"]).any(), "duplicate predictions")
    require(
        set(models) == set(trials.loc[trials["status"].eq("completed"), "fold"]), "model inventory"
    )
    require(set(predictions["fold"]) == set(models), "prediction/model inventory")
    if models:
        require(
            int(tables["folds"]["support_status"].eq("usable").sum()) >= plan.minimum_usable_folds,
            "minimum usable folds",
        )
        require(
            not tables["coverage"]["missing_sessions"].sum()
            and not tables["coverage"]["invalid_bars"].sum(),
            "development coverage",
        )
    indexed = dataset.set_index("event_id")
    for year in plan.validation_years:
        fold_id, start, end = str(year), pd.Timestamp(year, 1, 1), pd.Timestamp(year, 12, 31)
        assigned = membership.loc[membership["fold"].eq(fold_id)].set_index("event_id")
        require(set(assigned.index) == set(indexed.index), "missing membership rows")
        train_ids = assigned.index[assigned["role"].eq("train")]
        train = indexed.loc[train_ids]
        # These inequalities are checked directly, independently of assign_folds.
        require(train["signal_session"].lt(start).all(), "future training signals")
        require(train["exit_session"].lt(start).all(), "training label overlap")
        require(
            train["feature_eligible"].all() and train["status"].eq("complete").all(),
            "unavailable training observations",
        )
        overlap = (
            indexed["signal_session"].lt(start)
            & indexed["feature_eligible"]
            & indexed["exit_session"].ge(start)
        )
        require(
            set(assigned.index[assigned["role"].eq("purged")]) == set(indexed.index[overlap]),
            "label overlap purging",
        )
        expected_validation = indexed.index[
            indexed["signal_session"].between(start, end) & indexed["feature_eligible"]
        ]
        require(
            set(assigned.index[assigned["role"].eq("validation")]) == set(expected_validation),
            "shared market-date validation boundaries",
        )
        if fold_id not in models:
            continue
        model = models[fold_id]
        scored = predictions.loc[predictions["fold"].eq(fold_id)].set_index("event_id")
        require(set(scored.index) == set(expected_validation), "missing validation predictions")
        raw = indexed.loc[scored.index]
        valid = raw["status"].eq("complete") & raw["exit_session"].le(end)
        require(
            scored["evaluation_eligible"].equals(valid.rename("evaluation_eligible")),
            "validation outcome cutoff",
        )
        require(
            scored.loc[~valid, ["label", "net_return"]].isna().all().all(),
            "unresolved outcomes exposed",
        )
        equal(scored.loc[valid, "label"], raw.loc[valid, "label"], "validation labels")
        equal(scored.loc[valid, "net_return"], raw.loc[valid, "net_return"], "validation returns")
        x = train[FEATURE_COLUMNS].to_numpy(dtype=float)
        mean, variance = x.mean(axis=0), x.var(axis=0, ddof=0)
        equal(model["scale"].mean_, mean, "training-only scaler means")
        equal(model["scale"].var_, variance, "training-only scaler variance")
        error_bound = (
            len(x) * np.finfo(float).eps * variance + (len(x) * mean * np.finfo(float).eps) ** 2
        )
        scale = np.where(variance <= error_bound, 1.0, np.sqrt(variance))
        equal(model["scale"].scale_, scale, "training-only scaler scale")
        require(int(model["scale"].n_samples_seen_) == len(train), "scaler sample count")
        require(list(model.feature_names_in_) == FEATURE_COLUMNS, "feature order")
        require(
            model["logistic"].C == plan.logistic_c
            and model["logistic"].max_iter == plan.logistic_max_iter,
            "logistic setting",
        )
        transformed = (raw[FEATURE_COLUMNS].to_numpy(dtype=float) - model["scale"].mean_) / model[
            "scale"
        ].scale_
        margin = transformed @ model["logistic"].coef_[0] + model["logistic"].intercept_[0]
        probability = 1 / (1 + np.exp(-np.clip(margin, -700, 700)))
        equal(scored["raw_margin"], margin, "logistic margins")
        equal(scored["probability"], probability, "logistic probabilities")
        equal(scored["constant_probability"], float(train["label"].mean()), "training prevalence")
        require(
            scored["training_label_end"].eq(train["exit_session"].max()).all(),
            "training cutoff provenance",
        )
    require(aggregate_metrics(predictions) == metrics, "probability metrics")
    groups = [(str(fold), frame) for fold, frame in predictions.groupby("fold", sort=True)]
    if not predictions.empty:
        groups.append(("pooled", predictions))
    for name, frame in groups:
        complete = frame.loc[frame["evaluation_eligible"]]
        labels = complete["label"].to_numpy(dtype=float)
        expected = metrics["pooled"] if name == "pooled" else metrics["folds"][name]
        for column, prefix in (("probability", ""), ("constant_probability", "constant_")):
            scores = complete[column].to_numpy(dtype=float)
            equal(
                expected[prefix + "brier_score"],
                np.mean((scores - labels) ** 2),
                "NumPy Brier score",
            )
            if len(np.unique(labels)) == 2:
                equal(
                    expected[prefix + "average_precision"],
                    _numpy_ap(labels, scores),
                    "NumPy average precision",
                )
    curves, calibration = diagnostic_tables(predictions)
    assert_frame_equal(curves, tables["pr_curves"])
    assert_frame_equal(calibration, tables["calibration"])
    return {
        "status": "passed",
        "folds_checked": len(plan.validation_years),
        "models_checked": len(models),
        "checks": [
            "development-only events",
            "market-date boundaries",
            "label overlap purging",
            "training-only scaler statistics",
            "complete score coverage",
            "validation outcome cutoffs",
            "NumPy logistic arithmetic",
            "constant comparator",
            "AP and Brier metrics",
            "PR/calibration tables",
        ],
    }
