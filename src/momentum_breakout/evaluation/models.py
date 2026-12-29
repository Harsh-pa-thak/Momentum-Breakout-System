"""Fit one unchanged C=1 setting per usable fold; never fit an uploaded scoring run."""

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from momentum_breakout.evaluation.plan import EvaluationPlan
from momentum_breakout.evaluation.schema import normalize_dates
from momentum_breakout.features.core import FEATURE_COLUMNS

PREDICTION_COLUMNS = [
    "fold",
    "event_id",
    "symbol",
    "signal_session",
    "entry_session",
    "exit_session",
    "status",
    "reason",
    "evaluation_eligible",
    "label",
    "net_return",
    "probability",
    "raw_margin",
    "constant_probability",
    "training_label_end",
    "model_id",
    "feature_version",
    "calibrator_id",
]


def empty_predictions():
    dates = {"signal_session", "entry_session", "exit_session", "training_label_end"}
    numbers = {"label", "net_return", "probability", "raw_margin", "constant_probability"}
    return pd.DataFrame(
        {
            name: pd.Series(
                dtype=(
                    "datetime64[ns]"
                    if name in dates
                    else "float64"
                    if name in numbers
                    else "bool"
                    if name == "evaluation_eligible"
                    else "str"
                )
            )
            for name in PREDICTION_COLUMNS
        }
    )


def fit_folds(
    dataset,
    membership,
    folds,
    plan: EvaluationPlan,
    *,
    random_seed: int,
    attempt_id: str,
    block_reason: str | None = None,
    record_trial=lambda record: None,
):
    indexed = dataset.set_index("event_id")
    models, predictions, trials = {}, [], []
    for row in folds.itertuples(index=False):
        fold_id = row.fold
        trial = {
            "fold": fold_id,
            "status": "started",
            "error": None,
            "training_events": row.training_events,
            "validation_scored": row.validation_scored,
        }
        if row.support_status != "usable" or block_reason:
            trial.update(
                status="skipped_insufficient_support"
                if row.support_status != "usable"
                else "not_run",
                error=row.support_reasons or block_reason,
            )
            record_trial(trial)
            trials.append(trial)
            continue
        record_trial(trial)
        assigned = membership.loc[membership["fold"].eq(fold_id)].set_index("event_id")
        train = indexed.loc[assigned.index[assigned["role"].eq("train")]]
        scored = indexed.loc[assigned.index[assigned["role"].eq("validation")]]
        model = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "logistic",
                    LogisticRegression(
                        C=plan.logistic_c, max_iter=plan.logistic_max_iter, random_state=random_seed
                    ),
                ),
            ]
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(train[FEATURE_COLUMNS], train["label"].astype(int))
            probability = model.predict_proba(scored[FEATURE_COLUMNS])[:, 1]
            margin = model.decision_function(scored[FEATURE_COLUMNS])
            if not np.isfinite(probability).all() or not np.isfinite(margin).all():
                raise ValueError("Model produced nonfinite predictions.")
        except Exception as error:
            # Failures are visible trials, never silently discarded successful searches.
            trial.update(status="failed", error=f"{type(error).__name__}: {error}")
            record_trial(trial)
            trials.append(trial)
            continue
        valid = assigned.loc[scored.index, "evaluation_eligible"]
        frame = scored[["symbol", "signal_session", "entry_session", "exit_session"]].copy()
        frame["fold"] = fold_id
        frame["evaluation_eligible"] = valid
        frame["status"] = np.where(valid, "complete", "unresolved")
        frame["reason"] = assigned.loc[scored.index, "reason"]
        frame["label"] = scored["label"].astype(float).where(valid)
        frame["net_return"] = scored["net_return"].astype(float).where(valid)
        frame["probability"], frame["raw_margin"] = probability, margin
        frame["constant_probability"] = float(train["label"].mean())
        frame["training_label_end"] = train["exit_session"].max()
        frame["model_id"] = f"logistic-C1-development-{fold_id}-{attempt_id}"
        frame["feature_version"], frame["calibrator_id"] = "1", "none"
        predictions.append(frame.reset_index()[PREDICTION_COLUMNS])
        models[fold_id] = model
        trial.update(status="completed")
        record_trial(trial)
        trials.append(trial)
    return (
        normalize_dates(pd.concat(predictions, ignore_index=True))
        if predictions
        else empty_predictions(),
        pd.DataFrame(trials),
        models,
    )
