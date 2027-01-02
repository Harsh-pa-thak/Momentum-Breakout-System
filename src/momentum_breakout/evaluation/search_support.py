"""Preflight the frozen fit/calibration/evaluation partitions before any fitting."""

import numpy as np
import pandas as pd

from momentum_breakout.evaluation.protocol import ResearchProtocol
from momentum_breakout.evaluation.schema import normalize_dates
from momentum_breakout.features.core import FEATURE_COLUMNS


def search_support(dataset: pd.DataFrame, protocol: ResearchProtocol):
    plan = protocol.development
    if dataset["event_id"].duplicated().any():
        raise ValueError("Search requires unique event IDs.")
    if (
        not dataset["signal_session"]
        .between(pd.Timestamp(plan.training_start), pd.Timestamp(plan.development_end))
        .all()
    ):
        raise ValueError("Search accepts development events only; holdout is reserved.")
    eligible = dataset["feature_eligible"]
    if not np.isfinite(dataset.loc[eligible, FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Eligible features must be finite; no imputation is allowed.")
    complete = dataset["status"].eq("complete") & dataset["label"].notna()
    if not dataset.loc[complete, "label"].isin([0, 1]).all():
        raise ValueError("Completed labels must be binary.")
    assignments, folds = [], []
    for partition in protocol.partitions:
        if partition.name == "final":
            continue
        fit_start, fit_end = pd.Timestamp(partition.fit_start), pd.Timestamp(partition.fit_end)
        cal_start = pd.Timestamp(partition.calibration_start)
        cal_end = pd.Timestamp(partition.calibration_end)
        start, end = (
            pd.Timestamp(partition.evaluation_start),
            pd.Timestamp(partition.evaluation_end),
        )
        fit_time = dataset["signal_session"].between(fit_start, fit_end)
        cal_time = dataset["signal_session"].between(cal_start, cal_end)
        eval_time = dataset["signal_session"].between(start, end)
        roles = pd.Series("excluded", index=dataset.index)
        fit = fit_time & eligible & complete & dataset["exit_session"].lt(cal_start)
        cal = cal_time & eligible & complete & dataset["exit_session"].lt(start)
        fit_purge = fit_time & eligible & dataset["exit_session"].ge(cal_start)
        cal_purge = cal_time & eligible & dataset["exit_session"].ge(start)
        roles.loc[fit], roles.loc[cal] = "fit", "calibration"
        roles.loc[fit_purge], roles.loc[cal_purge] = "purged_fit", "purged_calibration"
        roles.loc[eval_time & eligible] = "evaluation"
        valid = eval_time & eligible & complete & dataset["exit_session"].le(end)
        assignment = dataset[["event_id"]].copy()
        assignment["fold"], assignment["role"] = partition.name, roles
        assignment["evaluation_eligible"] = valid
        assignments.append(assignment)
        row = {"fold": partition.name, **partition.model_dump(exclude={"name"})}
        reasons, calibration_reasons = [], []
        for role, mask, minimum, per_class, errors in (
            ("fit", fit, plan.minimum_training_events, plan.minimum_training_per_class, reasons),
            (
                "calibration",
                cal,
                protocol.calibration.minimum_events,
                protocol.calibration.minimum_per_class,
                calibration_reasons,
            ),
            (
                "evaluation",
                valid,
                plan.minimum_validation_events,
                plan.minimum_validation_per_class,
                reasons,
            ),
        ):
            labels = dataset.loc[mask, "label"]
            counts = labels.value_counts()
            row.update(
                {
                    f"{role}_events": len(labels),
                    f"{role}_negative": int(counts.get(0, 0)),
                    f"{role}_positive": int(counts.get(1, 0)),
                    f"{role}_label_end": dataset.loc[mask, "exit_session"].max(),
                }
            )
            if len(labels) < minimum:
                errors.append(f"too_few_{role}_events")
            if any(counts.get(label, 0) < per_class for label in (0, 1)):
                errors.append(f"insufficient_{role}_class_support")
        row.update(
            {
                "fit_purged": int(fit_purge.sum()),
                "calibration_purged": int(cal_purge.sum()),
                "evaluation_scored": int((eval_time & eligible).sum()),
                "evaluation_unresolved": int((eval_time & eligible & ~valid).sum()),
                "support_status": "usable" if not reasons else "insufficient_support",
                "support_reasons": "; ".join(reasons),
                "calibration_support": not calibration_reasons,
                "calibration_reasons": "; ".join(calibration_reasons),
            }
        )
        folds.append(row)
    folds = pd.DataFrame(folds)
    for column in [name for name in folds if name.endswith(("_start", "_end"))]:
        folds[column] = pd.to_datetime(folds[column])
    return normalize_dates(pd.concat(assignments, ignore_index=True)), normalize_dates(folds)
