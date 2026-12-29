"""Event-time splitting across every stock; a row-count gap is never used."""

import pandas as pd

from momentum_breakout.evaluation.plan import EvaluationPlan
from momentum_breakout.evaluation.schema import normalize_dates


def assign_folds(dataset: pd.DataFrame, plan: EvaluationPlan) -> pd.DataFrame:
    if dataset["event_id"].duplicated().any():
        raise ValueError("Fold assignment requires unique event IDs.")
    if dataset["signal_session"].ge(pd.Timestamp(plan.holdout_start)).any():
        raise ValueError("Holdout events cannot enter development folds.")
    records = []
    for year in plan.validation_years:
        start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year, 12, 31)
        frame = dataset[
            ["event_id", "symbol", "signal_session", "entry_session", "exit_session"]
        ].copy()
        frame["fold"] = str(year)
        frame["training_start"] = pd.Timestamp(plan.training_start)
        frame["validation_start"], frame["validation_end"] = start, end
        frame["role"], frame["reason"] = "excluded", "outside_fold"
        in_history = dataset["signal_session"].ge(pd.Timestamp(plan.training_start))
        train_time = in_history & dataset["signal_session"].lt(start)
        validation_time = dataset["signal_session"].between(start, end)
        eligible = dataset["feature_eligible"]
        complete = dataset["status"].eq("complete") & dataset["label"].notna()
        frame.loc[(train_time | validation_time) & ~eligible, "reason"] = "feature_ineligible"
        overlap = train_time & eligible & dataset["exit_session"].ge(start)
        frame.loc[overlap, ["role", "reason"]] = ["purged", "label_overlaps_validation"]
        available = train_time & eligible & dataset["exit_session"].lt(start)
        frame.loc[available & ~complete, "reason"] = "training_outcome_unresolved"
        frame.loc[available & complete, ["role", "reason"]] = ["train", "training_label_available"]
        validation = validation_time & eligible
        frame.loc[validation, ["role", "reason"]] = ["validation", "horizon_after_validation_end"]
        valid_outcome = validation & complete & dataset["exit_session"].le(end)
        frame.loc[valid_outcome, "reason"] = "complete_validation_outcome"
        missing = validation & dataset["exit_session"].le(end) & ~complete
        frame.loc[missing, "reason"] = "validation_outcome_unresolved"
        frame["evaluation_eligible"] = valid_outcome
        records.append(frame)
    return normalize_dates(pd.concat(records, ignore_index=True))
