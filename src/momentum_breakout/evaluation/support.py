"""Counts and descriptive development EDA, computed before any model fitting."""

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from momentum_breakout.config import ResearchConfig
from momentum_breakout.evaluation.plan import EvaluationPlan
from momentum_breakout.evaluation.schema import normalize_dates
from momentum_breakout.evaluation.splits import assign_folds
from momentum_breakout.features.core import FEATURE_COLUMNS, build_features
from momentum_breakout.labels.outcomes import build_labels
from momentum_breakout.signals.breakouts import detect_breakouts


def development_dataset(bars, config: ResearchConfig, plan: EvaluationPlan):
    # Slice BEFORE detection, features, labels or statistics: reserved prices cannot
    # affect the audit or fit, even when the input file also contains 2024–2025.
    development = bars.loc[bars["session"].le(pd.Timestamp(plan.development_end))].copy()
    if development.empty:
        raise ValueError("No bars in the development window.")
    events = detect_breakouts(development, config)
    warmup_count = int(events["signal_session"].lt(pd.Timestamp(plan.training_start)).sum())
    events = events.loc[events["signal_session"].ge(pd.Timestamp(plan.training_start))].copy()
    features = build_features(development, events, config)
    labels = build_labels(development, events, config, cutoff=pd.Timestamp(plan.development_end))
    dataset = features.merge(labels, on="event_id", validate="one_to_one")
    return development, normalize_dates(dataset), warmup_count


def _counts(frame: pd.DataFrame, cutoff: pd.Timestamp) -> dict:
    eligible = frame["feature_eligible"]
    complete = eligible & frame["status"].eq("complete") & frame["exit_session"].le(cutoff)
    outcomes = frame.loc[complete, "label"]
    return {
        "raw_events": len(frame),
        "feature_eligible": int(eligible.sum()),
        "feature_ineligible": int((~eligible).sum()),
        "complete_outcomes": int(complete.sum()),
        "unresolved_outcomes": int((eligible & ~complete).sum()),
        "positive": int(outcomes.eq(1).sum()),
        "negative": int(outcomes.eq(0).sum()),
        "positive_rate": float(outcomes.mean()) if len(outcomes) else np.nan,
    }


def support_tables(bars, dataset, config: ResearchConfig, plan: EvaluationPlan) -> dict:
    years = range(plan.training_start.year, plan.development_end.year + 1)
    symbols = sorted(config.data.universe)
    yearly, symbol_year, coverage = [], [], []
    calendar = xcals.get_calendar(
        config.data.calendar,
        start=pd.Timestamp(plan.training_start) - pd.Timedelta(days=7),
        end=pd.Timestamp(plan.development_end) + pd.Timedelta(days=7),
    )
    for year in years:
        start = max(pd.Timestamp(year, 1, 1), pd.Timestamp(plan.training_start))
        end = min(pd.Timestamp(year, 12, 31), pd.Timestamp(plan.development_end))
        sample = dataset.loc[dataset["signal_session"].between(start, end)]
        yearly.append({"year": year, **_counts(sample, end)})
        expected = calendar.sessions_in_range(start, end)
        year_bars = bars.loc[bars["session"].between(start, end)]
        for symbol in [*symbols, config.data.benchmark]:
            stock = year_bars.loc[year_bars["symbol"].eq(symbol)]
            actual = pd.DatetimeIndex(stock["session"])
            coverage.append(
                {
                    "year": year,
                    "symbol": symbol,
                    "benchmark": symbol == config.data.benchmark,
                    "expected_sessions": len(expected),
                    "observed_sessions": len(stock),
                    "missing_sessions": len(expected.difference(actual)),
                    "invalid_bars": int((~stock["bar_valid"]).sum()),
                    "first_session": stock["session"].min(),
                    "last_session": stock["session"].max(),
                }
            )
            if symbol != config.data.benchmark:
                symbol_year.append(
                    {
                        "year": year,
                        "symbol": symbol,
                        **_counts(sample.loc[sample["symbol"].eq(symbol)], end),
                    }
                )
    membership = assign_folds(dataset, plan)
    indexed = dataset.set_index("event_id")
    folds = []
    for year in plan.validation_years:
        fold = membership.loc[membership["fold"].eq(str(year))]
        train = indexed.loc[fold.loc[fold["role"].eq("train"), "event_id"]]
        validation = indexed.loc[fold.loc[fold["evaluation_eligible"], "event_id"]]
        train_counts, val_counts = train["label"].value_counts(), validation["label"].value_counts()
        reasons = []
        if len(train) < plan.minimum_training_events:
            reasons.append("too_few_training_events")
        if any(train_counts.get(label, 0) < plan.minimum_training_per_class for label in (0, 1)):
            reasons.append("insufficient_training_class_support")
        if len(validation) < plan.minimum_validation_events:
            reasons.append("too_few_validation_events")
        if any(val_counts.get(label, 0) < plan.minimum_validation_per_class for label in (0, 1)):
            reasons.append("insufficient_validation_class_support")
        folds.append(
            {
                "fold": str(year),
                "training_start": pd.Timestamp(plan.training_start),
                "validation_start": pd.Timestamp(year, 1, 1),
                "validation_end": pd.Timestamp(year, 12, 31),
                "training_events": len(train),
                "training_negative": int(train_counts.get(0, 0)),
                "training_positive": int(train_counts.get(1, 0)),
                "training_label_end": train["exit_session"].max(),
                "purged_events": int(fold["role"].eq("purged").sum()),
                "validation_scored": int(fold["role"].eq("validation").sum()),
                "validation_complete": len(validation),
                "validation_unresolved": int(
                    (fold["role"].eq("validation") & ~fold["evaluation_eligible"]).sum()
                ),
                "validation_negative": int(val_counts.get(0, 0)),
                "validation_positive": int(val_counts.get(1, 0)),
                "training_prevalence": float(train["label"].mean()) if len(train) else np.nan,
                "validation_prevalence": float(validation["label"].mean())
                if len(validation)
                else np.nan,
                "support_status": "usable" if not reasons else "insufficient_support",
                "support_reasons": "; ".join(reasons),
            }
        )
    features = dataset.loc[dataset["feature_eligible"], FEATURE_COLUMNS]
    completed = dataset.loc[dataset["feature_eligible"] & dataset["status"].eq("complete")]
    profiles = []
    for name in FEATURE_COLUMNS:
        values = features[name]
        all_values = dataset[name]
        profiles.append(
            {
                "feature": name,
                "raw_missing": int(all_values.isna().sum()),
                "raw_nonfinite": int((~np.isfinite(all_values)).sum()),
                "eligible_observations": len(values),
                "mean": values.mean(),
                "std": values.std(ddof=1),
                "min": values.min(),
                "p05": values.quantile(0.05),
                "p25": values.quantile(0.25),
                "median": values.median(),
                "p75": values.quantile(0.75),
                "p95": values.quantile(0.95),
                "max": values.max(),
                "development_label_correlation": (
                    completed[name].corr(completed["label"])
                    if completed[name].nunique() > 1 and completed["label"].nunique() > 1
                    else np.nan
                ),
            }
        )
    clustering = pd.DataFrame(
        {"signal_session": calendar.sessions_in_range(plan.training_start, plan.development_end)}
    )
    counts = dataset.groupby("signal_session").agg(
        raw_events=("event_id", "size"), eligible_events=("feature_eligible", "sum")
    )
    clustering = clustering.merge(counts, on="signal_session", how="left").fillna(0)
    clustering[["raw_events", "eligible_events"]] = clustering[
        ["raw_events", "eligible_events"]
    ].astype(int)
    tables = {
        "year_support": pd.DataFrame(yearly),
        "symbol_support": pd.DataFrame(symbol_year),
        "coverage": pd.DataFrame(coverage),
        "folds": pd.DataFrame(folds),
        "membership": membership,
        "feature_profile": pd.DataFrame(profiles),
        "feature_correlations": features.corr().rename_axis("feature").reset_index(),
        "clustering": clustering,
    }
    return {name: normalize_dates(frame) for name, frame in tables.items()}
