"""Descriptive OOS probability metrics; AP uses non-interpolated average precision."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve


def probability_metrics(predictions: pd.DataFrame) -> dict:
    complete = predictions.loc[predictions["evaluation_eligible"]]
    if complete.empty:
        return {
            "events": 0,
            "prevalence": None,
            "average_precision": None,
            "constant_average_precision": None,
            "brier_score": None,
            "constant_brier_score": None,
        }
    labels = complete["label"].astype(int)
    both_classes = labels.nunique() == 2
    return {
        "events": len(complete),
        "prevalence": float(labels.mean()),
        "average_precision": float(average_precision_score(labels, complete["probability"]))
        if both_classes
        else None,
        "constant_average_precision": float(
            average_precision_score(labels, complete["constant_probability"])
        )
        if both_classes
        else None,
        "brier_score": float(brier_score_loss(labels, complete["probability"])),
        "constant_brier_score": float(brier_score_loss(labels, complete["constant_probability"])),
    }


def aggregate_metrics(predictions: pd.DataFrame) -> dict:
    folds = {
        str(fold): probability_metrics(frame)
        for fold, frame in predictions.groupby("fold", sort=True)
    }
    names = (
        "average_precision",
        "constant_average_precision",
        "brier_score",
        "constant_brier_score",
    )
    macro = {
        name: float(np.mean([value[name] for value in folds.values()]))
        if folds and all(value[name] is not None for value in folds.values())
        else None
        for name in names
    }
    return {
        "folds": folds,
        "pooled": probability_metrics(predictions),
        "macro": {"folds": len(folds), **macro},
    }


def diagnostic_tables(
    predictions: pd.DataFrame, *, model_name="logistic"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    curves, calibration = [], []
    groups = [(str(fold), frame) for fold, frame in predictions.groupby("fold", sort=True)]
    if not predictions.empty:
        groups.append(("pooled", predictions))
    for fold, frame in groups:
        complete = frame.loc[frame["evaluation_eligible"]]
        labels = complete["label"].astype(int)
        for name, column in ((model_name, "probability"), ("constant", "constant_probability")):
            if labels.nunique() == 2:
                precision, recall, thresholds = precision_recall_curve(labels, complete[column])
                curves.extend(
                    {"fold": fold, "model": name, "precision": p, "recall": r, "threshold": t}
                    for p, r, t in zip(precision, recall, np.r_[thresholds, np.nan], strict=True)
                )
            # Fixed equal-width bins, including empty bins and an inclusive final edge.
            bins = np.minimum((complete[column].to_numpy() * 10).astype(int), 9)
            for index in range(10):
                rows = complete.loc[bins == index]
                calibration.append(
                    {
                        "fold": fold,
                        "model": name,
                        "bin": index,
                        "lower": index / 10,
                        "upper": (index + 1) / 10,
                        "count": len(rows),
                        "mean_probability": rows[column].mean() if len(rows) else np.nan,
                        "positive_rate": rows["label"].mean() if len(rows) else np.nan,
                    }
                )
    return (
        pd.DataFrame(curves, columns=["fold", "model", "precision", "recall", "threshold"]),
        pd.DataFrame(
            calibration,
            columns=[
                "fold",
                "model",
                "bin",
                "lower",
                "upper",
                "count",
                "mean_probability",
                "positive_rate",
            ],
        ),
    )
