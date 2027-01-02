"""Bounded development search; stops before trade thresholds and portfolio comparisons."""

import warnings
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from momentum_breakout.evaluation.metrics import aggregate_metrics, diagnostic_tables
from momentum_breakout.evaluation.models import PREDICTION_COLUMNS, empty_predictions
from momentum_breakout.evaluation.protocol import ResearchProtocol
from momentum_breakout.evaluation.schema import normalize_dates
from momentum_breakout.evaluation.search_support import search_support
from momentum_breakout.evaluation.tree import CPUBoosterClassifier
from momentum_breakout.features.core import FEATURE_COLUMNS

SEARCH_COLUMNS = [
    *PREDICTION_COLUMNS,
    "setting_id",
    "family",
    "method",
    "base_probability",
    "calibration_label_end",
]
TRIAL_COLUMNS = ["setting_id", "family", "fold", "stage", "status", "error"]
XGBOOST_VERSION = "3.1.3"


@dataclass
class SearchResult:
    tables: dict[str, pd.DataFrame]
    models: dict
    calibrators: dict
    metrics: dict
    selection: dict


def settings(protocol: ResearchProtocol):
    return [
        {"setting_id": f"logistic-{i:02}", "family": "logistic", "order": i, "C": c}
        for i, c in enumerate(protocol.search.logistic_c, 1)
    ] + [
        {"setting_id": f"xgboost-{i:02}", "family": "xgboost", "order": i, **setting.model_dump()}
        for i, setting in enumerate(protocol.search.tree_settings, 1)
    ]


def make_model(setting, protocol):
    search, seed = protocol.search, protocol.research.random_seed
    if setting["family"] == "logistic":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "logistic",
                    LogisticRegression(
                        C=setting["C"],
                        solver=search.logistic_solver,
                        max_iter=search.logistic_max_iter,
                        random_state=seed,
                    ),
                ),
            ]
        )
    try:
        if version("xgboost-cpu") != XGBOOST_VERSION:
            raise ValueError(f"CPU XGBoost must be pinned to {XGBOOST_VERSION}.")
        from xgboost import XGBClassifier
    except (ImportError, PackageNotFoundError) as error:
        raise ValueError(
            f"CPU XGBoost is unavailable. Install and lock xgboost-cpu=={XGBOOST_VERSION}."
        ) from error
    estimator = XGBClassifier(
        max_depth=setting["max_depth"],
        learning_rate=setting["learning_rate"],
        n_estimators=setting["n_estimators"],
        objective=search.tree_objective,
        tree_method=search.tree_method,
        device="cpu",
        n_jobs=search.tree_n_jobs,
        subsample=search.tree_subsample,
        colsample_bytree=search.tree_colsample_bytree,
        min_child_weight=search.tree_min_child_weight,
        reg_lambda=search.tree_reg_lambda,
        reg_alpha=search.tree_reg_alpha,
        gamma=search.tree_gamma,
        scale_pos_weight=search.tree_scale_pos_weight,
        random_state=seed,
    )
    return CPUBoosterClassifier(estimator)


def raw_margin(model, family, features):
    return np.asarray(
        model.decision_function(features)
        if family == "logistic"
        else model.predict(features, output_margin=True),
        dtype=float,
    )


def _fit(model, x, y):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, y.astype(int))
    return model


def _finite(values, *, probabilities=False):
    if not np.isfinite(values).all() or (
        probabilities and ((values < 0).any() or (values > 1).any())
    ):
        raise ValueError("Nonfinite margin or invalid probability.")


def select_candidates(candidates: pd.DataFrame, protocol: ResearchProtocol) -> dict:
    """Only complete common-fold candidates participate; ties follow the frozen order."""
    tolerance = protocol.search.tie_tolerance
    chosen = {}

    def better(candidate, incumbent):
        if incumbent is None:
            return True
        difference = candidate["macro_ap_lift"] - incumbent["macro_ap_lift"]
        if abs(difference) > tolerance:
            return difference > 0
        difference = candidate["macro_brier"] - incumbent["macro_brier"]
        return difference < -tolerance

    for family in ("logistic", "xgboost"):
        winner = None
        for setting in [item for item in settings(protocol) if item["family"] == family]:
            variants = candidates.loc[
                candidates.setting_id.eq(setting["setting_id"]) & candidates.eligible
            ].set_index("method")
            if "none" not in variants.index:
                continue
            method = "none"
            if "sigmoid" in variants.index and (
                variants.loc["sigmoid", "macro_brier"]
                < variants.loc["none", "macro_brier"] - tolerance
            ):
                method = "sigmoid"
            row = variants.loc[method].to_dict() | {"method": method}
            if better(row, winner):
                winner = row
        if winner is not None:
            chosen[family] = {
                name: winner[name]
                for name in ("setting_id", "method", "macro_ap_lift", "macro_brier")
            }
    primary = None
    if len(chosen) == 2:
        primary = "xgboost" if better(chosen["xgboost"], chosen["logistic"]) else "logistic"
    return {
        "status": "models_selected" if len(chosen) == 2 else "blocked_missing_family",
        "families": chosen,
        "primary_family": primary,
        "threshold_status": "pending_portfolio_comparisons",
        "final_evaluation_ready": False,
        "holdout_used": False,
    }


def summarize_predictions(predictions, trials, folds, protocol):
    common = set(folds.loc[folds.support_status.eq("usable"), "fold"])
    rows, metrics, curves, reliability = [], {}, [], []
    for setting in settings(protocol):
        sid = setting["setting_id"]
        for method in protocol.calibration.methods:
            frame = predictions.loc[predictions.setting_id.eq(sid) & predictions.method.eq(method)]
            stages = ["base"] + (["sigmoid"] if method == "sigmoid" else [])
            terminal = trials.loc[
                trials.setting_id.eq(sid) & trials.fold.isin(common) & trials.stage.isin(stages)
            ]
            eligible = (
                len(common) >= protocol.development.minimum_usable_folds
                and set(frame.fold) == common
                and len(terminal) == len(common) * len(stages)
                and terminal.status.eq("completed").all()
            )
            calculated = aggregate_metrics(frame)
            key = f"{sid}/{method}"
            metrics[key] = calculated
            fold_values = list(calculated["folds"].values())
            lift = (
                float(
                    np.mean(
                        [value["average_precision"] - value["prevalence"] for value in fold_values]
                    )
                )
                if fold_values and all(v["average_precision"] is not None for v in fold_values)
                else None
            )
            eligible = bool(eligible and lift is not None)
            rows.append(
                {
                    "setting_id": sid,
                    "family": setting["family"],
                    "order": setting["order"],
                    "method": method,
                    "eligible": eligible,
                    "completed_folds": len(calculated["folds"]),
                    "required_folds": len(common),
                    "macro_ap_lift": lift,
                    "macro_brier": calculated["macro"]["brier_score"],
                    "reason": "" if eligible else "incomplete_or_unsupported_common_folds",
                }
            )
            pr, calibration = diagnostic_tables(frame, model_name=setting["family"])
            for table, collection in ((pr, curves), (calibration, reliability)):
                table["setting_id"], table["method"] = sid, method
                collection.append(table)
    diagnostics = [pd.concat(tables, ignore_index=True) for tables in (curves, reliability)]
    for table in diagnostics:
        for name in ("fold", "model", "setting_id", "method"):
            table[name] = table[name].astype("str")
        for name in table.columns.difference(["fold", "model", "setting_id", "method"]):
            table[name] = table[name].astype("int64" if name in ("bin", "count") else "float64")
    return pd.DataFrame(rows), metrics, *diagnostics


def run_search(
    dataset: pd.DataFrame,
    protocol: ResearchProtocol,
    *,
    audit_only=False,
    blockers=(),
    record_trial=lambda record: None,
    progress=lambda message: None,
) -> SearchResult:
    membership, folds = search_support(dataset, protocol)
    common = folds.loc[folds.support_status.eq("usable"), "fold"].tolist()
    blockers = list(blockers)
    if len(common) < protocol.development.minimum_usable_folds:
        blockers.append("fewer_than_minimum_usable_folds")
    sigmoid_enabled = bool(common) and bool(
        folds.loc[folds.fold.isin(common), "calibration_support"].all()
    )
    models, calibrators, predictions, trials = {}, {}, [], []
    indexed = dataset.set_index("event_id")

    def record(setting, fold, stage, status, error=None):
        row = {
            "setting_id": setting["setting_id"],
            "family": setting["family"],
            "fold": fold,
            "stage": stage,
            "status": status,
            "error": error,
        }
        record_trial(row.copy())
        if status != "started":
            trials.append(row)

    for setting in settings(protocol):
        sid, family = setting["setting_id"], setting["family"]
        for fold in folds.fold:
            if audit_only or blockers or fold not in common:
                reason = "audit_only" if audit_only else "; ".join(blockers) or "fold_support"
                for stage in ("base", "sigmoid"):
                    record(setting, fold, stage, "skipped", reason)
                continue
            assigned = membership.loc[membership.fold.eq(fold)].set_index("event_id")
            fit, cal, scored = [
                indexed.loc[assigned.index[assigned.role.eq(role)]]
                for role in ("fit", "calibration", "evaluation")
            ]
            key = f"{sid}__{fold}"
            progress(f"{sid} · {fold}: fitting base model on {len(fit)} purged events.")
            record(setting, fold, "base", "started")
            try:
                model = _fit(make_model(setting, protocol), fit[FEATURE_COLUMNS], fit["label"])
                margin = raw_margin(model, family, scored[FEATURE_COLUMNS])
                probability = np.asarray(model.predict_proba(scored[FEATURE_COLUMNS])[:, 1], float)
                _finite(margin)
                _finite(probability, probabilities=True)
            except Exception as error:
                record(setting, fold, "base", "failed", f"{type(error).__name__}: {error}")
                record(setting, fold, "sigmoid", "skipped", "base_fit_failed")
                continue
            models[key] = model
            record(setting, fold, "base", "completed")
            valid = assigned.loc[scored.index, "evaluation_eligible"]
            frame = scored[["symbol", "signal_session", "entry_session", "exit_session"]].copy()
            frame["fold"], frame["evaluation_eligible"] = fold, valid
            frame["status"] = np.where(valid, "complete", "unresolved")
            frame["reason"] = np.where(valid, "complete_evaluation_outcome", "outcome_unresolved")
            frame["label"] = scored["label"].astype(float).where(valid)
            frame["net_return"] = scored["net_return"].astype(float).where(valid)
            frame["probability"], frame["base_probability"] = probability, probability
            frame["raw_margin"], frame["constant_probability"] = margin, float(fit["label"].mean())
            frame["training_label_end"] = fit["exit_session"].max()
            frame["calibration_label_end"] = pd.NaT
            frame["model_id"], frame["feature_version"] = key, protocol.feature_version
            frame["calibrator_id"], frame["method"] = "none", "none"
            frame["setting_id"], frame["family"] = sid, family
            predictions.append(frame.reset_index()[SEARCH_COLUMNS])
            if not sigmoid_enabled:
                record(
                    setting, fold, "sigmoid", "skipped", "globally_insufficient_calibration_support"
                )
                continue
            record(setting, fold, "sigmoid", "started")
            try:
                cal_margin = raw_margin(model, family, cal[FEATURE_COLUMNS])
                _finite(cal_margin)
                calibration = protocol.calibration
                calibrator = _fit(
                    LogisticRegression(
                        C=calibration.sigmoid_c,
                        solver=calibration.sigmoid_solver,
                        max_iter=calibration.sigmoid_max_iter,
                        random_state=protocol.research.random_seed,
                    ),
                    cal_margin.reshape(-1, 1),
                    cal["label"],
                )
                calibrated = calibrator.predict_proba(margin.reshape(-1, 1))[:, 1]
                _finite(calibrated, probabilities=True)
            except Exception as error:
                record(setting, fold, "sigmoid", "failed", f"{type(error).__name__}: {error}")
                continue
            calibrators[key] = calibrator
            record(setting, fold, "sigmoid", "completed")
            frame = frame.copy()
            frame["probability"] = calibrated
            frame["calibration_label_end"] = cal["exit_session"].max()
            frame["calibrator_id"], frame["method"] = f"sigmoid-{key}", "sigmoid"
            predictions.append(frame.reset_index()[SEARCH_COLUMNS])
    if predictions:
        predictions = normalize_dates(pd.concat(predictions, ignore_index=True))
    else:
        predictions = empty_predictions()
        for name in SEARCH_COLUMNS[len(PREDICTION_COLUMNS) :]:
            predictions[name] = pd.Series(
                dtype="datetime64[ns]"
                if name.endswith("_end")
                else "float64"
                if name == "base_probability"
                else "str"
            )
    trials = pd.DataFrame(trials, columns=TRIAL_COLUMNS)
    candidates, metrics, curves, reliability = summarize_predictions(
        predictions, trials, folds, protocol
    )
    selection = select_candidates(candidates, protocol)
    selection.update(
        {"common_folds": common, "sigmoid_enabled": sigmoid_enabled, "blockers": blockers}
    )
    if audit_only or blockers:
        selection["status"] = "audit_only" if audit_only else "blocked_insufficient_support"
    return SearchResult(
        {
            "membership": membership,
            "folds": folds,
            "predictions": predictions,
            "trials": trials,
            "candidates": candidates,
            "pr_curves": curves,
            "calibration": reliability,
        },
        models,
        calibrators,
        metrics,
        selection,
    )
