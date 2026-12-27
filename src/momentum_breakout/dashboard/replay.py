"""Construct a minimal as-of payload; future outcomes require explicit reveal."""

import numpy as np
import pandas as pd

from momentum_breakout.dashboard.artifacts import SavedRun
from momentum_breakout.features.core import FEATURE_COLUMNS

SAFE_PREDICTION_COLUMNS = [
    "event_id",
    "symbol",
    "signal_session",
    "probability",
    "raw_margin",
    "training_label_end",
    "model_id",
    "calibrator_id",
    "feature_version",
]


def replay_payload(
    run: SavedRun, event_id: str, *, reveal: bool = False, history: int = 80
) -> dict:
    selected = run.events.loc[run.events["event_id"].eq(event_id)]
    if len(selected) != 1:
        raise ValueError("Choose an event from this saved run.")
    event = selected.iloc[0]
    session = event["signal_session"]
    stock = (
        run.bars.loc[run.bars["symbol"].eq(event["symbol"])]
        .sort_values("session")
        .set_index("session")
    )
    i = stock.index.get_loc(session)
    lookback = run.config.signal.lookback_sessions
    prior = stock.iloc[i - lookback : i]
    if len(prior) != lookback:
        raise ValueError("Insufficient history for the signal explanation.")
    label_rows = run.labels.loc[run.labels["event_id"].eq(event_id)]
    label = label_rows.iloc[0] if len(label_rows) else None
    cutoff = session
    if reveal and label is not None:
        cutoff = min(
            label["exit_session"], pd.Timestamp(run.manifest.get("outcome_cutoff", "2023-12-31"))
        )
    stock["prior_high"] = stock["high"].shift(1).rolling(lookback, min_periods=lookback).max()
    stock["prior_mean_volume"] = (
        stock["volume"].shift(1).rolling(lookback, min_periods=lookback).mean()
    )
    first = stock.index[max(0, i - history + 1)]
    chart = stock.loc[
        (stock.index >= first) & (stock.index <= cutoff),
        [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "prior_high",
            "prior_mean_volume",
        ],
    ].reset_index()
    safe_predictions = run.predictions[SAFE_PREDICTION_COLUMNS]
    prediction = safe_predictions.loc[safe_predictions["event_id"].eq(event_id)]
    candidates = run.events.loc[
        run.events["signal_session"].eq(session),
        [
            "event_id",
            "symbol",
            "signal_session",
            "relative_volume",
        ],
    ].merge(
        safe_predictions[["event_id", "probability"]],
        on="event_id",
        how="left",
        validate="one_to_one",
    )
    candidates = candidates.sort_values(
        ["probability", "symbol"], ascending=[False, True], na_position="last"
    ).reset_index(drop=True)
    candidates.insert(0, "rank", np.arange(1, len(candidates) + 1))
    features = run.features.loc[run.features["event_id"].eq(event_id)]
    contributions = pd.DataFrame()
    if len(features) and len(prediction):
        values = features[FEATURE_COLUMNS].iloc[0].to_numpy(dtype=float)
        scaler, logistic = run.model["scale"], run.model["logistic"]
        standardized = (values - scaler.mean_) / scaler.scale_
        contributions = pd.DataFrame(
            {
                "feature": FEATURE_COLUMNS,
                "value": values,
                "standardized_value": standardized,
                "contribution_log_odds": standardized * logistic.coef_[0],
            }
        )
    outcome = None
    if reveal and label is not None:
        outcome = label.drop(labels="event_id").to_dict()
        if label["status"] == "complete":
            slip, fee = (
                run.config.execution.slippage_bps_per_side / 10000,
                run.config.execution.fee_bps_per_side / 10000,
            )
            entry_open, exit_close = (
                stock.loc[label["entry_session"], "open"],
                stock.loc[label["exit_session"], "close"],
            )
            entry_effective, exit_effective = entry_open * (1 + slip), exit_close * (1 - slip)
            outcome.update(
                {
                    "entry_open": entry_open,
                    "exit_close": exit_close,
                    "entry_effective_price": entry_effective,
                    "exit_effective_price": exit_effective,
                    "entry_fee_per_unit": entry_effective * fee,
                    "exit_fee_per_unit": exit_effective * fee,
                    "entry_outlay_per_unit": entry_effective * (1 + fee),
                    "exit_proceeds_per_unit": exit_effective * (1 - fee),
                }
            )
    return {
        "event_id": event_id,
        "symbol": event["symbol"],
        "signal_session": session,
        "signal_close": float(event["signal_close"]),
        "reference_high": float(prior["high"].max()),
        "signal_volume": float(stock.loc[session, "volume"]),
        "prior_mean_volume": float(prior["volume"].mean()),
        "relative_volume": float(event["relative_volume"]),
        "chart": chart,
        "prior_window": prior[["high", "volume"]].reset_index(),
        "candidates": candidates,
        "prediction": prediction.iloc[0].to_dict() if len(prediction) else None,
        "features": features[[*FEATURE_COLUMNS]].copy(),
        "contributions": contributions,
        "intercept_log_odds": float(run.model["logistic"].intercept_[0]),
        "outcome": outcome,
        "revealed": reveal,
    }
