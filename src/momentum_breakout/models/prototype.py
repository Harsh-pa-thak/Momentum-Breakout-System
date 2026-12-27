"""One declared logistic setting, one purged development split, no final test."""

import json
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from momentum_breakout.config import ResearchConfig
from momentum_breakout.data.snapshots import content_hash
from momentum_breakout.features.core import FEATURE_COLUMNS, build_features
from momentum_breakout.labels.outcomes import build_labels
from momentum_breakout.signals.breakouts import detect_breakouts


def run_prototype(batch: Path, config: ResearchConfig, output_root: Path) -> tuple[Path, dict]:
    """Keep an append-only record of attempts, including failed runs."""
    output_root.mkdir(parents=True, exist_ok=True)
    attempt_id = uuid4().hex
    attempt = {
        "attempt_id": attempt_id,
        "batch": str(batch),
        "setting": "logistic-C1-development-2023",
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }
    log = output_root / "attempts.jsonl"
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({**attempt, "status": "started"}) + "\n")
    try:
        destination, report = _run_prototype(batch, config, output_root, attempt_id)
    except Exception as error:
        with log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({**attempt, "status": "failed", "error": str(error)}) + "\n")
        raise
    with log.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps({**attempt, "status": "completed", "output": str(destination)}) + "\n"
        )
    return destination, report


def _run_prototype(
    batch: Path, config: ResearchConfig, output_root: Path, attempt_id: str
) -> tuple[Path, dict]:
    audit = json.loads((batch / "audit.json").read_text())
    if audit["status"] != "passed" or not audit["benchmark_available"]:
        raise ValueError("Prototype requires an entirely passed batch with its benchmark.")
    path = Path(audit["canonical_path"])
    if content_hash(path) != audit["canonical_sha256"]:
        raise ValueError("Canonical data content hash mismatch.")
    if (batch / "config.json").read_text().strip() != config.model_dump_json(indent=2):
        raise ValueError("Configuration differs from ingestion batch.")
    # Fixed before outcome inspection: 2016–2022 training, 2023 development OOS.
    # No 2024–2025 labels, fitting, tuning, scoring, or final-test metrics here.
    development_end = pd.Timestamp("2023-12-31")
    evaluation_start = pd.Timestamp("2023-01-01")
    bars = pd.read_parquet(path)
    bars = bars.loc[bars["session"] <= development_end].copy()
    events = detect_breakouts(bars, config)
    events = events.loc[events["signal_session"] >= pd.Timestamp("2016-01-01")].copy()
    features = build_features(bars, events, config)
    labels = build_labels(bars, events, config, cutoff=development_end)
    dataset = features.merge(labels, on="event_id", validate="one_to_one")
    complete = dataset["feature_eligible"] & dataset["status"].eq("complete")
    train_mask = (
        complete
        & dataset["signal_session"].lt(evaluation_start)
        & dataset["exit_session"].lt(evaluation_start)
    )
    score_mask = dataset["feature_eligible"] & dataset["signal_session"].ge(evaluation_start)
    train, scored = dataset.loc[train_mask], dataset.loc[score_mask]
    test = scored.loc[scored["status"].eq("complete")]
    if len(train) < 30 or train["label"].value_counts().min() < 5 or train["label"].nunique() != 2:
        raise ValueError("Insufficient training support for the declared logistic prototype.")
    if len(test) < 10 or test["label"].nunique() != 2:
        raise ValueError("Insufficient development evaluation support.")
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            ("logistic", LogisticRegression(C=1.0, max_iter=2000, random_state=config.random_seed)),
        ]
    )
    model.fit(train[FEATURE_COLUMNS], train["label"].astype(int))
    probability = model.predict_proba(scored[FEATURE_COLUMNS])[:, 1]
    evaluation_probability = probability[scored["status"].eq("complete").to_numpy()]
    prevalence = float(train["label"].mean())
    model_id = f"logistic-C1-development-2023-{attempt_id}"
    predictions = scored[
        [
            "event_id",
            "symbol",
            "signal_session",
            "exit_session",
            "status",
            "reason",
            "net_return",
            "label",
        ]
    ].copy()
    predictions["probability"] = probability
    predictions["raw_margin"] = model.decision_function(scored[FEATURE_COLUMNS])
    predictions["constant_probability"] = prevalence
    predictions["training_label_end"] = train["exit_session"].max()
    predictions["split"] = "development_2023"
    predictions["model_id"] = model_id
    predictions["calibrator_id"] = "none"
    predictions["feature_version"] = "1"
    predictions = predictions.sort_values(["signal_session", "symbol"])
    destination = output_root / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + attempt_id[:8])
    destination.mkdir(parents=True, exist_ok=False)
    features.to_parquet(destination / "features.parquet", index=False)
    labels.to_parquet(destination / "labels.parquet", index=False)
    predictions.to_csv(destination / "predictions.csv", index=False)
    predictions.to_parquet(destination / "predictions.parquet", index=False)
    joblib.dump(model, destination / "model.joblib")
    pd.DataFrame(
        {"feature": FEATURE_COLUMNS, "standardized_coefficient": model["logistic"].coef_[0]}
    ).to_csv(destination / "coefficients.csv", index=False)
    code_digest = sha256()
    for file in sorted(Path(__file__).resolve().parents[1].rglob("*.py")):
        code_digest.update(file.name.encode())
        code_digest.update(file.read_bytes())
    report = {
        "status": "exploratory_development_prototype",
        "attempt_id": attempt_id,
        "model_id": model_id,
        "batch": str(batch),
        "data_sha256": audit["canonical_sha256"],
        "code_sha256": code_digest.hexdigest(),
        "config_sha256": audit["config_sha256"],
        "sklearn_version": version("scikit-learn"),
        "dependencies_sha256": content_hash(Path(__file__).resolve().parents[3] / "uv.lock"),
        "model_sha256": content_hash(destination / "model.joblib"),
        "predictions_sha256": content_hash(destination / "predictions.parquet"),
        "random_seed": config.random_seed,
        "setting": {"C": 1.0, "scaling": "training_only", "calibration": "none", "search": "none"},
        "training_events": len(train),
        "training_class_counts": {
            str(int(k)): int(v) for k, v in train["label"].value_counts().items()
        },
        "training_label_end": train["exit_session"].max().isoformat(),
        "evaluation_events": len(test),
        "scored_events": len(scored),
        "evaluation_year": 2023,
        "evaluation_prevalence": float(test["label"].mean()),
        "training_prevalence": prevalence,
        "average_precision": float(average_precision_score(test["label"], evaluation_probability)),
        "brier_score": float(brier_score_loss(test["label"], evaluation_probability)),
        "constant_brier_score": float(brier_score_loss(test["label"], [prevalence] * len(test))),
        "purged_boundary_events": int(
            (
                complete
                & dataset["signal_session"].lt(evaluation_start)
                & dataset["exit_session"].ge(evaluation_start)
            ).sum()
        ),
        "unresolved_events": int(dataset["status"].ne("complete").sum()),
        "feature_ineligible_events": int((~dataset["feature_eligible"]).sum()),
        "holdout_used": False,
        "limitations": [
            "One development fold and one model setting; not the final experiment.",
            "Uncalibrated estimated probabilities; no guaranteed outcomes.",
            "No threshold selection, portfolio results, XGBoost, or dashboard yet.",
            "Convenience universe, dependent events, and retrospective adjusted prices.",
        ],
    }
    (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# First development predictions",
        "",
        "Exploratory logistic prototype. This is not the final experiment.",
        "",
        f"Training: {len(train)} events from 2016–2022, purged at the 2023 boundary.",
        f"Evaluation: {len(test)} completed 2023 events. 2024–2025 holdout unused.",
        "",
        f"Average precision: {report['average_precision']:.4f}; "
        f"evaluation prevalence: {report['evaluation_prevalence']:.4f}.",
        f"Brier score: {report['brier_score']:.4f}; "
        f"training-prevalence baseline: {report['constant_brier_score']:.4f}.",
        "",
        "Probabilities are uncalibrated model estimates of positive ten-session net returns.",
        "No profitability claim or model-selection decision follows from this prototype.",
        "",
        "See predictions.csv for every eligible 2023 event, including unresolved horizons.",
        "",
    ]
    (destination / "report.md").write_text("\n".join(lines))
    return destination, report
