"""Combined local CSV validation and frozen-model scoring; no network or fitting."""

import json
import re
import shutil
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from momentum_breakout.config import DataConfig, ResearchConfig
from momentum_breakout.dashboard.artifacts import load_saved_run
from momentum_breakout.data.canonical import REQUIRED
from momentum_breakout.data.pipeline import ingest
from momentum_breakout.data.snapshots import content_hash
from momentum_breakout.features.core import FEATURE_COLUMNS, build_features
from momentum_breakout.labels.outcomes import build_labels
from momentum_breakout.signals.breakouts import detect_breakouts


class UploadedProvider:
    def __init__(self, files: dict[str, bytes], mapping: dict[str, str], source: str):
        self.files, self.mapping, self.source = files, mapping, source

    @property
    def provenance(self):
        return {
            "name": "uploaded_csv",
            "source": self.source,
            "column_mapping": self.mapping,
            "files": {key: sha256(value).hexdigest() for key, value in self.files.items()},
        }

    def fetch(self, symbol, start, end_exclusive):
        self.source_bytes = self.files[symbol]
        frame = pd.read_csv(BytesIO(self.source_bytes))
        missing = set(self.mapping.values()) - set(frame.columns)
        if missing:
            raise ValueError(f"{symbol}: missing mapped columns {sorted(missing)}")
        if "symbol" in frame and set(frame["symbol"].dropna()) != {symbol}:
            raise ValueError(f"{symbol}: file contains a different symbol.")
        frame = frame.rename(columns={value: key for key, value in self.mapping.items()})
        frame.index = pd.to_datetime(frame.pop("Date"), errors="raise")
        if frame.index.tz is not None:
            frame.index = frame.index.tz_convert("America/New_York").tz_localize(None)
        return frame.loc[
            (frame.index >= pd.Timestamp(start)) & (frame.index < pd.Timestamp(end_exclusive))
        ]


def validate_uploads(
    root: Path,
    model_path: Path,
    files: dict[str, bytes],
    mapping: dict[str, str],
    start: date,
    end: date,
    source: str,
):
    model_run = load_saved_run(root, model_path)
    benchmark = model_run.config.data.benchmark
    if benchmark not in files or len(files) < 2:
        raise ValueError(f"Supply at least one stock and the model's {benchmark} benchmark.")
    if any(not re.fullmatch(r"[A-Z][A-Z0-9.-]*", key) for key in files):
        raise ValueError("Use unique uppercase stock symbols.")
    if set(mapping) != {"Date", *REQUIRED} or len(set(mapping.values())) != len(mapping):
        raise ValueError("Map every required field to a distinct CSV column.")
    if start >= end:
        raise ValueError("Data start must precede data end (inclusive).")
    data = model_run.config.data.model_dump()
    data.update(
        universe=tuple(sorted(set(files) - {benchmark})),
        universe_snapshot_date=date.today(),
        universe_rationale=source,
        download_start=start,
        download_end_exclusive=end + timedelta(days=1),
        signal_start=None,
        signal_end=None,
        holdout_start=None,
    )
    config = ResearchConfig(
        name="own-data-scoring",
        status="draft",
        data=DataConfig(**data),
        signal=model_run.config.signal,
        execution=model_run.config.execution,
        portfolio=model_run.config.portfolio,
    )
    batch, audit = ingest(
        config, UploadedProvider(files, mapping, source), root / "data/own_data", sorted(files)
    )
    return batch, audit


def score_uploads(root: Path, model_path: Path, batch: Path, start: date, end: date) -> Path:
    source = load_saved_run(root, model_path)
    audit = json.loads((batch / "audit.json").read_text())
    if audit["status"] != "passed" or not audit["benchmark_available"]:
        raise ValueError("Resolve every validation failure before scoring.")
    config = ResearchConfig.model_validate_json((batch / "config.json").read_text())
    if (
        config.signal != source.config.signal
        or config.execution != source.config.execution
        or config.data.benchmark != source.config.data.benchmark
    ):
        raise ValueError(
            "Uploaded experiment must preserve the saved model's signal, costs, and benchmark."
        )
    cutoff = pd.Timestamp(source.manifest["training_label_end"])
    if start > end or pd.Timestamp(start) <= cutoff:
        raise ValueError(
            "Scoring dates must be ordered and strictly after the model's training label cutoff."
        )
    if start <= date(2025, 12, 31) and end >= date(2024, 1, 1):
        raise ValueError(
            "2024–2025 are reserved for the existing research holdout. Choose 2023 or 2026 onward."
        )
    if start < config.data.download_start or end >= config.data.download_end_exclusive:
        raise ValueError("Scoring dates must fall within the validated data window.")
    bars_path = Path(audit["canonical_path"])
    if content_hash(bars_path) != audit["canonical_sha256"]:
        raise ValueError("Validated bars changed; validate the dataset again.")
    bars = pd.read_parquet(bars_path)
    events = detect_breakouts(bars, config)
    features = build_features(bars, events, config)
    selected = features.loc[
        features["feature_eligible"]
        & features["signal_session"].between(pd.Timestamp(start), pd.Timestamp(end))
    ].copy()
    selected_events = events.loc[events["event_id"].isin(selected["event_id"])]
    outcome_cutoff = (
        min(bars["session"].max(), pd.Timestamp("2023-12-31"))
        if end.year <= 2023
        else bars["session"].max()
    )
    labels = build_labels(bars, selected_events, config, cutoff=outcome_cutoff)
    predictions = selected[["event_id", "symbol", "signal_session", "feature_version"]].merge(
        labels, on="event_id", validate="one_to_one"
    )
    predictions["probability"] = (
        source.model.predict_proba(selected[FEATURE_COLUMNS])[:, 1]
        if len(selected)
        else np.array([], dtype=float)
    )
    predictions["raw_margin"] = (
        source.model.decision_function(selected[FEATURE_COLUMNS])
        if len(selected)
        else np.array([], dtype=float)
    )
    predictions["training_label_end"] = cutoff
    predictions["model_id"] = source.manifest["model_id"]
    predictions["calibrator_id"] = "none"
    predictions["split"] = "own_data_frozen_model"
    predictions["constant_probability"] = source.manifest["training_prevalence"]
    destination = (
        root
        / "artifacts/own_data"
        / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8])
    )
    destination.mkdir(parents=True)
    events.to_parquet(batch / "events.parquet", index=False)
    events.to_csv(batch / "events.csv", index=False)
    features.to_parquet(destination / "features.parquet", index=False)
    labels.to_parquet(destination / "labels.parquet", index=False)
    predictions.to_parquet(destination / "predictions.parquet", index=False)
    predictions.to_csv(destination / "predictions.csv", index=False)
    shutil.copy2(source.path / "model.joblib", destination / "model.joblib")
    shutil.copy2(source.path / "coefficients.csv", destination / "coefficients.csv")
    manifest = {
        **source.manifest,
        "kind": "own_data_scoring",
        "attempt_id": destination.name,
        "batch": str(batch),
        "source_model_run": str(source.path),
        "data_sha256": audit["canonical_sha256"],
        "config_sha256": audit["config_sha256"],
        "scoring_start": str(start),
        "scoring_end": str(end),
        "outcome_cutoff": str(outcome_cutoff),
        "scored_events": len(predictions),
        "evaluation_events": int(predictions["status"].eq("complete").sum()),
        "predictions_sha256": content_hash(destination / "predictions.parquet"),
        "artifact_hashes": {
            name: content_hash(destination / name)
            for name in ("features.parquet", "labels.parquet", "coefficients.csv")
        },
    }
    metric_names = (
        "average_precision",
        "brier_score",
        "constant_brier_score",
        "evaluation_prevalence",
    )
    manifest["source_development_metrics"] = {key: manifest.pop(key) for key in metric_names}
    manifest["status"] = "frozen_model_scoring"
    (destination / "report.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return destination
