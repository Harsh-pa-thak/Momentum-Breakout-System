"""Load one internally consistent saved run, never a UI-triggered refit."""

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from momentum_breakout.config import ResearchConfig
from momentum_breakout.data.snapshots import content_hash


def local_path(root: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        return root / path
    if path.exists():
        return path
    # Older uploaded runs saved absolute paths. Allow a relocated workspace to
    # resolve its own data/artifacts; all content hashes are still checked.
    for index, part in enumerate(path.parts[:-1]):
        if part == root.name and path.parts[index + 1] in ("data", "artifacts"):
            relocated = root.joinpath(*path.parts[index + 1 :])
            if relocated.exists():
                return relocated
    return path


@dataclass
class SavedRun:
    root: Path
    path: Path
    batch: Path
    config: ResearchConfig
    audit: dict
    manifest: dict
    bars: pd.DataFrame
    events: pd.DataFrame
    features: pd.DataFrame
    labels: pd.DataFrame
    predictions: pd.DataFrame
    model: object


def available_runs(root: Path) -> list[Path]:
    runs = []
    manifests = list((root / "artifacts/prototypes").glob("*/report.json"))
    manifests += list((root / "artifacts/own_data").glob("*/report.json"))
    for manifest in sorted(manifests, key=lambda path: path.parent.name, reverse=True):
        try:
            data = json.loads(manifest.read_text())
            if {"model_sha256", "predictions_sha256", "attempt_id"} <= data.keys():
                runs.append(manifest.parent)
        except (OSError, ValueError):
            continue
    return runs


def artifact_fingerprint(root: Path, path: Path) -> tuple:
    """Invalidate the dashboard cache when a referenced local artifact changes."""
    manifest = json.loads((path / "report.json").read_text())
    batch = local_path(root, manifest["batch"])
    audit = json.loads((batch / "audit.json").read_text())
    files = list(path.glob("*")) + list(batch.glob("*"))
    for record in audit["results"]:
        if record.get("snapshot_path"):
            files.extend(local_path(root, record["snapshot_path"]).glob("*"))
    return tuple(
        (str(file), file.stat().st_size, file.stat().st_mtime_ns)
        for file in sorted(files)
        if file.is_file()
    )


def load_saved_run(root: Path, path: Path) -> SavedRun:
    manifest = json.loads((path / "report.json").read_text())
    batch = local_path(root, manifest["batch"])
    audit = json.loads((batch / "audit.json").read_text())
    config = ResearchConfig.model_validate_json((batch / "config.json").read_text())
    canonical = local_path(root, audit["canonical_path"])
    if audit["status"] != "passed" or not audit["benchmark_available"]:
        raise ValueError("The selected run's data batch did not pass its audit.")
    if (
        content_hash(canonical) != audit["canonical_sha256"]
        or manifest["data_sha256"] != audit["canonical_sha256"]
    ):
        raise ValueError("Data hash mismatch; refusing to mix or display modified artifacts.")
    if manifest["config_sha256"] != audit["config_sha256"]:
        raise ValueError("Model and data configuration hashes differ.")
    for file, key in (
        ("model.joblib", "model_sha256"),
        ("predictions.parquet", "predictions_sha256"),
    ):
        if content_hash(path / file) != manifest[key]:
            raise ValueError(f"{file}: saved content hash mismatch.")
    for file, digest in manifest.get("artifact_hashes", {}).items():
        if content_hash(path / file) != digest:
            raise ValueError(f"{file}: saved content hash mismatch.")
    # Only load trusted local model artifacts after matching their saved digest.
    return SavedRun(
        root,
        path,
        batch,
        config,
        audit,
        manifest,
        pd.read_parquet(canonical),
        pd.read_parquet(batch / "events.parquet"),
        pd.read_parquet(path / "features.parquet"),
        pd.read_parquet(path / "labels.parquet"),
        pd.read_parquet(path / "predictions.parquet"),
        joblib.load(path / "model.joblib"),
    )
