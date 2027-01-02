"""Append-only bounded-search artifacts with pre-fit provenance and offline verification."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd
import yaml
from pandas.testing import assert_frame_equal

from momentum_breakout.dashboard.artifacts import SavedRun
from momentum_breakout.dashboard.verification import verify_run
from momentum_breakout.data.snapshots import content_hash
from momentum_breakout.evaluation.artifacts import source_hashes
from momentum_breakout.evaluation.protocol import ResearchProtocol, _immutable_sequences
from momentum_breakout.evaluation.search import SearchResult, run_search, settings
from momentum_breakout.evaluation.search_support import search_support
from momentum_breakout.evaluation.search_verification import verify_search
from momentum_breakout.evaluation.support import development_dataset, support_tables

AUDIT_TABLES = (
    "coverage",
    "year_support",
    "symbol_support",
    "feature_profile",
    "feature_correlations",
    "clustering",
)
SEARCH_TABLES = (
    "dataset",
    *AUDIT_TABLES,
    "membership",
    "folds",
    "predictions",
    "trials",
    "candidates",
    "pr_curves",
    "calibration",
)


@dataclass
class SavedSearch:
    path: Path
    manifest: dict
    protocol: ResearchProtocol
    result: SearchResult


def available_searches(run: SavedRun):
    paths = []
    for file in sorted((run.path / "model_search").glob("*/manifest.json"), reverse=True):
        try:
            if json.loads(file.read_text()).get("kind") == "bounded_model_search":
                paths.append(file.parent)
        except (OSError, ValueError):
            continue
    return paths


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _coverage_blockers(coverage):
    return (
        ["incomplete_development_coverage"]
        if (coverage.missing_sessions.sum() or coverage.invalid_bars.sum())
        else []
    )


def _validate_source(run, protocol):
    if run.manifest.get("kind") == "own_data_scoring":
        raise ValueError("Search needs an original research experiment; uploaded runs only score.")
    source = run.config.model_dump(exclude={"name", "status"})
    frozen = protocol.research.model_dump(exclude={"name", "status"})
    # Historical ingestion predates the frozen signal/holdout dates. The separate
    # contract supplies only absent study dates; explicit conflicting dates fail.
    for name in ("signal_start", "signal_end", "holdout_start"):
        if source["data"][name] is None:
            source["data"][name] = frozen["data"][name]
    if source != frozen:
        raise ValueError("Source data/configuration differs from the frozen research protocol.")


def build_search(
    run: SavedRun,
    protocol: ResearchProtocol,
    *,
    protocol_text=None,
    audit_only=False,
    progress=lambda message: None,
):
    protocol = ResearchProtocol.model_validate_json(protocol.model_dump_json())
    _validate_source(run, protocol)
    protocol_text = protocol_text or yaml.safe_dump(
        protocol.model_dump(mode="python"), sort_keys=False
    )
    if (
        ResearchProtocol.model_validate(_immutable_sequences(yaml.safe_load(protocol_text)))
        != protocol
    ):
        raise ValueError("Protocol source text differs from the validated contract.")
    output_root = run.path / "model_search"
    output_root.mkdir(parents=True, exist_ok=True)
    attempt = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]

    def record(state, **details):
        with (output_root / "attempts.jsonl").open("a") as handle:
            handle.write(
                json.dumps(
                    {
                        "attempt_id": attempt,
                        "timestamp_utc": datetime.now(UTC).isoformat(),
                        "state": state,
                        **details,
                    },
                    allow_nan=False,
                )
                + "\n"
            )

    record("started", audit_only=audit_only, source_run=str(run.path.resolve()))
    destination = output_root / attempt
    destination.mkdir()
    try:
        progress("Verifying the original experiment; retaining all existing runs.")
        if verify_run(run)["status"] != "passed":
            raise ValueError("Source experiment failed verification.")
        sources = source_hashes(run)
        code_root = Path(__file__).resolve().parents[1]
        dependencies = {}
        for name in ("numpy", "pandas", "scikit-learn", "xgboost-cpu"):
            try:
                dependencies[name] = version(name)
            except PackageNotFoundError:
                dependencies[name] = None
        # Persist the complete budget and provenance BEFORE any fitting starts.
        inputs = {
            "protocol": protocol.model_dump(mode="json"),
            "source_hashes": sources,
            "source_run": str(run.path.resolve()),
            "dependencies": dependencies,
            "dependencies_sha256": content_hash(code_root.parents[1] / "uv.lock"),
            "code_hashes": {
                str(file.relative_to(code_root)): content_hash(file)
                for file in sorted(code_root.rglob("*.py"))
            },
            "settings": settings(protocol),
            "audit_only": audit_only,
        }
        _write_json(destination / "inputs.json", inputs)
        (destination / "protocol.yaml").write_text(protocol_text)
        progress("Auditing development coverage and separate calibration-year support.")
        development, dataset, warmup = development_dataset(
            run.bars, protocol.research, protocol.development
        )
        audit = support_tables(development, dataset, protocol.research, protocol.development)
        blockers = _coverage_blockers(audit["coverage"])
        result = run_search(
            dataset,
            protocol,
            audit_only=audit_only,
            blockers=blockers,
            record_trial=lambda trial: record("trial", **trial),
            progress=progress,
        )
        result.tables.update({"dataset": dataset, **{name: audit[name] for name in AUDIT_TABLES}})
        verification = verify_search(dataset, result, protocol)
        files = {
            name: content_hash(destination / name) for name in ("inputs.json", "protocol.yaml")
        }
        for name in SEARCH_TABLES:
            table = result.tables[name]
            for extension in ("parquet", "csv"):
                file = destination / f"{name}.{extension}"
                if extension == "parquet":
                    table.to_parquet(file, index=False)
                else:
                    table.to_csv(file, index=False)
                files[file.name] = content_hash(file)
        for prefix, objects in (("model", result.models), ("calibrator", result.calibrators)):
            for key, model in objects.items():
                file = destination / f"{prefix}_{key}.joblib"
                joblib.dump(model, file)
                files[file.name] = content_hash(file)
        for name, value in (("metrics.json", result.metrics), ("selection.json", result.selection)):
            file = destination / name
            _write_json(file, value)
            files[name] = content_hash(file)
        report = {
            "schema_version": 1,
            "kind": "bounded_model_search",
            "attempt_id": attempt,
            "created_utc": datetime.now(UTC).isoformat(),
            "source_run": str(run.path.resolve()),
            "source_hashes": sources,
            "artifact_hashes": files,
            "status": result.selection["status"],
            "selection": result.selection,
            "verification": verification,
            "warmup_events_excluded": warmup,
            "holdout_used": False,
            "portfolio_comparisons_run": False,
            "robustness_run": False,
            "limitations": [
                "Development selection reuses inspected years; estimates are optimistic.",
                "Convenience universe and dependent event outcomes limit generalization.",
                "Threshold selection requires deferred ML/matched-volume portfolio comparisons.",
                "No final pipeline is frozen and no final-holdout or economic edge is established.",
            ],
        }
        _write_json(destination / "manifest.json", report)
        try:
            load_search(run, destination)
        except Exception:
            (destination / "manifest.json").unlink()
            raise
        record("completed", output=str(destination), status=report["status"])
        return destination, report
    except Exception as error:
        record("failed", error=f"{type(error).__name__}: {error}")
        raise


def load_search(run: SavedRun, path: Path) -> SavedSearch:
    report = json.loads((path / "manifest.json").read_text())
    if report["kind"] != "bounded_model_search" or report["source_run"] != str(run.path.resolve()):
        raise ValueError("Search belongs to a different source experiment.")
    if report["source_hashes"] != source_hashes(run):
        raise ValueError("Search source content changed; create a new run.")
    inputs = json.loads((path / "inputs.json").read_text())
    protocol = ResearchProtocol.model_validate_json(json.dumps(inputs["protocol"]))
    _validate_source(run, protocol)
    base_files = {f"{name}.{ext}" for name in SEARCH_TABLES for ext in ("csv", "parquet")}
    base_files |= {"inputs.json", "protocol.yaml", "metrics.json", "selection.json"}
    keys = {
        f"{setting['setting_id']}__{year}"
        for setting in settings(protocol)
        for year in protocol.development.validation_years
    }
    allowed = base_files | {
        f"{prefix}_{key}.joblib" for prefix in ("model", "calibrator") for key in keys
    }
    actual = set(report["artifact_hashes"])
    if not base_files <= actual <= allowed:
        raise ValueError("Search artifact inventory is incomplete or unsupported.")
    for name, digest in report["artifact_hashes"].items():
        if content_hash(path / name) != digest:
            raise ValueError(f"Search artifact content hash mismatch: {name}")
    if (
        ResearchProtocol.model_validate(
            _immutable_sequences(yaml.safe_load((path / "protocol.yaml").read_text()))
        )
        != protocol
    ):
        raise ValueError("Saved protocol sources differ.")
    if inputs["source_hashes"] != report["source_hashes"] or inputs["settings"] != settings(
        protocol
    ):
        raise ValueError("Pre-fit provenance differs from saved run.")
    tables = {name: pd.read_parquet(path / f"{name}.parquet") for name in SEARCH_TABLES}
    selection = json.loads((path / "selection.json").read_text())
    result = SearchResult(
        tables,
        {
            key: joblib.load(path / f"model_{key}.joblib")
            for key in sorted(keys)
            if f"model_{key}.joblib" in actual
        },
        {
            key: joblib.load(path / f"calibrator_{key}.joblib")
            for key in sorted(keys)
            if f"calibrator_{key}.joblib" in actual
        },
        json.loads((path / "metrics.json").read_text()),
        selection,
    )
    development, dataset, _ = development_dataset(run.bars, protocol.research, protocol.development)
    assert_frame_equal(dataset, tables["dataset"])
    audit = support_tables(development, dataset, protocol.research, protocol.development)
    for name in AUDIT_TABLES:
        assert_frame_equal(audit[name], tables[name])
    _, folds = search_support(dataset, protocol)
    blockers = _coverage_blockers(audit["coverage"])
    if int(folds.support_status.eq("usable").sum()) < protocol.development.minimum_usable_folds:
        blockers.append("fewer_than_minimum_usable_folds")
    expected_status = (
        "audit_only"
        if inputs["audit_only"]
        else ("blocked_insufficient_support" if blockers else selection["status"])
    )
    if (
        selection != report["selection"]
        or report["status"] != expected_status
        or selection["blockers"] != blockers
    ):
        raise ValueError("Saved search status/selection differs from preflight.")
    if any(report[key] for key in ("holdout_used", "portfolio_comparisons_run", "robustness_run")):
        raise ValueError("Search exceeds its development-only scope.")
    if verify_search(dataset, result, protocol) != report["verification"]:
        raise ValueError("Saved search verification differs from reconstructed checks.")
    return SavedSearch(path, report, protocol, result)
