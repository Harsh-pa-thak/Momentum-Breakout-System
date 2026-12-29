"""Append-only development runs, retained audit tables, fitted models and checks."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd
from pandas.testing import assert_frame_equal

from momentum_breakout.dashboard.artifacts import SavedRun, local_path
from momentum_breakout.dashboard.verification import verify_run
from momentum_breakout.data.snapshots import content_hash
from momentum_breakout.evaluation.metrics import aggregate_metrics, diagnostic_tables
from momentum_breakout.evaluation.models import fit_folds
from momentum_breakout.evaluation.plan import EvaluationPlan
from momentum_breakout.evaluation.support import development_dataset, support_tables
from momentum_breakout.evaluation.verification import verify_evaluation
from momentum_breakout.features.core import FEATURE_COLUMNS

SUPPORT_TABLES = (
    "year_support",
    "symbol_support",
    "coverage",
    "folds",
    "membership",
    "feature_profile",
    "feature_correlations",
    "clustering",
)
TABLES = ("dataset", *SUPPORT_TABLES, "predictions", "trials", "pr_curves", "calibration")


@dataclass
class EvaluationResult:
    path: Path
    manifest: dict
    plan: EvaluationPlan
    tables: dict[str, pd.DataFrame]
    models: dict
    metrics: dict


def source_hashes(run: SavedRun) -> dict:
    paths = [
        run.path / "report.json",
        run.batch / "config.json",
        run.batch / "audit.json",
        local_path(run.root, run.audit["canonical_path"]),
    ]
    return {str(path.resolve()): content_hash(path) for path in paths}


def available_evaluations(run: SavedRun) -> list[Path]:
    paths = []
    for path in sorted((run.path / "evaluations").glob("*/manifest.json"), reverse=True):
        try:
            report = json.loads(path.read_text())
            if report.get("kind") == "purged_expanding_evaluation":
                paths.append(path.parent)
        except (OSError, ValueError):
            continue
    return paths


def run_evaluation(
    run: SavedRun, plan: EvaluationPlan, *, audit_only=False, progress=lambda message: None
) -> tuple[Path, dict]:
    if run.manifest.get("kind") == "own_data_scoring":
        raise ValueError(
            "Select an original research experiment. Uploaded runs retain frozen-model scoring."
        )
    plan = EvaluationPlan.model_validate_json(plan.model_dump_json())
    output_root = run.path / "evaluations"
    output_root.mkdir(parents=True, exist_ok=True)
    attempt_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]

    def record(state, **details):
        entry = {
            "attempt_id": attempt_id,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "state": state,
            "plan": plan.model_dump(mode="json"),
            **details,
        }
        with (output_root / "attempts.jsonl").open("a") as handle:
            handle.write(json.dumps(entry, allow_nan=False) + "\n")

    record("started", source_run=str(run.path), audit_only=audit_only)
    destination = output_root / attempt_id
    try:
        progress("Verifying the source experiment; no downloads or holdout labeling.")
        sources = source_hashes(run)
        verified = verify_run(run)
        if verified["status"] != "passed":
            raise ValueError("Source experiment failed verification.")
        progress(
            f"Auditing {plan.training_start}–{plan.development_end} coverage, features, "
            "outcomes and annual split support."
        )
        development, dataset, warmup_count = development_dataset(run.bars, run.config, plan)
        tables = {"dataset": dataset, **support_tables(development, dataset, run.config, plan)}
        folds, coverage = tables["folds"], tables["coverage"]
        usable = int(folds["support_status"].eq("usable").sum())
        blockers = []
        if coverage["missing_sessions"].sum() or coverage["invalid_bars"].sum():
            blockers.append("incomplete_development_coverage")
        if usable < plan.minimum_usable_folds:
            blockers.append("fewer_than_minimum_usable_folds")
        record("audit_completed", usable_folds=usable, blockers=blockers, events=len(dataset))
        for row in folds.itertuples(index=False):
            progress(
                f"{row.fold}: {row.training_events} training; {row.purged_events} purged; "
                f"{row.validation_complete} complete validation; {row.support_status}."
            )

        def trial_progress(trial):
            record("fold_trial", **trial)
            progress(
                f"Fold {trial['fold']}: {trial['status']}"
                + (f" ({trial['error']})" if trial["error"] else "")
            )

        block_reason = "audit_only" if audit_only else "; ".join(blockers) or None
        predictions, trials, models = fit_folds(
            dataset,
            tables["membership"],
            folds,
            plan,
            random_seed=run.config.random_seed,
            attempt_id=attempt_id,
            block_reason=block_reason,
            record_trial=trial_progress,
        )
        curves, calibration = diagnostic_tables(predictions)
        tables.update(
            predictions=predictions, trials=trials, pr_curves=curves, calibration=calibration
        )
        metrics = aggregate_metrics(predictions)
        verification = verify_evaluation(tables, models, metrics, plan)
        if source_hashes(run) != sources:
            raise ValueError("Source artifacts changed during evaluation; refusing a mixed run.")
        destination.mkdir()
        files = {}
        for name, table in tables.items():
            for extension in ("parquet", "csv"):
                file = destination / f"{name}.{extension}"
                if extension == "parquet":
                    table.to_parquet(file, index=False)
                else:
                    table.to_csv(file, index=False)
                files[file.name] = content_hash(file)
        for fold, model in models.items():
            file = destination / f"model_{fold}.joblib"
            joblib.dump(model, file)
            files[file.name] = content_hash(file)
        for name, value in (("plan.json", plan.model_dump(mode="json")), ("metrics.json", metrics)):
            file = destination / name
            file.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
            files[name] = content_hash(file)
        status = (
            "audit_only"
            if audit_only
            else "blocked_insufficient_support"
            if blockers
            else "evaluated"
            if len(models) == usable
            else "partial_evaluation"
        )
        code_root = Path(__file__).resolve().parents[1]
        report = {
            "schema_version": 1,
            "kind": "purged_expanding_evaluation",
            "status": status,
            "attempt_id": attempt_id,
            "created_utc": datetime.now(UTC).isoformat(),
            "source_run": str(run.path.resolve()),
            "source_hashes": sources,
            "artifact_hashes": files,
            "plan": plan.model_dump(mode="json"),
            "feature_columns": FEATURE_COLUMNS,
            "random_seed": run.config.random_seed,
            "model_setting": {
                "C": plan.logistic_c,
                "max_iter": plan.logistic_max_iter,
                "scaling": "training_only",
                "calibration": "none",
                "search": "none",
            },
            "raw_development_events": len(dataset),
            "eligible_events": int(dataset["feature_eligible"].sum()),
            "warmup_events_excluded": warmup_count,
            "usable_folds": usable,
            "completed_folds": len(models),
            "blockers": blockers,
            "verification": verification,
            "holdout_used": False,
            "sklearn_version": version("scikit-learn"),
            "dependencies_sha256": content_hash(code_root.parents[1] / "uv.lock"),
            "code_hashes": {
                str(file.relative_to(code_root)): content_hash(file)
                for file in sorted(code_root.rglob("*.py"))
            },
            "limitations": [
                "Development evidence; the 2023 prototype had already been inspected.",
                "One fixed logistic setting; no search, calibration fit or threshold selection.",
                "Convenience universe, adjusted retrospective prices and dependent event outcomes.",
                "No final-holdout evaluation or ML portfolio-performance claim.",
            ],
        }
        manifest = destination / "manifest.json"
        manifest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        try:
            load_evaluation(
                run, destination
            )  # Check serialized artifacts as well as in-memory values.
        except Exception:
            manifest.unlink()
            raise
        record("completed", output=str(destination), status=status)
        return destination, report
    except Exception as error:
        record("failed", error=f"{type(error).__name__}: {error}")
        raise


def load_evaluation(run: SavedRun, path: Path) -> EvaluationResult:
    report = json.loads((path / "manifest.json").read_text())
    if report["kind"] != "purged_expanding_evaluation" or report["source_run"] != str(
        run.path.resolve()
    ):
        raise ValueError("Evaluation belongs to a different source experiment.")
    if report["source_hashes"] != source_hashes(run):
        raise ValueError("Evaluation source content changed; create a new run.")
    plan = EvaluationPlan.model_validate_json(json.dumps(report["plan"]))
    allowed = {f"{name}.{ext}" for name in TABLES for ext in ("parquet", "csv")}
    allowed |= {"plan.json", "metrics.json"}
    allowed |= {f"model_{year}.joblib" for year in plan.validation_years}
    actual = set(report["artifact_hashes"])
    required = allowed - {f"model_{year}.joblib" for year in plan.validation_years}
    if not required <= actual <= allowed:
        raise ValueError("Evaluation artifact inventory is incomplete or unsupported.")
    for name, digest in report["artifact_hashes"].items():
        if content_hash(path / name) != digest:
            raise ValueError(f"Evaluation artifact content hash mismatch: {name}")
    if EvaluationPlan.model_validate_json((path / "plan.json").read_text()) != plan:
        raise ValueError("Saved evaluation plans differ.")
    tables = {name: pd.read_parquet(path / f"{name}.parquet") for name in TABLES}
    models = {
        str(year): joblib.load(path / f"model_{year}.joblib")
        for year in plan.validation_years
        if f"model_{year}.joblib" in actual
    }
    metrics = json.loads((path / "metrics.json").read_text())
    development, dataset, _ = development_dataset(run.bars, run.config, plan)
    assert_frame_equal(dataset, tables["dataset"])
    for name, rebuilt in support_tables(development, dataset, run.config, plan).items():
        assert_frame_equal(rebuilt, tables[name])
    verification = verify_evaluation(tables, models, metrics, plan)
    if verification != report["verification"]:
        raise ValueError("Saved evaluation verification differs from the reconstructed checks.")
    return EvaluationResult(path, report, plan, tables, models, metrics)
