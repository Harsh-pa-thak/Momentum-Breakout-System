"""Build and verify immutable baseline artifacts attached to one saved experiment."""

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pandas as pd

from momentum_breakout.dashboard.artifacts import SavedRun, local_path
from momentum_breakout.dashboard.verification import verify_run
from momentum_breakout.data.snapshots import content_hash
from momentum_breakout.portfolio.metrics import portfolio_metrics
from momentum_breakout.portfolio.simulator import BASELINES, SimulationResult, simulate_portfolio
from momentum_breakout.portfolio.verification import verify_accounting

TABLES = ("daily", "positions", "transactions", "trades", "decisions")
STRATEGIES = (*BASELINES, "benchmark_buy_hold")


def portfolio_window(run: SavedRun) -> tuple[pd.Timestamp, pd.Timestamp]:
    if run.manifest.get("kind") == "own_data_scoring":
        start, end = run.manifest["scoring_start"], run.manifest["scoring_end"]
    else:
        year = run.manifest["evaluation_year"]
        start, end = f"{year}-01-01", f"{year}-12-31"
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start <= pd.Timestamp("2025-12-31") and end >= pd.Timestamp("2024-01-01"):
        raise ValueError("The proposed 2024–2025 final holdout remains reserved.")
    return start, end


def available_portfolios(run: SavedRun) -> list[Path]:
    return sorted(
        (path.parent for path in (run.path / "portfolios").glob("*/manifest.json")),
        reverse=True,
    )


def _sources(run: SavedRun) -> dict[str, str]:
    paths = [
        run.path / "report.json",
        run.path / "features.parquet",
        run.batch / "events.parquet",
        run.batch / "config.json",
        local_path(run.root, run.audit["canonical_path"]),
    ]
    return {str(path.resolve()): content_hash(path) for path in paths}


def build_baselines(run: SavedRun) -> tuple[Path, dict]:
    """Only the recorded score window is used; no model threshold is selected."""
    start, end = portfolio_window(run)
    verified = verify_run(run)
    if verified["status"] != "passed":
        raise ValueError("Source experiment failed verification; cannot simulate it.")
    features = run.features.loc[run.features["feature_eligible"], ["event_id"]]
    eligible = run.events.merge(features, on="event_id", how="inner", validate="one_to_one")
    eligible = eligible.loc[eligible["signal_session"].between(start, end)]
    # Neither predictions nor labels are passed to either baseline.
    results, metrics, accounting = {}, {}, {}
    for strategy in STRATEGIES:
        result = simulate_portfolio(
            run.bars, eligible, run.config, start=start, end=end, strategy=strategy
        )
        accounting[strategy] = verify_accounting(result, run.config)
        results[strategy] = result
        metrics[strategy] = portfolio_metrics(result, run.config.portfolio.initial_cash)
    destination = (
        run.path
        / "portfolios"
        / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8])
    )
    destination.mkdir(parents=True, exist_ok=False)
    files = {}
    for strategy, result in results.items():
        for name in TABLES:
            table = getattr(result, name)
            for extension in ("parquet", "csv"):
                file = destination / f"{strategy}_{name}.{extension}"
                if extension == "parquet":
                    table.to_parquet(file, index=False)
                else:
                    table.to_csv(file, index=False)
                files[file.name] = content_hash(file)
    code_root = Path(__file__).resolve().parents[1]
    report = {
        "schema_version": 1,
        "kind": "baseline_portfolio",
        "status": "verified_development",
        "created_utc": datetime.now(UTC).isoformat(),
        "source_run": str(run.path.resolve()),
        "start": str(start.date()),
        "end": str(end.date()),
        "eligible_events": len(eligible),
        "raw_detections": int(run.events["signal_session"].between(start, end).sum()),
        "strategies": list(STRATEGIES),
        "source_hashes": _sources(run),
        "code_hashes": {
            str(path.relative_to(code_root)): content_hash(path)
            for path in [
                *sorted((code_root / "portfolio").glob("*.py")),
                code_root / "execution.py",
            ]
        },
        "dependencies_sha256": content_hash(code_root.parents[1] / "uv.lock"),
        "execution": run.config.execution.model_dump(),
        "portfolio": run.config.portfolio.model_dump(),
        "metrics": metrics,
        "verification": accounting,
        "artifact_hashes": files,
        "limitations": [
            "Exploratory development results; convenience universe and adjusted synthetic units.",
            "Benchmark buy-and-hold has different exposure; it is market context.",
            "ML selection, exposure-matched comparison and robustness studies remain pending.",
        ],
    }
    # The manifest is written last; incomplete output directories are never listed.
    (destination / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return destination, report


def load_portfolio(run: SavedRun, path: Path) -> tuple[dict, dict[str, SimulationResult]]:
    report = json.loads((path / "manifest.json").read_text())
    if report["source_run"] != str(run.path.resolve()) or report["source_hashes"] != _sources(run):
        raise ValueError("Portfolio source artifacts changed; build a new baseline run.")
    if report["strategies"] != list(STRATEGIES):
        raise ValueError("Unsupported portfolio strategies.")
    expected = {
        f"{strategy}_{name}.{ext}"
        for strategy in STRATEGIES
        for name in TABLES
        for ext in ("csv", "parquet")
    }
    if set(report["artifact_hashes"]) != expected:
        raise ValueError("Portfolio artifact inventory is incomplete.")
    for name, digest in report["artifact_hashes"].items():
        if content_hash(path / name) != digest:
            raise ValueError(f"Portfolio artifact content hash mismatch: {name}")
    results = {}
    for strategy in STRATEGIES:
        result = SimulationResult(
            strategy,
            **{name: pd.read_parquet(path / f"{strategy}_{name}.parquet") for name in TABLES},
        )
        verify_accounting(result, run.config)
        if (
            portfolio_metrics(result, run.config.portfolio.initial_cash)
            != report["metrics"][strategy]
        ):
            raise ValueError(f"Portfolio metrics do not reconcile: {strategy}")
        results[strategy] = result
    return report, results
