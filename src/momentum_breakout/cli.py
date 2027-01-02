"""Small commands that make the foundation reviewable without a notebook."""

import json
from pathlib import Path
from typing import Annotated

import typer

from momentum_breakout.config import ResearchConfig, load_config
from momentum_breakout.example import run_example

app = typer.Typer(no_args_is_help=True)
ConfigPath = Annotated[Path, typer.Option("--config", help="Path to the research YAML.")]


def _load(path: Path) -> ResearchConfig:
    try:
        return load_config(path)
    except (OSError, ValueError) as error:
        raise typer.BadParameter(str(error), param_hint="--config") from error


def _batch_path(batch: Path | None) -> Path:
    if batch is not None:
        return batch
    try:
        return Path(json.loads(Path("data/latest.json").read_text())["batch"])
    except (OSError, ValueError, KeyError) as error:
        raise typer.BadParameter("Run fetch first or supply --batch PATH.") from error


@app.command("validate-config")
def validate_config(config: ConfigPath = Path("configs/base.yaml")) -> None:
    """Validate and print the effective settings, including draft status."""
    typer.echo(_load(config).model_dump_json(indent=2))


@app.command("validate-protocol")
def validate_protocol(
    protocol: Annotated[Path, typer.Option(help="Path to the frozen research protocol.")] = Path(
        "configs/research_protocol.yaml"
    ),
) -> None:
    """Validate the M4/M5 contract without reading data, fitting or scoring."""
    from momentum_breakout.evaluation.protocol import load_protocol

    try:
        settings = load_protocol(protocol)
    except (OSError, ValueError) as error:
        raise typer.BadParameter(str(error), param_hint="--protocol") from error
    typer.echo(settings.model_dump_json(indent=2))


@app.command("worked-example")
def worked_example(config: ConfigPath = Path("configs/base.yaml")) -> None:
    """Print the offline breakout, entry/exit schedule, and return calculation."""
    try:
        result = run_example(_load(config))
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="--config") from error
    typer.echo(json.dumps(result, indent=2))


@app.command("fetch")
def fetch(
    config: ConfigPath = Path("configs/base.yaml"),
    data_root: Annotated[Path, typer.Option(help="Ignored local data directory.")] = Path("data"),
    full: Annotated[bool, typer.Option(help="Fetch all 50 stocks plus the benchmark.")] = False,
    refresh: Annotated[
        bool, typer.Option(help="Save a new snapshot instead of reusing cache.")
    ] = False,
) -> None:
    """Fetch and audit the four-symbol pilot, or the recorded full universe."""
    from momentum_breakout.data.pipeline import ingest
    from momentum_breakout.data.providers import YFinanceProvider

    settings = _load(config)
    symbols = (
        [*settings.data.universe, settings.data.benchmark]
        if full
        else [
            "AAPL",
            "NVDA",
            "JPM",
            settings.data.benchmark,
        ]
    )
    try:
        batch, report = ingest(
            settings, YFinanceProvider(), data_root, symbols, refresh=refresh, progress=typer.echo
        )
    except (ValueError, OSError) as error:
        raise typer.BadParameter(str(error)) from error
    typer.echo(f"Audit: {batch / 'audit.md'}")
    typer.echo(
        f"Dataset: {report['canonical_path'] or 'unavailable; see provider errors in audit'}"
    )
    if report["status"] != "passed":
        raise typer.Exit(code=1)


@app.command("import-data")
def import_data(
    symbol: str,
    source: Path,
    config: ConfigPath = Path("configs/base.yaml"),
    data_root: Path = Path("data"),
) -> None:
    """Import provider-shaped CSV/Parquet using the same snapshot and audit path."""
    from momentum_breakout.data.pipeline import ingest
    from momentum_breakout.data.providers import FileProvider

    try:
        batch, report = ingest(_load(config), FileProvider(source), data_root, [symbol])
    except (ValueError, OSError) as error:
        raise typer.BadParameter(str(error)) from error
    typer.echo(f"Audit: {batch / 'audit.md'}")
    if report["status"] != "passed":
        raise typer.Exit(code=1)


@app.command("build-events")
def build_events(
    batch: Annotated[Path | None, typer.Option(help="Batch directory; defaults to latest.")] = None,
    config: ConfigPath = Path("configs/base.yaml"),
) -> None:
    """Detect completed-bar breakouts and save an inspectable CSV and Parquet."""
    import pandas as pd

    from momentum_breakout.data.snapshots import content_hash
    from momentum_breakout.signals.breakouts import detect_breakouts

    try:
        batch = _batch_path(batch)
        settings = _load(config)
        report = json.loads((batch / "audit.json").read_text())
        if report["status"] != "passed" or not report["benchmark_available"]:
            raise ValueError("Resolve failed/quarantined symbols and benchmark coverage first.")
        path = Path(report["canonical_path"])
        if content_hash(path) != report["canonical_sha256"]:
            raise ValueError("Canonical dataset content hash mismatch.")
        if settings.model_dump_json(indent=2) + "\n" != (batch / "config.json").read_text():
            raise ValueError("Configuration differs from the batch; create a named new batch.")
        events = detect_breakouts(pd.read_parquet(path), settings)
        events.to_parquet(batch / "events.parquet", index=False)
        events.to_csv(batch / "events.csv", index=False)
        counts = events.assign(year=events["signal_session"].dt.year).groupby("year").size()
        typer.echo(f"Detected {len(events)} breakouts. CSV: {batch / 'events.csv'}")
        typer.echo(counts.to_string())
    except (ValueError, OSError, KeyError) as error:
        raise typer.BadParameter(str(error)) from error


@app.command("prototype")
def prototype(
    batch: Annotated[Path | None, typer.Option(help="Passed batch; defaults to latest.")] = None,
    config: ConfigPath = Path("configs/base.yaml"),
    output_root: Path = Path("artifacts/prototypes"),
) -> None:
    """Train one earlier-years logistic model and save 2023 development predictions."""
    from momentum_breakout.models.prototype import run_prototype

    try:
        destination, report = run_prototype(_batch_path(batch), _load(config), output_root)
    except (ValueError, OSError, KeyError) as error:
        raise typer.BadParameter(str(error)) from error
    typer.echo(f"Report: {destination / 'report.md'}")
    typer.echo(f"Predictions: {destination / 'predictions.csv'}")
    typer.echo(
        f"Training events: {report['training_events']}; "
        f"2023 evaluation: {report['evaluation_events']}"
    )
    typer.echo("Development prototype only. Proposed 2024–2025 final holdout unused.")


@app.command("validate-data")
def validate_data(
    batch: Annotated[Path | None, typer.Option(help="Batch directory; defaults to latest.")] = None,
) -> None:
    """Rebuild each canonical symbol from retained snapshots, without downloading."""
    import pandas as pd

    from momentum_breakout.data.canonical import canonicalize
    from momentum_breakout.data.snapshots import SnapshotStore, content_hash

    try:
        batch = _batch_path(batch)
        audit = json.loads((batch / "audit.json").read_text())
        settings = ResearchConfig.model_validate_json((batch / "config.json").read_text())
        if audit["status"] != "passed":
            raise ValueError(
                "Batch is incomplete; inspect audit.json and resolve exclusions first."
            )
        tables = []
        for record in audit["results"]:
            source = SnapshotStore.read(Path(record["snapshot_path"]))
            rebuilt, report = canonicalize(source, settings.signal.lookback_sessions)
            if report["status"] != "passed":
                raise ValueError(f"{record['symbol']}: snapshot no longer passes validation.")
            path = Path(record["canonical_path"])
            if content_hash(path) != record["canonical_sha256"]:
                raise ValueError(f"{record['symbol']}: canonical hash mismatch.")
            pd.testing.assert_frame_equal(rebuilt, pd.read_parquet(path))
            tables.append(rebuilt)
        combined = pd.concat(tables, ignore_index=True).sort_values(["symbol", "session"])
        path = Path(audit["canonical_path"])
        if content_hash(path) != audit["canonical_sha256"]:
            raise ValueError("Combined canonical dataset hash mismatch.")
        pd.testing.assert_frame_equal(
            combined.reset_index(drop=True), pd.read_parquet(path).reset_index(drop=True)
        )
    except (ValueError, OSError, KeyError, AssertionError) as error:
        raise typer.BadParameter(str(error)) from error
    typer.echo(
        f"Verified {len(tables)} symbol snapshots and {len(combined)} canonical bars offline."
    )


@app.command("verify-run")
def verify_saved_run(
    run: Annotated[
        Path | None, typer.Option(help="Saved prototype directory; defaults to latest.")
    ] = None,
    output: Path = Path("artifacts/verification/latest.json"),
) -> None:
    """Independently reconcile saved data, detection, features, labels, and predictions."""
    from momentum_breakout.dashboard.artifacts import available_runs, load_saved_run
    from momentum_breakout.dashboard.verification import verify_run, write_verification

    root = Path.cwd()
    try:
        candidates = available_runs(root)
        if run is None and not candidates:
            raise ValueError("No supported saved model run. Run prototype first.")
        report = verify_run(load_saved_run(root, run or candidates[0]))
        write_verification(report, output)
    except (OSError, ValueError, KeyError) as error:
        raise typer.BadParameter(str(error)) from error
    for check in report["checks"]:
        typer.echo(f"{check['status'].upper()}: {check['check']} — {check['detail']}")
    typer.echo(f"Verification report: {output}")
    if report["status"] != "passed":
        raise typer.Exit(code=1)


@app.command("backtest")
def backtest(
    run: Annotated[Path | None, typer.Option(help="Saved experiment; defaults to latest.")] = None,
) -> None:
    """Save verified daily baseline portfolios for a saved experiment's scoring window."""
    from momentum_breakout.dashboard.artifacts import available_runs, load_saved_run
    from momentum_breakout.portfolio.artifacts import build_baselines

    root = Path.cwd()
    try:
        candidates = available_runs(root)
        if run is None and not candidates:
            raise ValueError(
                "No saved experiment found. Run prototype or score uploaded CSVs first."
            )
        path, report = build_baselines(load_saved_run(root, run or candidates[0]))
    except (OSError, ValueError, KeyError) as error:
        raise typer.BadParameter(str(error)) from error
    typer.echo(f"Verified portfolio artifacts: {path}")
    for name, metrics in report["metrics"].items():
        typer.echo(
            f"{name}: {metrics['trade_count']} trades; "
            f"final equity {metrics['final_equity']:,.2f}; "
            f"net return {metrics['net_total_return']:.2%}"
        )
    typer.echo("Development results; benchmark exposure differs. 2024–2025 holdout unused.")


@app.command("evaluate")
def evaluate(
    run: Annotated[
        Path | None, typer.Option(help="Original experiment; latest original by default.")
    ] = None,
    plan: Annotated[Path, typer.Option(help="Recorded development evaluation protocol.")] = Path(
        "configs/evaluation.yaml"
    ),
    audit_only: Annotated[
        bool, typer.Option(help="Save support tables without fitting models.")
    ] = False,
) -> None:
    """Audit support and evaluate C=1 logistic on purged expanding annual folds."""
    from momentum_breakout.dashboard.artifacts import available_runs, load_saved_run
    from momentum_breakout.evaluation.artifacts import run_evaluation
    from momentum_breakout.evaluation.plan import load_plan

    root = Path.cwd()
    try:
        if run is None:
            candidates = [
                path
                for path in available_runs(root)
                if json.loads((path / "report.json").read_text()).get("kind") != "own_data_scoring"
            ]
            if not candidates:
                raise ValueError("No original research experiment. Run prototype first.")
            run = candidates[0]
        path, report = run_evaluation(
            load_saved_run(root, run), load_plan(plan), audit_only=audit_only, progress=typer.echo
        )
    except (OSError, ValueError, KeyError, AssertionError) as error:
        raise typer.BadParameter(str(error) or "Evaluation reconciliation failed.") from error
    typer.echo(f"Verified evaluation: {path}")
    typer.echo(
        f"Status: {report['status']}; usable folds: {report['usable_folds']}; "
        f"completed models: {report['completed_folds']}"
    )
    typer.echo("Development only. 2024–2025 holdout unused; no threshold or model search.")
    if report["blockers"] or report["status"] == "partial_evaluation":
        typer.echo("Inspect the support tables/trials before further experiments.")
        raise typer.Exit(code=1)


@app.command("search-models")
def search_models(
    run: Annotated[Path | None, typer.Option(help="Original saved research experiment.")] = None,
    protocol: Annotated[Path, typer.Option(help="Frozen bounded-search contract.")] = Path(
        "configs/research_protocol.yaml"
    ),
    audit_only: Annotated[
        bool, typer.Option(help="Save preflight support without fitting.")
    ] = False,
) -> None:
    """Search logistic/XGBoost and calibration; stop before portfolio threshold selection."""
    from momentum_breakout.dashboard.artifacts import available_runs, load_saved_run
    from momentum_breakout.evaluation.protocol import load_protocol
    from momentum_breakout.evaluation.search_artifacts import build_search

    root = Path.cwd()
    try:
        contract = load_protocol(protocol)
        if run is None:
            candidates = [
                path
                for path in available_runs(root)
                if json.loads((path / "report.json").read_text()).get("kind") != "own_data_scoring"
            ]
            if not candidates:
                raise ValueError("No original research experiment. Run prototype first.")
            run = candidates[0]
        path, report = build_search(
            load_saved_run(root, run),
            contract,
            protocol_text=protocol.read_text(),
            audit_only=audit_only,
            progress=typer.echo,
        )
    except (OSError, ValueError, KeyError, AssertionError) as error:
        raise typer.BadParameter(str(error) or "Search reconciliation failed.") from error
    typer.echo(f"Verified model search: {path}")
    typer.echo(f"Status: {report['status']}")
    typer.echo(json.dumps(report["selection"], indent=2))
    typer.echo("Stopped before threshold/ML portfolio comparisons and robustness; holdout unused.")
    if report["status"] not in ("audit_only", "models_selected"):
        raise typer.Exit(code=1)
