"""One auditable ingestion batch; failures remain visible alongside successes."""

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import pandas as pd

from momentum_breakout.config import ResearchConfig
from momentum_breakout.data.canonical import canonicalize
from momentum_breakout.data.providers import BarProvider
from momentum_breakout.data.snapshots import SnapshotStore, content_hash


def ingest(
    config: ResearchConfig,
    provider: BarProvider,
    root: Path,
    symbols: Sequence[str],
    *,
    refresh: bool = False,
    progress: Callable[[str], None] | None = None,
) -> tuple[Path, dict]:
    if not config.data.download_start or not config.data.download_end_exclusive:
        raise ValueError("Set download_start and download_end_exclusive before ingestion.")
    allowed = set(config.data.universe) | {config.data.benchmark}
    if not symbols or len(set(symbols)) != len(symbols) or set(symbols) - allowed:
        raise ValueError("Request unique symbols from the documented universe or benchmark.")
    batch = root / "batches" / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8])
    batch.mkdir(parents=True, exist_ok=False)
    store = SnapshotStore(root / "snapshots")
    results, tables = [], []
    for symbol in symbols:
        if progress:
            progress(f"{symbol}: fetching or reusing an immutable snapshot")
        record = {"symbol": symbol}
        try:
            snapshot = store.get(
                provider,
                symbol,
                config.data.download_start,
                config.data.download_end_exclusive,
                refresh=refresh,
            )
            record.update(
                snapshot_id=snapshot.metadata["snapshot_id"], snapshot_path=str(snapshot.path)
            )
            bars, audit = canonicalize(snapshot, config.signal.lookback_sessions)
            record.update(audit)
            destination = batch / f"{symbol}.parquet"
            bars.to_parquet(destination, index=False)
            record.update(
                canonical_path=str(destination), canonical_sha256=content_hash(destination)
            )
            # Quarantined data remains inspectable, but is never silently promoted.
            if record["status"] == "passed":
                tables.append(bars)
        except Exception as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
        results.append(record)
        if progress:
            progress(f"{symbol}: {record['status']} ({record.get('rows', 0)} rows)")
    config_json = config.model_dump_json(indent=2)
    (batch / "config.json").write_text(config_json + "\n")
    canonical_path = batch / "bars.parquet"
    if tables:
        combined = pd.concat(tables, ignore_index=True).sort_values(["symbol", "session"])
        combined.to_parquet(canonical_path, index=False)
    passed = [row["symbol"] for row in results if row["status"] == "passed"]
    report = {
        "batch_id": batch.name,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "status": "passed" if len(passed) == len(symbols) else "incomplete",
        "config_sha256": sha256(config_json.encode()).hexdigest(),
        "provider": provider.provenance,
        "requested_symbols": list(symbols),
        "passed_symbols": passed,
        "benchmark_available": config.data.benchmark in passed,
        "benchmark_alignment": "full requested exchange calendar"
        if config.data.benchmark in passed
        else "unavailable",
        "canonical_path": str(canonical_path) if tables else None,
        "canonical_sha256": content_hash(canonical_path) if tables else None,
        "results": results,
        "limitations": [
            "Convenience universe; survivorship bias; no delisted-stock coverage.",
            "Retrospective adjusted synthetic prices, not historical executable quotes.",
            "Provider-returned frames retained, not original HTTP response bytes.",
            "No outcomes, labels, performance metrics, or model fitting in ingestion.",
        ],
    }
    (batch / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# Data ingestion audit",
        "",
        f"Batch: `{batch.name}`",
        "",
        f"Status: **{report['status']}**; {len(passed)}/{len(symbols)} symbols passed.",
        "",
        "| Symbol | Status | Rows | Missing sessions | Invalid sessions | Split events |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            f"| {row['symbol']} | {row['status']} | {row.get('rows', 0)} | "
            f"{len(row.get('missing_sessions', []))} | {len(row.get('invalid_sessions', []))} | "
            f"{len(row.get('split_events', []))} |"
        )
        if "error" in row:
            lines.append(f"\n{row['symbol']} error: {row['error']}\n")
    lines += ["", "See audit.json for every gap, action, exclusion, and source hash.", ""]
    (batch / "audit.md").write_text("\n".join(lines))
    # Latest is a convenience pointer; each batch and provider response is retained.
    (root / "latest.json").write_text(json.dumps({"batch": str(batch)}, indent=2) + "\n")
    return batch, report
