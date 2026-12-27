"""Content-checked local snapshots; cached requests do not use the network."""

import json
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import pandas as pd

from momentum_breakout.data.providers import BarProvider


def content_hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Snapshot:
    path: Path
    metadata: dict
    frame: pd.DataFrame


class SnapshotStore:
    def __init__(self, root: Path):
        self.root = root

    def get(
        self,
        provider: BarProvider,
        symbol: str,
        start: date,
        end_exclusive: date,
        *,
        refresh: bool = False,
    ) -> Snapshot:
        if not re.fullmatch(r"[A-Z][A-Z0-9.-]*", symbol):
            raise ValueError("Invalid symbol.")
        if start >= end_exclusive:
            raise ValueError("Snapshot start must precede its exclusive end.")
        request = {
            "symbol": symbol,
            "start": start.isoformat(),
            "end_exclusive": end_exclusive.isoformat(),
            "provider": provider.provenance,
        }
        key = sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        folder = self.root / symbol / key
        pointer = folder / "latest.json"
        if pointer.exists() and not refresh:
            name = json.loads(pointer.read_text())["snapshot"]
            # A pointer must remain within this request's directory.
            if Path(name).name != name:
                raise ValueError("Invalid snapshot pointer.")
            return self.read(folder / name, expected_request=request)
        frame = provider.fetch(symbol, start, end_exclusive)
        if frame.empty:
            raise ValueError("Empty provider response cannot become a successful snapshot.")
        destination = folder / uuid4().hex
        destination.mkdir(parents=True, exist_ok=False)
        response = destination / "response.parquet"
        frame.to_parquet(response, engine="pyarrow", index=True)
        metadata = {
            "snapshot_id": destination.name,
            "fetched_at_utc": datetime.now(UTC).isoformat(),
            "request": request,
            "response_sha256": content_hash(response),
            "rows": len(frame),
            "note": "Provider-returned frame; not a point-in-time historical vintage.",
        }
        if hasattr(provider, "source_bytes"):
            (destination / "import_source.bin").write_bytes(provider.source_bytes)
        (destination / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        temporary = folder / f"pointer-{uuid4().hex}.tmp"
        temporary.write_text(json.dumps({"snapshot": destination.name}))
        temporary.replace(pointer)
        return self.read(destination, expected_request=request)

    @staticmethod
    def read(path: Path, expected_request: dict | None = None) -> Snapshot:
        metadata = json.loads((path / "metadata.json").read_text())
        if expected_request is not None and metadata["request"] != expected_request:
            raise ValueError("Snapshot request metadata does not match the cached request.")
        response = path / "response.parquet"
        if content_hash(response) != metadata["response_sha256"]:
            raise ValueError("Snapshot content hash mismatch; refusing modified provider bars.")
        return Snapshot(path, metadata, pd.read_parquet(response))
