#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
smoke_root="$(mktemp -d)"
trap 'rm -rf "$smoke_root"' EXIT

# Use locked runtime versions, but install the built distributions, never the
# editable project. Neither local ignored data nor the checkout is on sys.path.
uv export --project "$repo_root" --locked --no-dev --no-emit-project --no-hashes \
  --format requirements-txt --output-file "$smoke_root/constraints.txt"

for distribution in "$repo_root"/dist/*.whl "$repo_root"/dist/*.tar.gz; do
  test -f "$distribution"
  environment="$smoke_root/$(basename "$distribution").venv"
  uv venv --python 3.12 "$environment"
  uv pip install --python "$environment/bin/python" \
    --constraint "$smoke_root/constraints.txt" "$distribution"

  (
    cd "$smoke_root"
    "$environment/bin/python" -I - <<'PY'
import importlib.metadata
import sys
from pathlib import Path

import momentum_breakout
from momentum_breakout.evaluation.search import SearchResult
from momentum_breakout.evaluation.search_artifacts import build_search

assert Path(momentum_breakout.__file__).is_relative_to(Path(sys.prefix))
print("Installed momentum-breakout", importlib.metadata.version("momentum-breakout"))
assert SearchResult is not None and callable(build_search)
PY
    "$environment/bin/momentum-breakout" validate-config \
      --config "$repo_root/configs/base.yaml" > config.json
    "$environment/bin/momentum-breakout" worked-example \
      --config "$repo_root/configs/base.yaml" > example.json
    "$environment/bin/momentum-breakout" validate-protocol \
      --protocol "$repo_root/configs/research_protocol.yaml" > protocol.json
    "$environment/bin/python" -I - <<'PY'
import json
from pathlib import Path

assert json.loads(Path("example.json").read_text())["outcome"]["label"] == 1
assert isinstance(json.loads(Path("config.json").read_text()), dict)
assert json.loads(Path("protocol.json").read_text())["protocol_version"] == "1.0.0"
PY
  )
done
