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


@app.command("worked-example")
def worked_example(config: ConfigPath = Path("configs/base.yaml")) -> None:
    """Print the offline breakout, entry/exit schedule, and return calculation."""
    try:
        result = run_example(_load(config))
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="--config") from error
    typer.echo(json.dumps(result, indent=2))
