import json
from pathlib import Path

import pytest
import typer.rich_utils
from click import unstyle
from typer.testing import CliRunner

from momentum_breakout.cli import app

CONFIG = str(Path(__file__).resolve().parents[1] / "configs/base.yaml")
runner = CliRunner()


def test_installed_cli_runs_the_offline_example():
    result = runner.invoke(app, ["worked-example", "--config", CONFIG])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["outcome"]["label"] == 1


@pytest.mark.parametrize("force_terminal", [False, True])
def test_cli_explains_an_invalid_config_path_without_a_traceback(monkeypatch, force_terminal):
    monkeypatch.setattr(typer.rich_utils, "FORCE_TERMINAL", force_terminal)
    monkeypatch.setattr(typer.rich_utils, "COLOR_SYSTEM", "standard" if force_terminal else None)
    result = runner.invoke(
        app, ["validate-config", "--config", "/nonexistent/config.yaml"], color=True
    )
    output = unstyle(result.output)
    assert result.exit_code == 2
    assert "--config" in output
    assert "config.yaml" in output
    assert "Traceback" not in output


def test_cli_explains_malformed_yaml_without_a_traceback(tmp_path):
    path = tmp_path / "malformed.yaml"
    path.write_text("signal: [\n", encoding="utf-8")
    result = runner.invoke(app, ["validate-config", "--config", str(path)])
    assert result.exit_code != 0
    assert "Invalid YAML" in result.output
    assert "Traceback" not in result.output
