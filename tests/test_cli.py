import json
from pathlib import Path

from typer.testing import CliRunner

from momentum_breakout.cli import app

CONFIG = str(Path(__file__).resolve().parents[1] / "configs/base.yaml")
runner = CliRunner()


def test_installed_cli_runs_the_offline_example():
    result = runner.invoke(app, ["worked-example", "--config", CONFIG])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["outcome"]["label"] == 1


def test_cli_explains_an_invalid_config_path_without_a_traceback():
    result = runner.invoke(app, ["validate-config", "--config", "/nonexistent/config.yaml"])
    assert result.exit_code != 0
    assert "--config" in result.output
    assert "Traceback" not in result.output


def test_cli_explains_malformed_yaml_without_a_traceback(tmp_path):
    path = tmp_path / "malformed.yaml"
    path.write_text("signal: [\n", encoding="utf-8")
    result = runner.invoke(app, ["validate-config", "--config", str(path)])
    assert result.exit_code != 0
    assert "Invalid YAML" in result.output
    assert "Traceback" not in result.output
