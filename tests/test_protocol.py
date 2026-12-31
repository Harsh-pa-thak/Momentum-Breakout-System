"""The contract validator must reject leakage, extra trials and incomplete decisions."""

import json
from copy import deepcopy
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
import typer.rich_utils
import yaml
from click import unstyle
from pydantic import ValidationError
from typer.testing import CliRunner

from momentum_breakout.cli import app
from momentum_breakout.config import load_config
from momentum_breakout.evaluation.plan import load_plan
from momentum_breakout.evaluation.protocol import ResearchProtocol, load_protocol

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs/research_protocol.yaml"


@pytest.fixture
def values():
    return load_protocol(PROTOCOL).model_dump()


def test_frozen_contract_matches_recorded_foundation_and_development_plan():
    contract = load_protocol(PROTOCOL)
    base = load_config(ROOT / "configs/base.yaml")
    assert contract.status == contract.research.status == "frozen"
    assert contract.development == load_plan(ROOT / "configs/evaluation.yaml")
    assert contract.research.data.universe == base.data.universe
    assert contract.research.execution == base.execution
    assert contract.research.portfolio == base.portfolio
    assert len(contract.search.logistic_c) == 6
    assert len(contract.search.tree_settings) == 12
    final = contract.partitions[-1]
    assert final.fit_end == date(2022, 12, 31)
    assert final.calibration_start == date(2023, 1, 1)
    assert final.evaluation_start == date(2024, 1, 1)
    assert final.evaluation_end == date(2025, 12, 31)


@pytest.mark.parametrize("family,budget", [("logistic_c", 6), ("tree_settings", 12)])
def test_extra_base_settings_cannot_extend_the_budget(values, family, budget):
    values["search"][family] += (values["search"][family][0],)
    with pytest.raises(ValidationError, match=f"at most {budget}"):
        ResearchProtocol.model_validate(values)


@pytest.mark.parametrize("family", ["logistic_c", "tree_settings"])
def test_duplicate_settings_cannot_masquerade_as_distinct_trials(values, family):
    settings = list(values["search"][family])
    settings[-1] = deepcopy(settings[0])
    values["search"][family] = tuple(settings)
    with pytest.raises(ValidationError, match="unique"):
        ResearchProtocol.model_validate(values)


@pytest.mark.parametrize("block", [0, 3, 4])
@pytest.mark.parametrize("boundary", ["fit_end", "calibration_end"])
def test_labels_cannot_have_overlapping_fit_calibration_evaluation_windows(values, block, boundary):
    partition = values["partitions"][block]
    partition[boundary] = partition[
        "calibration_start" if boundary == "fit_end" else "evaluation_start"
    ]
    with pytest.raises(ValidationError, match="chronological"):
        ResearchProtocol.model_validate(values)


@pytest.mark.parametrize(
    "boundary,new_value",
    [("fit_start", date(2017, 1, 1)), ("evaluation_end", date(2026, 1, 1))],
)
def test_ordered_but_changed_final_dates_are_not_the_version_one_contract(
    values, boundary, new_value
):
    values["partitions"][-1][boundary] = new_value
    with pytest.raises(ValidationError, match="Partitions"):
        ResearchProtocol.model_validate(values)


def test_contiguous_but_shifted_calibration_year_is_rejected(values):
    values["partitions"][-1]["fit_end"] = date(2022, 6, 30)
    values["partitions"][-1]["calibration_start"] = date(2022, 7, 1)
    with pytest.raises(ValidationError, match="Partitions"):
        ResearchProtocol.model_validate(values)


@pytest.mark.parametrize(
    "section,key,new_value",
    [
        ("signal", "minimum_relative_volume", 2.0),
        ("execution", "fee_bps_per_side", 1.0),
        ("portfolio", "maximum_positions", 100),
    ],
)
def test_version_one_cannot_change_foundation_rules(values, section, key, new_value):
    values["research"][section][key] = new_value
    with pytest.raises(ValidationError, match="base signal, execution and portfolio"):
        ResearchProtocol.model_validate(values)


def test_early_holdout_or_later_development_is_rejected(values):
    values["development"]["development_end"] = date(2024, 1, 1)
    with pytest.raises(ValidationError, match="precede"):
        ResearchProtocol.model_validate(values)


@pytest.mark.parametrize("grid", [(0.5, 0.5), (0.6, 0.4), (0.0, 0.5), (0.5, 1.0)])
def test_invalid_threshold_grid_is_rejected(values, grid):
    values["threshold"]["grid"] = grid
    with pytest.raises(ValidationError, match="Thresholds"):
        ResearchProtocol.model_validate(values)


@pytest.mark.parametrize("section", ["search", "calibration", "threshold", "robustness"])
def test_missing_decisions_are_not_silently_defaulted(values, section):
    del values[section]
    with pytest.raises(ValidationError, match="Field required"):
        ResearchProtocol.model_validate(values)


def test_unknown_decision_is_rejected(values):
    values["search"]["extra_trials"] = 100
    with pytest.raises(ValidationError, match="extra_trials"):
        ResearchProtocol.model_validate(values)


def test_ablation_cannot_omit_or_duplicate_features(values):
    values["robustness"]["ablation_families"][0]["columns"] = ("return_20",)
    with pytest.raises(ValidationError, match="all 17 features"):
        ResearchProtocol.model_validate(values)


@pytest.mark.parametrize("multipliers", [(0.0, 1.0, 2.0), (0.0, 1.0, 2.0, 8.0)])
def test_cost_sensitivities_cannot_skip_required_scenarios(values, multipliers):
    values["robustness"]["cost_multipliers"] = multipliers
    with pytest.raises(ValidationError, match="Cost scenarios"):
        ResearchProtocol.model_validate(values)


def test_calibration_support_must_accommodate_both_classes(values):
    values["calibration"]["minimum_per_class"] = 20
    with pytest.raises(ValidationError, match="both class floors"):
        ResearchProtocol.model_validate(values)


@pytest.mark.parametrize("content", ["", "[]", "search: [\n"])
def test_unusable_yaml_fails_cleanly(tmp_path, content):
    source = tmp_path / "protocol.yaml"
    source.write_text(content)
    with pytest.raises(ValueError, match="mapping|Invalid protocol YAML"):
        load_protocol(source)


def test_yaml_strings_are_not_coerced_into_numbers(tmp_path):
    raw = yaml.safe_load(PROTOCOL.read_text())
    raw["search"]["logistic_c"][0] = "0.01"
    source = tmp_path / "protocol.yaml"
    source.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError, match="logistic_c"):
        load_protocol(source)


def test_protocol_cli_never_reads_market_data_or_fits(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Structural validation must not read market data or fit a model.")

    from sklearn.linear_model import LogisticRegression

    monkeypatch.setattr(pd, "read_parquet", forbidden)
    monkeypatch.setattr(pd, "read_csv", forbidden)
    monkeypatch.setattr(LogisticRegression, "fit", forbidden)
    result = CliRunner().invoke(app, ["validate-protocol", "--protocol", str(PROTOCOL)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["protocol_version"] == "1.0.0"


@pytest.mark.parametrize("force_terminal", [False, True])
def test_protocol_cli_explains_a_missing_file_without_traceback(monkeypatch, force_terminal):
    monkeypatch.setattr(typer.rich_utils, "FORCE_TERMINAL", force_terminal)
    monkeypatch.setattr(typer.rich_utils, "COLOR_SYSTEM", "standard" if force_terminal else None)
    result = CliRunner().invoke(
        app, ["validate-protocol", "--protocol", "/missing/protocol.yaml"], color=True
    )
    output = unstyle(result.output)
    assert result.exit_code == 2
    assert "--protocol" in output
    assert "Traceback" not in output
