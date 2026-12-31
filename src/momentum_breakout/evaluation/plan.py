"""The original fixed-C development plan, retained alongside the frozen M4/M5 protocol."""

from datetime import date
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import Field, model_validator

from momentum_breakout.config import StrictConfig


class EvaluationPlan(StrictConfig):
    schema_version: Literal[1] = 1
    name: str = "expanding-development-v1"
    training_start: date = date(2016, 1, 1)
    development_end: date = date(2023, 12, 31)
    holdout_start: date = date(2024, 1, 1)
    holdout_end: date = date(2025, 12, 31)
    validation_years: tuple[int, ...] = (2020, 2021, 2022, 2023)
    minimum_training_events: int = Field(default=30, ge=2)
    minimum_training_per_class: int = Field(default=5, ge=1)
    minimum_validation_events: int = Field(default=10, ge=2)
    minimum_validation_per_class: int = Field(default=5, ge=1)
    minimum_usable_folds: int = Field(default=3, ge=3)
    logistic_c: Literal[1.0] = 1.0
    logistic_max_iter: Literal[2000] = 2000

    @model_validator(mode="after")
    def validate_boundaries(self) -> Self:
        if self.holdout_start != date(2024, 1, 1) or self.holdout_end != date(2025, 12, 31):
            raise ValueError("The proposed 2024–2025 holdout remains reserved.")
        if not self.training_start < self.development_end < self.holdout_start:
            raise ValueError("Development must precede the reserved holdout.")
        years = self.validation_years
        if not years or years != tuple(sorted(set(years))):
            raise ValueError("Validation years must be unique and increasing.")
        if self.minimum_usable_folds > len(years):
            raise ValueError("The plan needs at least minimum_usable_folds validation years.")
        if years[0] <= self.training_start.year:
            raise ValueError("Validation needs an earlier training history.")
        if date(years[-1], 12, 31) > self.development_end:
            raise ValueError("All complete validation years must fit inside development.")
        return self


def load_plan(path: Path) -> EvaluationPlan:
    try:
        values = yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid evaluation YAML: {error}") from error
    if not isinstance(values, dict):
        raise ValueError("Evaluation plan must be a YAML mapping.")
    if isinstance(values.get("validation_years"), list):
        values["validation_years"] = tuple(values["validation_years"])
    return EvaluationPlan.model_validate(values)
