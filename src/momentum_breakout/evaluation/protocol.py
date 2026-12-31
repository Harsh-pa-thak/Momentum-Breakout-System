"""Structural validation of the frozen M4/M5 protocol; never reads market data."""

from datetime import date, timedelta
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import Field, model_validator

from momentum_breakout.config import (
    ExecutionConfig,
    PortfolioConfig,
    ResearchConfig,
    SignalConfig,
    StrictConfig,
)
from momentum_breakout.evaluation.plan import EvaluationPlan
from momentum_breakout.features.core import FEATURE_COLUMNS, FEATURE_VERSION


class TemporalPartition(StrictConfig):
    name: str
    fit_start: date
    fit_end: date
    calibration_start: date
    calibration_end: date
    evaluation_start: date
    evaluation_end: date

    @model_validator(mode="after")
    def ordered_boundaries(self) -> Self:
        if not (
            self.fit_start
            < self.fit_end
            < self.calibration_start
            < self.calibration_end
            < self.evaluation_start
            < self.evaluation_end
        ):
            raise ValueError("Fit, calibration and evaluation must be chronological and disjoint.")
        if (
            self.fit_end + timedelta(days=1) != self.calibration_start
            or self.calibration_end + timedelta(days=1) != self.evaluation_start
        ):
            raise ValueError("Partition boundaries must be contiguous calendar dates.")
        return self


class TreeSetting(StrictConfig):
    max_depth: int = Field(ge=1, le=4)
    learning_rate: float = Field(gt=0, le=0.3)
    n_estimators: int = Field(ge=1, le=500)


class SearchSettings(StrictConfig):
    logistic_c: tuple[float, ...] = Field(min_length=1, max_length=6)
    logistic_penalty: Literal["l2"]
    logistic_solver: Literal["lbfgs"]
    logistic_max_iter: Literal[2000]
    logistic_preprocessing: Literal["fit_only_standard_scaler"]
    tree_settings: tuple[TreeSetting, ...] = Field(min_length=1, max_length=12)
    tree_objective: Literal["binary:logistic"]
    tree_method: Literal["hist"]
    tree_n_jobs: Literal[1]
    tree_subsample: Literal[1.0]
    tree_colsample_bytree: Literal[1.0]
    tree_min_child_weight: Literal[1.0]
    tree_reg_lambda: Literal[1.0]
    tree_reg_alpha: Literal[0.0]
    tree_gamma: Literal[0.0]
    tree_scale_pos_weight: Literal[1.0]
    tree_preprocessing: Literal["none_finite_features_only"]
    early_stopping: Literal[False]
    primary_metric: Literal["macro_average_precision_minus_validation_prevalence"]
    tie_break: Literal["macro_brier_then_logistic_before_tree_then_setting_order"]
    tie_tolerance: Literal[1e-12]
    failed_trials: Literal["log_no_replacement_require_all_common_folds"]

    @model_validator(mode="after")
    def unique_settings(self) -> Self:
        if any(c <= 0 for c in self.logistic_c) or len(set(self.logistic_c)) != len(
            self.logistic_c
        ):
            raise ValueError("Logistic C values must be positive and unique.")
        keys = [setting.model_dump_json() for setting in self.tree_settings]
        if len(keys) != len(set(keys)):
            raise ValueError("Tree settings must be unique.")
        return self


class CalibrationSettings(StrictConfig):
    methods: tuple[Literal["none", "sigmoid"], ...]
    input: Literal["raw_margin_from_base_model_frozen_before_calibration"]
    sigmoid_c: Literal[1.0]
    sigmoid_solver: Literal["lbfgs"]
    sigmoid_max_iter: Literal[2000]
    minimum_events: int = Field(ge=30)
    minimum_per_class: int = Field(ge=5)
    selection: Literal["lowest_macro_brier_tie_none_on_common_development_folds"]
    insufficient_support: Literal["disable_sigmoid_globally_before_fits_final_shortfall_blocks"]
    refit_after_calibration: Literal[False]

    @model_validator(mode="after")
    def require_both_methods(self) -> Self:
        if self.methods != ("none", "sigmoid"):
            raise ValueError("Calibration must compare none and sigmoid in the recorded order.")
        if self.minimum_events < 2 * self.minimum_per_class:
            raise ValueError("Calibration event floor must accommodate both class floors.")
        return self


class ThresholdSettings(StrictConfig):
    grid: tuple[float, ...] = Field(min_length=1, max_length=10)
    comparison: Literal["probability_greater_equal"]
    objective: Literal["macro_annual_net_return_minus_daily_count_matched_volume"]
    cost_multiplier: Literal[1.0]
    minimum_executed_trades_per_fold: int = Field(ge=1)
    minimum_executed_trades_total: int = Field(ge=1)
    tie_break: Literal["higher_threshold"]
    tie_tolerance: Literal[1e-12]
    insufficient_support: Literal["no_threshold_no_final_evaluation"]

    @model_validator(mode="after")
    def ordered_grid(self) -> Self:
        if self.grid != tuple(sorted(set(self.grid))) or any(not 0 < p < 1 for p in self.grid):
            raise ValueError("Thresholds must be unique, increasing and strictly inside (0, 1).")
        if self.minimum_executed_trades_total < self.minimum_executed_trades_per_fold:
            raise ValueError("Total trade floor cannot be below the per-fold floor.")
        return self


class FeatureFamily(StrictConfig):
    name: str = Field(min_length=1)
    columns: tuple[str, ...] = Field(min_length=1)


class RobustnessSettings(StrictConfig):
    ablation_families: tuple[FeatureFamily, ...] = Field(min_length=7, max_length=7)
    ablation_policy: Literal["drop_one_family_refit_no_retuning_same_eligible_events"]
    cost_multipliers: tuple[float, ...]
    cost_policy: Literal["scale_slippage_and_fees_keep_base_labels_model_threshold"]
    market_slices: Literal["spy_return20_sign_cross_std20_fit_session_median"]
    minimum_slice_events: int = Field(ge=10)
    slice_shortfall: Literal["report_counts_and_null_metrics_no_regrouping"]
    resampling: Literal["paired_circular_moving_blocks_of_daily_calendar_returns"]
    primary_block_sessions: int = Field(ge=1)
    sensitivity_block_sessions: tuple[int, ...]
    bootstrap_replicates: int = Field(ge=1000)
    bootstrap_seed: int = Field(ge=0)
    confidence_level: Literal[0.95]
    interval: Literal["percentile"]
    uncertainty_metric: Literal["annualized_return_difference_252_sessions"]

    @model_validator(mode="after")
    def complete_robustness(self) -> Self:
        names = [family.name for family in self.ablation_families]
        columns = [column for family in self.ablation_families for column in family.columns]
        if len(set(names)) != len(names) or sorted(columns) != sorted(FEATURE_COLUMNS):
            raise ValueError("Ablation families must partition all 17 features exactly once.")
        if self.cost_multipliers != (0.0, 1.0, 2.0, 4.0):
            raise ValueError("Cost scenarios must be zero, base, 2x and 4x in order.")
        blocks = (self.primary_block_sessions, *self.sensitivity_block_sessions)
        if any(block < 1 for block in blocks) or len(set(blocks)) != len(blocks):
            raise ValueError("Resampling block lengths must be positive and unique.")
        return self


class ResearchProtocol(StrictConfig):
    schema_version: Literal[1]
    protocol_version: Literal["1.0.0"]
    status: Literal["frozen"]
    research: ResearchConfig
    development: EvaluationPlan
    feature_version: Literal[FEATURE_VERSION]
    partitions: tuple[TemporalPartition, ...]
    boundary_policy: Literal["signal_in_partition_exit_before_next_start_evaluation_exit_by_end"]
    common_folds: Literal["preflight_support_before_fits_same_folds_for_every_candidate"]
    search: SearchSettings
    calibration: CalibrationSettings
    threshold: ThresholdSettings
    robustness: RobustnessSettings
    final_policy: Literal["freeze_manifest_once_no_refit_no_redesign_without_new_holdout"]
    evidence_policy: Literal["2023_prototype_and_2020_2023_C1_results_already_inspected"]

    @model_validator(mode="after")
    def frozen_boundaries(self) -> Self:
        research, plan = self.research, self.development
        if research.status != "frozen" or research.random_seed != 42:
            raise ValueError("The research settings must be frozen with seed 42.")
        if plan != EvaluationPlan():
            raise ValueError("Version 1 retains the recorded development plan and support floors.")
        if (
            research.data.signal_start != plan.training_start
            or research.data.signal_end != plan.holdout_end
            or research.data.holdout_start != plan.holdout_start
        ):
            raise ValueError("Research dates must match the frozen development/holdout plan.")
        expected = []
        for year in (*plan.validation_years, plan.holdout_start.year):
            expected.append(
                TemporalPartition(
                    name=str(year) if year < plan.holdout_start.year else "final",
                    fit_start=plan.training_start,
                    fit_end=date(year - 2, 12, 31),
                    calibration_start=date(year - 1, 1, 1),
                    calibration_end=date(year - 1, 12, 31),
                    evaluation_start=date(year, 1, 1),
                    evaluation_end=date(year, 12, 31) if year < 2024 else plan.holdout_end,
                )
            )
        if self.partitions != tuple(expected):
            raise ValueError("Partitions must reserve the prior calendar year for calibration.")
        if (
            research.signal != SignalConfig()
            or research.execution != ExecutionConfig()
            or research.portfolio != PortfolioConfig()
        ):
            raise ValueError("Version 1 preserves the base signal, execution and portfolio rules.")
        return self


def _immutable_sequences(value):
    if isinstance(value, list):
        return tuple(_immutable_sequences(item) for item in value)
    if isinstance(value, dict):
        return {key: _immutable_sequences(item) for key, item in value.items()}
    return value


def load_protocol(path: Path) -> ResearchProtocol:
    """Load explicit settings, rejecting unknown keys, invalid dates and excess trials."""
    try:
        values = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid protocol YAML: {error}") from error
    if not isinstance(values, dict):
        raise ValueError("Research protocol must be a YAML mapping.")
    return ResearchProtocol.model_validate(_immutable_sequences(values))
