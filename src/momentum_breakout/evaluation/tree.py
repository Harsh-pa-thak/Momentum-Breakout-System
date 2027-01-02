"""Explicit numeric/feature-name adapter for the pinned CPU XGBoost estimator."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from momentum_breakout.features.core import FEATURE_COLUMNS


@dataclass
class CPUBoosterClassifier:
    estimator: object

    @staticmethod
    def _values(features):
        if not isinstance(features, pd.DataFrame) or features.columns.tolist() != FEATURE_COLUMNS:
            raise ValueError("feature_names mismatch: supply the recorded ordered feature columns.")
        values = features.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Tree features must be finite; no imputation is allowed.")
        return values

    def fit(self, features, labels):
        # XGBoost 3.1.3 can select pandas' NumPy interface before its named-frame
        # adapter. Use an explicit numeric matrix and retain its actual column
        # order in the booster; predictions use a named DMatrix consistently.
        self.estimator.fit(self._values(features), np.asarray(labels, dtype=int))
        self.get_booster().feature_names = list(FEATURE_COLUMNS)
        return self

    def get_params(self, deep=True):
        return self.estimator.get_params(deep=deep)

    def get_booster(self):
        return self.estimator.get_booster()

    @property
    def feature_names_in_(self):
        return np.asarray(self.get_booster().feature_names)

    @property
    def n_features_in_(self):
        return self.estimator.n_features_in_

    def _scores(self, features, *, output_margin=False):
        from xgboost import DMatrix

        matrix = DMatrix(self._values(features), feature_names=list(FEATURE_COLUMNS), nthread=1)
        return self.get_booster().predict(matrix, output_margin=output_margin)

    def predict(self, features, *, output_margin=False):
        scores = self._scores(features, output_margin=output_margin)
        return scores if output_margin else (scores >= 0.5).astype(int)

    def predict_proba(self, features):
        positive = self._scores(features)
        return np.column_stack([1.0 - positive, positive])
