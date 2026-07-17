# src/models/quantile_model.py

import lightgbm as lgb
import numpy as np
import gc
from src.config import QUANTILE_PARAMS


class QuantileForecaster:
    """
    Quantile-based forecasting model for uncertainty estimation.
    Trains separate models for different quantiles.
    """

    def __init__(self, quantiles=[0.1, 0.5, 0.9]):
        self.quantiles = quantiles
        self.models = {}
        self.is_trained = False

    def _build_model(self, alpha):
        params = QUANTILE_PARAMS.copy()

        # Force stable training
        params.update({
            "objective": "quantile",
            "alpha": alpha,
            "force_col_wise": True,
            "max_bin": 255,
            "verbosity": -1
        })

        return lgb.LGBMRegressor(**params)

    def train(self, X_train, y_train, categorical_features=None):
        """
        Train separate LightGBM models for each quantile.
        (Categorical features already converted to int32 in pipeline)
        """

        for q in self.quantiles:
            print(f"Training quantile model: {q}")

            model = self._build_model(alpha=q)

            model.fit(
                X_train,
                y_train
            )

            self.models[q] = model
            gc.collect()

        self.is_trained = True

    def predict_log(self, X):
        """
        Predict quantiles in log space.
        Returns dict {quantile: predictions}
        """

        if not self.is_trained:
            raise Exception("Quantile models not trained yet.")

        preds = {}
        for q, model in self.models.items():
            preds[q] = model.predict(X)

        return preds

    def predict(self, X):
        """
        Predict quantiles in original sales scale.
        Returns dict {quantile: predictions}
        """

        preds_log = self.predict_log(X)

        preds = {}
        for q, values in preds_log.items():
            vals = np.expm1(values)
            vals = np.maximum(vals, 0)
            preds[q] = vals

        # Enforce monotonic ordering (prevent quantile crossing)
        if 0.1 in preds and 0.5 in preds and 0.9 in preds:
            preds[0.1] = np.minimum(preds[0.1], preds[0.5])
            preds[0.9] = np.maximum(preds[0.9], preds[0.5])
            preds[0.1] = np.minimum(preds[0.1], preds[0.9])
            preds[0.9] = np.maximum(preds[0.1], preds[0.9])

        return preds