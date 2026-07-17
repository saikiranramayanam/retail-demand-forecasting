# src/models/forecaster.py

import lightgbm as lgb
import numpy as np
from src.config import LGB_PARAMS


class LightGBMForecaster:
    """
    Enterprise-grade LightGBM forecasting model
    """

    def __init__(self):
        # Force stable training mode
        stable_params = LGB_PARAMS.copy()
        stable_params.update({
            "force_col_wise": True,
            "max_bin": 255,
            "verbosity": -1
        })

        self.model = lgb.LGBMRegressor(**stable_params)
        self.is_trained = False

    def train(self, X_train, y_train, categorical_features=None):
        """
        Train the forecasting model
        """

        # Convert categorical features to int32 manually
        if categorical_features is not None:
            for col in categorical_features:
                X_train.loc[:, col] = X_train[col].astype("int32")

        self.model.fit(
            X_train,
            y_train
        )

        self.is_trained = True

    def predict_log(self, X):
        """
        Predict in log space
        """
        if not self.is_trained:
            raise Exception("Model not trained yet.")

        return self.model.predict(X)

    def predict(self, X):
        """
        Predict in original sales scale
        """
        preds_log = self.predict_log(X)
        preds = np.expm1(preds_log)
        preds = np.maximum(preds, 0)
        return preds