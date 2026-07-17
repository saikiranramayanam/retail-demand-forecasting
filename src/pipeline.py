# src/pipeline.py

import pandas as pd
import gc
from pathlib import Path

from src.models.forecaster import LightGBMForecaster
from src.models.quantile_model import QuantileForecaster
from src.optimization.inventory_optimizer import InventoryOptimizer
from src.monitoring.metrics import ForecastMonitor

class ForecastingPipeline:
    """
    End-to-end Forecasting + Inventory Optimization Pipeline
    """

    def __init__(self, features, target, categorical_features):
        self.features = features
        self.target = target
        self.categorical_features = categorical_features

        self.forecaster = LightGBMForecaster()
        self.quantile_model = QuantileForecaster()
        self.optimizer = InventoryOptimizer()
        self.monitor = ForecastMonitor()
        
        # Ensure outputs folder exists
        self.output_path = Path("outputs")
        self.output_path.mkdir(exist_ok=True)

    def run(self, train_df, valid_df):

        print("Step 0: Preparing training data...")
        X_train = train_df[self.features].copy()
        y_train = train_df[self.target].copy()

        # Force categorical columns to int32 for stability
        for col in self.categorical_features:
            X_train.loc[:, col] = X_train[col].astype("int32")

        gc.collect()

        # ================================
        # 1. Train Main Forecast Model
        # ================================
        print("Step 1: Training main forecasting model...")

        self.forecaster.train(
            X_train,
            y_train,
            categorical_features=None
        )

        gc.collect()
        print("Step 1 Completed")

        # ================================
        # 2. Train Quantile Models
        # ================================
        print("Step 2: Training quantile models...")

        # Memory-safe sampling
        sampled_train = train_df.sample(frac=0.4, random_state=42)

        X_train_q = sampled_train[self.features].copy()
        y_train_q = sampled_train[self.target].copy()

        for col in self.categorical_features:
            X_train_q.loc[:, col] = X_train_q[col].astype("int32")

        self.quantile_model.train(
            X_train_q,
            y_train_q,
            categorical_features=None
        )

        gc.collect()
        print("Step 2 Completed")

        # ================================
        # 3. Generate Forecasts
        # ================================
        print("Step 3: Generating forecasts...")

        X_valid = valid_df[self.features].copy()

        for col in self.categorical_features:
            X_valid.loc[:, col] = X_valid[col].astype("int32")

        preds_quantiles = self.quantile_model.predict(X_valid)

        valid_df = valid_df.copy()
        valid_df["pred_p10"] = preds_quantiles[0.1]
        valid_df["pred_p50"] = preds_quantiles[0.5]
        valid_df["pred_p90"] = preds_quantiles[0.9]

        print("Step 3.5: Computing forecast monitoring metrics...")
        self.monitor.compute_metrics(valid_df)

        print("Step 3 Completed")

        # ================================
        # 🔥 NEW: Save Forecast Results
        # ================================
        print("Saving forecast_validation_results.csv...")

        forecast_cols = [
            "store_nbr",
            "item_nbr",
            "date",
            "unit_sales",
            "pred_p10",
            "pred_p50",
            "pred_p90"
        ]

        available_cols = [col for col in forecast_cols if col in valid_df.columns]

        valid_df[available_cols].to_csv(
            self.output_path / "forecast_validation_results.csv",
            index=False
        )

        # ================================
        # 4. Inventory Optimization
        # ================================
        print("Step 4: Computing inventory optimization...")

        inventory_df = self.optimizer.compute_inventory_metrics(valid_df)
        final_table = self.optimizer.build_final_table(inventory_df)

        print("Step 4 Completed")

        # ================================
        # 5. Save Final Output
        # ================================
        print("Step 5: Saving final_inventory_decisions.csv...")

        final_table.to_csv(
            self.output_path / "final_inventory_decisions.csv",
            index=False
        )

        print("Pipeline completed successfully.")

        return final_table