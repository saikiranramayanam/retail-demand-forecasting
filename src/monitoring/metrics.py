# src/monitoring/metrics.py

import pandas as pd
import numpy as np
from pathlib import Path


class ForecastMonitor:

    def __init__(self):
        self.output_path = Path("outputs")
        self.output_path.mkdir(exist_ok=True)

    @staticmethod
    def mape(actual, predicted):
        actual = np.where(actual == 0, 1, actual)
        return np.mean(np.abs((actual - predicted) / actual)) * 100

    def compute_metrics(self, df):
        """
        Compute forecasting performance metrics.
        """

        df = df.copy()

        # -------------------------
        # Row-level errors
        # -------------------------
        df["error"] = df["unit_sales"] - df["pred_p50"]
        df["abs_error"] = np.abs(df["error"])
        df["ape"] = np.abs(df["error"] / np.where(df["unit_sales"] == 0, 1, df["unit_sales"])) * 100

        # -------------------------
        # SKU-level aggregation
        # -------------------------
        sku_metrics = (
            df.groupby(["store_nbr", "item_nbr"])
            .agg(
                mean_actual=("unit_sales", "mean"),
                mean_pred=("pred_p50", "mean"),
                MAPE=("ape", "mean"),
                Bias=("error", "mean"),
                total_abs_error=("abs_error", "sum")
            )
            .reset_index()
        )

        # -------------------------
        # Flag poor performers
        # -------------------------
        sku_metrics["performance_flag"] = np.where(
            sku_metrics["MAPE"] > 30,
            "Underperforming",
            "OK"
        )

        # -------------------------
        # Save monitoring output
        # -------------------------
        sku_metrics.to_csv(
            self.output_path / "forecast_monitoring.csv",
            index=False
        )

        print("Forecast monitoring file saved.")

        return sku_metrics