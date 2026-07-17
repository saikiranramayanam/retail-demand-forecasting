# src/optimization/inventory_optimizer.py

import numpy as np
import pandas as pd
from src.config import (
    ORDERING_COST,
    HOLDING_COST,
    LEAD_TIME_DAYS,
    SERVICE_Z,
    DAYS_PER_YEAR
)


class InventoryOptimizer:
    """
    Inventory Optimization Engine
    Converts forecasts + uncertainty into:
    - Safety Stock
    - Reorder Point
    - EOQ
    """

    def __init__(self):
        self.ordering_cost = ORDERING_COST
        self.holding_cost = HOLDING_COST
        self.lead_time = LEAD_TIME_DAYS
        self.z = SERVICE_Z
        self.days_per_year = DAYS_PER_YEAR

    def compute_forecast_std(self, p10, p90):
        """
        Approximate daily forecast standard deviation
        using quantile difference.
        """
        return (p90 - p10) / 2.56

    def compute_inventory_metrics(self, df):
        """
        df must contain:
        - store_nbr
        - item_nbr
        - pred_p50
        - pred_p10
        - pred_p90
        """

        df = df.copy()

        # 1️⃣ Forecast Std
        df["forecast_std"] = self.compute_forecast_std(
            df["pred_p10"],
            df["pred_p90"]
        )

        # 2️⃣ Lead Time Demand
        df["lead_time_demand"] = df["pred_p50"] * self.lead_time

        # 3️⃣ Lead Time Std
        df["lead_time_std"] = df["forecast_std"] * np.sqrt(self.lead_time)

        # 4️⃣ Safety Stock
        df["safety_stock"] = self.z * df["lead_time_std"]

        # 5️⃣ Reorder Point
        df["reorder_point"] = df["lead_time_demand"] + df["safety_stock"]

        # 6️⃣ Annual Demand
        df["annual_demand"] = df["pred_p50"] * self.days_per_year

        # 7️⃣ EOQ
        df["eoq"] = np.sqrt(
            (2 * df["annual_demand"] * self.ordering_cost) /
            self.holding_cost
        )

        # Clean & Round
        df["safety_stock"] = np.ceil(df["safety_stock"])
        df["reorder_point"] = np.ceil(df["reorder_point"])
        df["eoq"] = np.ceil(df["eoq"])

        return df

    def build_final_table(self, df):
        """
        Aggregates to one row per (store, item)
        """

        final_table = (
            df.groupby(["store_nbr", "item_nbr"])
            .agg({
                "pred_p50": "mean",
                "safety_stock": "mean",
                "reorder_point": "mean",
                "eoq": "mean"
            })
            .reset_index()
        )

        final_table.rename(columns={
            "pred_p50": "avg_daily_demand"
        }, inplace=True)

        final_table["avg_daily_demand"] = final_table["avg_daily_demand"].round(2)
        final_table["safety_stock"] = np.ceil(final_table["safety_stock"])
        final_table["reorder_point"] = np.ceil(final_table["reorder_point"])
        final_table["eoq"] = np.ceil(final_table["eoq"])

        return final_table