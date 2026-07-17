# src/main.py

import pandas as pd
from src.pipeline import ForecastingPipeline

# -------------------------
# Define constants
# -------------------------

FEATURES = [
    "store_nbr",
    "item_nbr",
    "day_of_week",
    "month",
    "week_of_year",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "rolling_std_7",
    "rolling_std_14",
    "rolling_std_28",
    "item_daily_avg"
]

TARGET = "log_sales"

CATEGORICAL_FEATURES = [
    "store_nbr",
    "item_nbr",
    "day_of_week",
    "month",
    "week_of_year"
]


def main():

    print("Loading processed dataset...")
    df = pd.read_csv("data/processed/train_features.csv", parse_dates=["date"])

    # Time-based split (same logic as notebook)
    split_date = df["date"].max() - pd.Timedelta(days=30)

    train_df = df[df["date"] < split_date]
    valid_df = df[df["date"] >= split_date]

    pipeline = ForecastingPipeline(
        features=FEATURES,
        target=TARGET,
        categorical_features=CATEGORICAL_FEATURES
    )

    final_table = pipeline.run(train_df, valid_df)

    print("Saving final business output...")
    final_table.to_csv("data/processed/final_inventory_decisions.csv", index=False)

    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()