import pandas as pd
import numpy as np


def build_features(df):
    """
    Build all forecasting features.
    Returns:
        df (DataFrame with features)
        FEATURES (list)
        TARGET (str)
    """

    df = df.copy()
    df = df.sort_values(["store_nbr", "item_nbr", "date"])

    # Clip negative sales
    df["unit_sales"] = df["unit_sales"].clip(lower=0)

    # -------------------------
    # Time Features
    # -------------------------
    df["day_of_week"] = df["date"].dt.dayofweek
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype("int16")
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype("int8")
    df["day_of_month"] = df["date"].dt.day
    df["quarter"] = df["date"].dt.quarter

    # -------------------------
    # Lag Features
    # -------------------------
    lags = [1, 7, 14, 28]
    for lag in lags:
        df[f"lag_{lag}"] = (
            df.groupby(["store_nbr", "item_nbr"])["unit_sales"]
            .shift(lag)
        )

    # -------------------------
    # Rolling Features
    # -------------------------
    windows = [7, 14, 28]
    for window in windows:
        df[f"rolling_mean_{window}"] = (
            df.groupby(["store_nbr", "item_nbr"])["unit_sales"]
            .shift(1)
            .rolling(window)
            .mean()
        )

        df[f"rolling_std_{window}"] = (
            df.groupby(["store_nbr", "item_nbr"])["unit_sales"]
            .shift(1)
            .rolling(window)
            .std()
        )

    # -------------------------
    # Promotion Features
    # -------------------------
    df["promo_duration"] = (
        df.groupby(["store_nbr", "item_nbr"])["onpromotion"]
        .transform(lambda x: x * (x.groupby((x != x.shift()).cumsum()).cumcount() + 1))
    )

    df["days_since_promo"] = (
        df.groupby(["store_nbr", "item_nbr"])["onpromotion"]
        .transform(lambda x: (~x).groupby((x != x.shift()).cumsum()).cumcount())
    )

    df["promo_lag_1"] = (
        df.groupby(["store_nbr", "item_nbr"])["onpromotion"]
        .shift(1)
    )

    # -------------------------
    # Hierarchical Aggregates
    # -------------------------
    store_daily_avg = (
        df.groupby(["store_nbr", "date"])["unit_sales"]
        .mean()
        .reset_index()
        .rename(columns={"unit_sales": "store_daily_avg"})
    )

    df = df.merge(store_daily_avg, on=["store_nbr", "date"], how="left")

    item_daily_avg = (
        df.groupby(["item_nbr", "date"])["unit_sales"]
        .mean()
        .reset_index()
        .rename(columns={"unit_sales": "item_daily_avg"})
    )

    df = df.merge(item_daily_avg, on=["item_nbr", "date"], how="left")

    # -------------------------
    # Target
    # -------------------------
    df["log_sales"] = np.log1p(df["unit_sales"])

    # Drop only rows missing lag features
    lag_cols = [f"lag_{l}" for l in lags]
    df = df.dropna(subset=lag_cols)

    # -------------------------
    # Feature List
    # -------------------------
    FEATURES = [
        "store_nbr",
        "item_nbr",
        "day_of_week",
        "week_of_year",
        "month",
        "is_weekend",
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
        "onpromotion",
        "promo_duration",
        "days_since_promo",
        "store_daily_avg",
        "item_daily_avg"
    ]

    TARGET = "log_sales"

    return df, FEATURES, TARGET