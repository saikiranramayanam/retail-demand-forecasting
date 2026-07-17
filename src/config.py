# src/config.py

# -------------------------------
# Model Parameters
# -------------------------------

LGB_PARAMS = {
    "n_estimators": 300,        # ↓ from 500
    "learning_rate": 0.05,
    "max_depth": 6,             # ↓ from 8
    "num_leaves": 32,           # ↓ from 64
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1,
    "force_col_wise": True      # important memory fix
}

QUANTILE_PARAMS = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 6,
    "num_leaves": 32,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1
}

# -------------------------------
# Business Assumptions
# -------------------------------

ORDERING_COST = 50
HOLDING_COST = 5
LEAD_TIME_DAYS = 7
SERVICE_Z = 1.28   # 80% service level
DAYS_PER_YEAR = 365