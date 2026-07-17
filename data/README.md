# Data Instructions

## 📦 Dataset Source

This project uses the **Corporación Favorita Grocery Sales Forecasting** dataset from Kaggle:

https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting

You must download the dataset manually from Kaggle.

---

## 🔽 Step 1: Download Dataset

1. Create a Kaggle account (if not already created)
2. Go to the competition page
3. Accept competition rules
4. Download the dataset
5. Extract files into:

data/raw/

Expected file:
data/raw/train.csv

---

## ⚙️ Step 2: Reduce Dataset Size

The original dataset is very large and may not fit into limited-memory environments.

To create a manageable dataset:

Run the notebook:

00_data_reduction.ipynb

This notebook:
- Filters selected stores and items
- Reduces date range
- Removes unnecessary columns
- Saves a smaller dataset

Output:
data/processed/train_reduced.csv

---

## 🔍 Step 3: Exploratory Data Analysis

Run:

01_EDA.ipynb

This performs:
- Data inspection
- Basic cleaning
- Missing value checks
- Time-series understanding

---

## 🛠 Step 4: Feature Engineering

Run:

02_feature_engineering.ipynb

This generates:
- Lag features
- Rolling statistics
- Calendar features
- Log-transformed target

Output:
data/processed/train_features.csv

---

## 🤖 Step 5: Model Training & Forecasting

Run:

03_modeling.ipynb

and execute the modular pipeline:

python -m src.main

This will generate:

outputs/
- forecast_validation_results.csv
- forecast_monitoring.csv
- final_inventory_decisions.csv

---

## 📌 Important Notes

- Large raw data files are not included in this repository.
- The project is fully reproducible by following the above steps.
- Only processed outputs are generated locally.