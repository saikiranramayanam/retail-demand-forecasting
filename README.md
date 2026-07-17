# 📦 Retail Demand Forecasting & Inventory Optimization System

## 🔍 Project Overview

This project presents a production-grade, end-to-end retail demand forecasting and inventory optimization system.

The solution combines machine learning, probabilistic forecasting, monitoring, and inventory theory to enable data-driven replenishment decisions. It is designed to move retail operations from reactive inventory management to predictive and uncertainty-aware planning.

The system includes:

- Demand forecasting using LightGBM
- Probabilistic forecasting (P10, P50, P90 quantiles)
- Forecast monitoring and performance tracking
- Safety stock, reorder point, and EOQ optimization
- Interactive Streamlit dashboard
- Modular, reproducible pipeline architecture

---

## 🧠 Methodology

### 1️⃣ Data Processing & Feature Engineering

The dataset is processed to create time-aware features without leakage:

- Lag features (1, 7, 14, 28 days)
- Rolling means and standard deviations
- Calendar features (day, week, month)
- Item-level historical averages

Log transformation is applied to stabilize variance:

\[
log\_sales = \log(1 + unit\_sales)
\]

---

### 2️⃣ Forecasting Model

The forecasting framework is based on **LightGBM**, selected for:

- Strong tabular data performance
- Efficient gradient boosting
- Scalability to large datasets
- Native support for quantile regression

Three models are trained:

- **P10** → Lower demand bound
- **P50** → Median forecast
- **P90** → Upper demand bound

This enables probabilistic forecasting rather than single-point prediction.

---

### 3️⃣ Validation Strategy

A time-based validation split is used:

- Training → Historical data
- Validation → Most recent 30 days

This prevents temporal leakage and reflects real-world deployment conditions.

---

### 4️⃣ Monitoring Framework

The system computes:

- Mean Absolute Percentage Error (MAPE)
- Weighted MAPE (WMAPE)
- Forecast bias
- Underperforming SKU flags

Weighted MAPE reflects business-relevant accuracy:

\[
WMAPE = \frac{\sum |Actual - Forecast|}{\sum Actual}
\]

---

### 5️⃣ Inventory Optimization

Forecast outputs feed into inventory decision logic:

#### Safety Stock

\[
Safety\ Stock = Z \times \sigma_d \times \sqrt{LeadTime}
\]

#### Reorder Point

\[
ROP = AvgDemand \times LeadTime + SafetyStock
\]

#### Economic Order Quantity (EOQ)

\[
EOQ = \sqrt{\frac{2DS}{H}}
\]

This ensures service-level control while minimizing holding and ordering costs.

---

## 📊 Key Results

- **Weighted MAPE:** 29.62%
- **Service Level Achieved (P90):** 89.91%
- **Average Forecast Bias:** +1.38 units
- **Total SKUs Evaluated:** 6,705

While overall MAPE is influenced by long-tail intermittent SKUs, business-weighted accuracy demonstrates strong operational performance.

---

## 📁 Project Structure
retail-demand-forecasting/
│
├── src/
│ ├── models/
│ ├── monitoring/
│ ├── optimization/
│ ├── pipeline.py
│ └── main.py
│
├── notebooks/
|
├── dashboard/
│ └── app.py
│
├── data/
├── outputs/
├── reports/
│ ├── technical_documentation.pdf
│ └── executive_summary.pdf
│
├── submission.yml
├── requirements.txt
└── README.md


---

## ⚙️ Setup Instructions

### 1️⃣ Clone the Repository

```
git clone <repository-url>
cd retail-demand-forecasting
```

### 2️⃣ Create Virtual Environment (Recommended)

```
python -m venv venv
```

Activate:

Windows

```
venv\Scripts\activate
```

Mac/Linux

```
source venv/bin/activate
```

### 3️⃣ Install Dependencies

```
pip install -r requirements.txt
```

## Run all notebooks sequentially 
- Before running the Pipeline it is mandatory to run all notebooks since it involves data reduction , feature engineering and modeling techniques
- Run all notebooks 00_data_redction,01_EDA,02_feature_engineering,03_modeling sequentially before running pipeline.

## Running the Pipeline
### Step 1: Run Forecasting & Inventory Optimization

```
python -m src.main
```

This will generate:

```
outputs/
├── forecast_validation_results.csv
├── forecast_monitoring.csv
└── final_inventory_decisions.csv
```

### Step 2: Launch Interactive 

```
streamlit run dashboard/app.py
```

#### The dashboard provides:

- Forecast vs Actual visualization

- Prediction intervals

- Inventory recommendations

- Monitoring metrics

- Worst-performing SKUs

### 🔄 Reproducibility

#### The project is fully reproducible using:

- requirements.txt

- submission.yml

- Modular src/ architecture

- No hardcoded absolute paths

## Future Enhancements

#### Potential improvements include:

- Intermittent demand models (Croston’s method)

- Holiday and external feature integration

- Revenue-weighted optimization

- Automated drift detection

- Ensemble forecasting methods

### Conclusion

#### This project delivers a complete forecasting and inventory optimization pipeline that integrates:

- Machine learning

- Probabilistic modeling

- Monitoring

- Optimization theory

- Interactive visualization

- It provides a scalable and production-ready framework for retail demand planning.
---
#### Author - Pavan Teja