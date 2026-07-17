import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(layout="wide")

st.title("📦 Retail Demand Forecasting Dashboard")

# -------------------------
# Load Data
# -------------------------
data_path = Path("outputs")

forecast_df = pd.read_csv(data_path / "forecast_validation_results.csv", parse_dates=["date"])
monitor_df = pd.read_csv(data_path / "forecast_monitoring.csv")
inventory_df = pd.read_csv(data_path / "final_inventory_decisions.csv")


st.subheader("📊 Business Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total SKUs", monitor_df.shape[0])
col2.metric("Avg MAPE (%)", f"{monitor_df['MAPE'].mean():.2f}")
col3.metric("Underperforming SKUs", 
            monitor_df[monitor_df['performance_flag']=='Underperforming'].shape[0])

# -------------------------
# Sidebar Filters
# -------------------------
st.sidebar.header("Filters")

stores = sorted(forecast_df["store_nbr"].unique())
selected_store = st.sidebar.selectbox("Select Store", stores)

items = sorted(
    forecast_df[forecast_df["store_nbr"] == selected_store]["item_nbr"].unique()
)
selected_item = st.sidebar.selectbox("Select Item", items)

filtered_df = forecast_df[
    (forecast_df["store_nbr"] == selected_store) &
    (forecast_df["item_nbr"] == selected_item)
]

# -------------------------
# 1. Forecast vs Actual
# -------------------------
st.subheader("📈 Forecast vs Actual")

fig = px.line(
    filtered_df,
    x="date",
    y=["unit_sales", "pred_p50"],
    labels={"value": "Sales", "variable": "Legend"},
)

fig.update_layout(height=400)
st.plotly_chart(fig, use_container_width=True)

# -------------------------
# 2. Prediction Intervals
# -------------------------
st.subheader("📊 Prediction Intervals (P10–P90)")

fig2 = px.line(filtered_df, x="date", y="pred_p50")

fig2.add_scatter(
    x=filtered_df["date"],
    y=filtered_df["pred_p90"],
    mode="lines",
    name="P90",
    line=dict(dash="dot")
)

fig2.add_scatter(
    x=filtered_df["date"],
    y=filtered_df["pred_p10"],
    mode="lines",
    name="P10",
    line=dict(dash="dot")
)

fig2.update_layout(height=400)
st.plotly_chart(fig2, use_container_width=True)

# -------------------------
# 3. Inventory Recommendation
# -------------------------
st.subheader("📦 Inventory Recommendation")

inv_filtered = inventory_df[
    (inventory_df["store_nbr"] == selected_store) &
    (inventory_df["item_nbr"] == selected_item)
]

st.dataframe(inv_filtered)

# -------------------------
# 4. Monitoring Metrics
# -------------------------
st.subheader("⚠️ Monitoring & Performance")

avg_mape = monitor_df["MAPE"].mean()
underperforming_pct = (
    (monitor_df["performance_flag"] == "Underperforming").mean() * 100
)

col1, col2 = st.columns(2)

col1.metric("Average MAPE (%)", f"{avg_mape:.2f}")
col2.metric("Underperforming SKUs (%)", f"{underperforming_pct:.2f}")

st.subheader("Top 10 Worst Performing SKUs")

worst = monitor_df.sort_values("MAPE", ascending=False).head(10)
st.dataframe(worst)

service_level = (
    (forecast_df["unit_sales"] <= forecast_df["pred_p90"]).mean() * 100
)

st.metric("Service Level Achieved (%)", f"{service_level:.2f}")