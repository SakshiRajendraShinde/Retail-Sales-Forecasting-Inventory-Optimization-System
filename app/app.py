import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import streamlit as st
import pandas as pd
import numpy as np

from src.data_preprocessing import load_data
from src.feature_engineering import create_features
from src.model import train_model
from src.inventory import inventory_policy

st.set_page_config(page_title="Retail Forecasting Dashboard", layout="wide")

st.title("📊 Retail Sales Forecasting & Inventory Optimization")

# Load data
df = load_data("data/retail_data.csv")

# Sidebar filters
st.sidebar.header("Filters")
store = st.sidebar.selectbox("Select Store", df["store_id"].unique())
item = st.sidebar.selectbox("Select Item", df["item_id"].unique())

filtered_df = df[(df["store_id"] == store) & (df["item_id"] == item)]

# Show raw data
st.subheader("📄 Data Preview")
st.dataframe(filtered_df.head())

# Feature engineering
df_fe = create_features(filtered_df)

# Train model
model, X_test, y_test, pred = train_model(df_fe)

# Plot forecast
st.subheader("📈 Actual vs Predicted")

chart_data = pd.DataFrame({
    "Actual": y_test.values[:50],
    "Predicted": pred[:50]
})

st.line_chart(chart_data)

# Inventory calculation
st.subheader("📦 Inventory Recommendation")

on_hand = st.number_input("Current Stock", value=100)
lead_time = st.slider("Lead Time (days)", 1, 15, 7)

result = inventory_policy(pred, resid_std=10, on_hand=on_hand, lead_time=lead_time)

st.write(result)