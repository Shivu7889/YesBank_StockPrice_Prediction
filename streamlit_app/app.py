"""
Streamlit Web App — Yes Bank Stock Closing Price Predictor
Run: streamlit run streamlit_app/app.py
"""

import streamlit as st
import pickle
import pandas as pd
import numpy as np
import os

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Yes Bank Stock Predictor",
    page_icon="📈",
    layout="centered"
)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(BASE_DIR, 'models', 'yes_bank_ridge_model.pkl')

    with open(model_path, 'rb') as f:
        return pickle.load(f)

artifacts    = load_model()
model        = artifacts['model']
scaler       = artifacts['scaler']
feature_cols = artifacts['feature_cols']

# ── Header ────────────────────────────────────────────────────────────────────
st.title("📈 Yes Bank Stock Closing Price Predictor")
st.markdown(
    "Enter the monthly OHLC values and lag features below "
    "to predict the **closing price** using Ridge Regression (Tuned)."
)
st.markdown("---")

# ── Input form ────────────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("📅 Current Month")
    open_price = st.number_input("Opening Price (₹)",    min_value=0.0, value=14.5,  step=0.1)
    high_price = st.number_input("Highest Price (₹)",    min_value=0.0, value=16.0,  step=0.1)
    low_price  = st.number_input("Lowest Price (₹)",     min_value=0.0, value=13.5,  step=0.1)
    month_num  = st.selectbox(
        "Month",
        list(range(1, 13)),
        index=11,
        format_func=lambda x: pd.Timestamp(2020, x, 1).strftime('%B')
    )
    year_num   = st.number_input("Year", min_value=2005, max_value=2030, value=2020, step=1)

with col2:
    st.subheader("📆 Previous Month & Trend")
    close_lag1 = st.number_input("Last Month Close (₹)",    min_value=0.0, value=14.67, step=0.1)
    open_lag1  = st.number_input("Last Month Open (₹)",     min_value=0.0, value=12.41, step=0.1)
    close_ma6  = st.number_input("6-Month Avg Close (₹)",   min_value=0.0, value=13.50, step=0.1)

# ── Auto-compute derived features ─────────────────────────────────────────────
price_range      = high_price - low_price
range_pct        = (price_range / open_price * 100) if open_price > 0 else 0.0
open_high_spread = high_price - open_price
open_low_spread  = open_price - low_price

st.markdown("---")
st.markdown("**🔧 Auto-computed features:**")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Price Range",     f"₹{price_range:.2f}")
c2.metric("Range %",         f"{range_pct:.1f}%")
c3.metric("Open-High Spread", f"₹{open_high_spread:.2f}")
c4.metric("Open-Low Spread",  f"₹{open_low_spread:.2f}")

# ── Predict ───────────────────────────────────────────────────────────────────
st.markdown("---")
if st.button("🔮 Predict Closing Price", use_container_width=True, type="primary"):

    input_df = pd.DataFrame([{
        'Open'             : open_price,
        'High'             : high_price,
        'Low'              : low_price,
        'Price_Range'      : price_range,
        'Range_Pct'        : range_pct,
        'Open_High_Spread' : open_high_spread,
        'Open_Low_Spread'  : open_low_spread,
        'Close_Lag1'       : close_lag1,
        'Open_Lag1'        : open_lag1,
        'Close_MA6'        : close_ma6,
        'Month_Num'        : month_num,
        'Year_Num'         : year_num
    }])[feature_cols]

    scaled_input = scaler.transform(input_df)
    prediction   = model.predict(scaled_input)[0]

    st.success(f"### 📊 Predicted Closing Price: ₹{prediction:.2f}")
    st.balloons()

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Model: **Ridge Regression (Tuned)** | "
    "Dataset: Yes Bank Monthly Stock Prices (Jul 2005 – Nov 2020) | "
    "Best Test R² > 0.99"
)
