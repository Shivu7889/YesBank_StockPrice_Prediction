"""
Prediction script for Yes Bank Stock Price Prediction.
Loads the saved model and predicts closing price for new input.
Run: python src/predict.py
"""

import pickle
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(__file__))
from feature_engineering import FEATURE_COLS


def load_model(filepath: str = '../models/yes_bank_ridge_model.pkl') -> dict:
    """Load saved model artifacts from pickle file."""
    with open(filepath, 'rb') as f:
        artifacts = pickle.load(f)
    print(f"Loaded model: {artifacts['model_name']}")
    return artifacts


def predict_close(artifacts: dict, input_data: dict) -> float:
    """
    Predict closing price for a given month.

    Parameters
    ----------
    artifacts  : dict — loaded model artifacts (model + scaler + feature_cols)
    input_data : dict — dictionary containing all required feature values

    Returns
    -------
    float — predicted closing price in INR
    """
    model        = artifacts['model']
    scaler       = artifacts['scaler']
    feature_cols = artifacts['feature_cols']

    df_input   = pd.DataFrame([input_data])[feature_cols]
    df_scaled  = scaler.transform(df_input)
    prediction = model.predict(df_scaled)[0]
    return round(float(prediction), 2)


if __name__ == '__main__':
    artifacts = load_model()

    # ── Sample input: hypothetical December 2020 ──────────────────────────
    open_price  = 14.5
    high_price  = 16.0
    low_price   = 13.5

    sample_input = {
        'Open'             : open_price,
        'High'             : high_price,
        'Low'              : low_price,
        'Price_Range'      : high_price - low_price,
        'Range_Pct'        : ((high_price - low_price) / open_price) * 100,
        'Open_High_Spread' : high_price - open_price,
        'Open_Low_Spread'  : open_price - low_price,
        'Close_Lag1'       : 14.67,   # Nov 2020 close
        'Open_Lag1'        : 12.41,   # Nov 2020 open
        'Close_MA6'        : 13.50,   # 6-month rolling average
        'Month_Num'        : 12,
        'Year_Num'         : 2020
    }

    predicted = predict_close(artifacts, sample_input)
    print(f"\nInput  → Open: ₹{open_price}, High: ₹{high_price}, Low: ₹{low_price}")
    print(f"Output → Predicted Closing Price: ₹{predicted}")
