"""
Feature Engineering module for Yes Bank Stock Price Prediction.
Generates all derived features from raw OHLC data.
"""

import pandas as pd
import numpy as np


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse Date column and sort chronologically."""
    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'], format='%b-%y')
    df = df.sort_values('Date').reset_index(drop=True)
    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create all engineered features from raw OHLC data.

    Features created:
    - Price_Range        : High - Low (intramonth volatility)
    - Range_Pct          : Price_Range / Open * 100 (normalized volatility)
    - Open_High_Spread   : High - Open
    - Open_Low_Spread    : Open - Low
    - Close_Lag1         : Previous month's Close
    - Open_Lag1          : Previous month's Open
    - Close_MA6          : 6-month rolling average of Close (lagged)
    - Month_Num          : Month number (1-12)
    - Year_Num           : Year
    """
    df = df.copy()

    df['Price_Range']      = df['High'] - df['Low']
    df['Range_Pct']        = (df['Price_Range'] / df['Open']) * 100
    df['Open_High_Spread'] = df['High'] - df['Open']
    df['Open_Low_Spread']  = df['Open'] - df['Low']
    df['Close_Lag1']       = df['Close'].shift(1)
    df['Open_Lag1']        = df['Open'].shift(1)
    df['Close_MA6']        = df['Close'].shift(1).rolling(6).mean()
    df['Month_Num']        = df['Date'].dt.month
    df['Year_Num']         = df['Date'].dt.year

    df = df.dropna().reset_index(drop=True)
    return df


FEATURE_COLS = [
    'Open', 'High', 'Low',
    'Price_Range', 'Range_Pct',
    'Open_High_Spread', 'Open_Low_Spread',
    'Close_Lag1', 'Open_Lag1', 'Close_MA6',
    'Month_Num', 'Year_Num'
]

TARGET_COL = 'Close'
