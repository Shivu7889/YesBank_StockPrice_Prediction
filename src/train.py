"""
Training script for Yes Bank Stock Price Prediction.
Trains Ridge Regression (Tuned) — the best performing model.
Run: python src/train.py
"""

import pandas as pd
import numpy as np
import pickle
import sys
import os

sys.path.append(os.path.dirname(__file__))

from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from feature_engineering import parse_dates, create_features, FEATURE_COLS, TARGET_COL


def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df = parse_dates(df)
    df = create_features(df)
    return df


def train_model(df: pd.DataFrame):
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    # Temporal train-test split (80/20) — no shuffling to respect time order
    split_idx   = int(len(df) * 0.80)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # Scale features (fit on train only — no data leakage)
    scaler          = MinMaxScaler()
    X_train_scaled  = scaler.fit_transform(X_train)
    X_test_scaled   = scaler.transform(X_test)

    # GridSearchCV for optimal Ridge alpha
    param_grid = {'alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]}
    grid = GridSearchCV(Ridge(), param_grid, cv=5,
                        scoring='neg_root_mean_squared_error', n_jobs=-1)
    grid.fit(X_train_scaled, y_train)

    best_model = grid.best_estimator_
    y_pred     = best_model.predict(X_test_scaled)

    print("=" * 40)
    print("  Ridge Regression (Tuned) — Results")
    print("=" * 40)
    print(f"  Best alpha : {grid.best_params_['alpha']}")
    print(f"  Test RMSE  : {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
    print(f"  Test MAE   : {mean_absolute_error(y_test, y_pred):.4f}")
    print(f"  Test R²    : {r2_score(y_test, y_pred):.6f}")
    print("=" * 40)

    return best_model, scaler


def save_model(model, scaler, filepath: str = '../models/yes_bank_ridge_model.pkl'):
    artifacts = {
        'model'        : model,
        'scaler'       : scaler,
        'feature_cols' : FEATURE_COLS,
        'model_name'   : 'Ridge Regression (Tuned)'
    }
    with open(filepath, 'wb') as f:
        pickle.dump(artifacts, f)
    print(f"Model saved → {filepath}")


if __name__ == '__main__':
    print("Loading data...")
    df = load_data('../data/data_YesBank_StockPrices.csv')
    print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns\n")

    model, scaler = train_model(df)
    save_model(model, scaler)
