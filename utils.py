"""
===========================================================
utils.py

Utility functions for:
Adaptive Polynomial Regression Framework

Author : Your Name
===========================================================
"""

import numpy as np
from sklearn.metrics import r2_score, mean_squared_error


# ============================================================
# Polynomial Evaluation
# ============================================================
def fit_polynomial(y, degree):

    x = np.arange(len(y))

    coef = np.polyfit(x, y, degree)

    pred = np.polyval(coef, x)

    return x, y, pred, coef


# ============================================================
# Metrics
# ============================================================
def regression_metrics(y_true, y_pred):

    r2 = r2_score(y_true, y_pred)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    mae = np.mean(np.abs(y_true - y_pred))

    return {
        "r2": r2,
        "rmse": rmse,
        "mae": mae
    }


# ============================================================
# Slope & Curvature
# ============================================================
def slope_and_curvature(coef):

    # coef: highest degree first

    slope = coef[-2] if len(coef) >= 2 else 0.0

    curvature = coef[-3] if len(coef) >= 3 else 0.0

    return slope, curvature


# ============================================================
# Trend Strength
# ============================================================
def trend_strength(price, window=20):

    mean = np.mean(price[-window:])

    std = np.std(price[-window:])

    return (price[-1] - mean) / (std + 1e-10)


# ============================================================
# Max Drawdown
# ============================================================
def max_drawdown(equity_curve):

    peak = np.maximum.accumulate(equity_curve)

    drawdown = (equity_curve - peak) / peak

    return np.min(drawdown)


# ============================================================
# Sharpe Ratio
# ============================================================
def sharpe_ratio(returns, rf=0.0):

    excess = returns - rf

    if np.std(excess) == 0:
        return 0

    return np.mean(excess) / np.std(excess) * np.sqrt(252)


# ============================================================
# Win Rate
# ============================================================
def win_rate(returns):

    wins = np.sum(returns > 0)

    total = len(returns)

    return wins / total if total > 0 else 0


# ============================================================
# Profit Factor
# ============================================================
def profit_factor(returns):

    gains = np.sum(returns[returns > 0])

    losses = np.sum(returns[returns < 0])

    if losses == 0:
        return np.inf

    return abs(gains / losses)


# ============================================================
# Normalization (Min-Max)
# ============================================================
def minmax_scale(data):

    data = np.array(data)

    return (data - np.min(data)) / (np.max(data) - np.min(data) + 1e-10)


# ============================================================
# Z-score normalization
# ============================================================
def zscore(data):

    data = np.array(data)

    return (data - np.mean(data)) / (np.std(data) + 1e-10)


# ============================================================
# Train/Test Split (Time Series)
# ============================================================
def train_test_split_series(data, split=0.8):

    n = len(data)

    idx = int(n * split)

    train = data[:idx]

    test = data[idx:]

    return train, test


# ============================================================
# Rolling window generator
# ============================================================
def rolling_window(data, window):

    data = np.array(data)

    for i in range(len(data) - window + 1):

        yield data[i:i + window]