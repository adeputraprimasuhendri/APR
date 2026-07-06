"""
===========================================================
04_feature_engineering.py

Adaptive Feature Engineering
Adaptive Polynomial Regression Framework

Author : Your Name
===========================================================
"""

import numpy as np
import pandas as pd


class FeatureEngineering:

    def __init__(self, df):

        self.df = df.copy()

    # =====================================================
    # Time Index
    # =====================================================
    def create_time_index(self):

        print("Create Time Index")

        self.df["t"] = np.arange(len(self.df))

    # =====================================================
    # Return
    # =====================================================
    def create_return(self):

        print("Create Return")

        self.df["Return"] = self.df["Close"].pct_change()

    # =====================================================
    # Log Return
    # =====================================================
    def create_log_return(self):

        print("Create Log Return")

        self.df["LogReturn"] = np.log(
            self.df["Close"] /
            self.df["Close"].shift(1)
        )

    # =====================================================
    # Price Difference
    # =====================================================
    def create_price_difference(self):

        print("Create Price Difference")

        self.df["PriceDiff"] = (
            self.df["Close"] -
            self.df["Open"]
        )

    # =====================================================
    # High Low Range
    # =====================================================
    def create_range(self):

        print("Create High-Low Range")

        self.df["Range"] = (
            self.df["High"] -
            self.df["Low"]
        )

    # =====================================================
    # Candle Body
    # =====================================================
    def create_body(self):

        print("Create Candle Body")

        self.df["Body"] = (
            self.df["Close"] -
            self.df["Open"]
        )

    # =====================================================
    # Upper Shadow
    # =====================================================
    def create_upper_shadow(self):

        print("Create Upper Shadow")

        self.df["UpperShadow"] = (
            self.df["High"] -
            np.maximum(
                self.df["Open"],
                self.df["Close"]
            )
        )

    # =====================================================
    # Lower Shadow
    # =====================================================
    def create_lower_shadow(self):

        print("Create Lower Shadow")

        self.df["LowerShadow"] = (
            np.minimum(
                self.df["Open"],
                self.df["Close"]
            ) -
            self.df["Low"]
        )

    # =====================================================
    # Rolling Mean
    # =====================================================
    def rolling_mean(self, window=20):

        self.df[f"Mean_{window}"] = (
            self.df["Close"]
            .rolling(window)
            .mean()
        )

    # =====================================================
    # Rolling Std
    # =====================================================
    def rolling_std(self, window=20):

        self.df[f"Std_{window}"] = (
            self.df["Close"]
            .rolling(window)
            .std()
        )

    # =====================================================
    # Rolling Min
    # =====================================================
    def rolling_min(self, window=20):

        self.df[f"Min_{window}"] = (
            self.df["Close"]
            .rolling(window)
            .min()
        )

    # =====================================================
    # Rolling Max
    # =====================================================
    def rolling_max(self, window=20):

        self.df[f"Max_{window}"] = (
            self.df["Close"]
            .rolling(window)
            .max()
        )

    # =====================================================
    # Volatility
    # =====================================================
    def volatility(self, window=20):

        self.df[f"Volatility_{window}"] = (
            self.df["Return"]
            .rolling(window)
            .std()
        )

    # =====================================================
    # Trend Strength
    # =====================================================
    def trend_strength(self, window=20):

        mean = self.df[f"Mean_{window}"]

        std = self.df[f"Std_{window}"]

        self.df[f"TrendStrength_{window}"] = (
            (self.df["Close"] - mean)
            /
            (std + 1e-10)
        )

    # =====================================================
    # Lag Feature
    # =====================================================
    def lag_features(self, max_lag=5):

        for lag in range(1, max_lag + 1):

            self.df[f"Lag_{lag}"] = (
                self.df["Close"]
                .shift(lag)
            )

    # =====================================================
    # Momentum
    # =====================================================
    def momentum(self):

        self.df["Momentum5"] = (
            self.df["Close"] -
            self.df["Close"].shift(5)
        )

        self.df["Momentum10"] = (
            self.df["Close"] -
            self.df["Close"].shift(10)
        )

    # =====================================================
    # Remove NaN
    # =====================================================
    def clean(self):

        self.df.dropna(inplace=True)

    # =====================================================
    # Summary
    # =====================================================
    def summary(self):

        print("="*60)

        print("Feature Engineering Completed")

        print("Rows :", len(self.df))

        print("Columns :", len(self.df.columns))

        print()

        print(self.df.columns.tolist())

    # =====================================================
    # Run
    # =====================================================
    def run(self):

        self.create_time_index()

        self.create_return()

        self.create_log_return()

        self.create_price_difference()

        self.create_range()

        self.create_body()

        self.create_upper_shadow()

        self.create_lower_shadow()

        self.rolling_mean()

        self.rolling_std()

        self.rolling_min()

        self.rolling_max()

        self.volatility()

        self.trend_strength()

        self.lag_features()

        self.momentum()

        self.clean()

        self.summary()

        return self.df