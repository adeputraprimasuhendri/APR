"""
===========================================================
06_signal_generation.py

Signal Generation Module
Adaptive Polynomial Regression Framework

Author : Your Name
===========================================================
"""

import numpy as np
import pandas as pd


class SignalGenerator:

    def __init__(self, series, best_model):

        self.series = np.array(series)
        self.best_model = best_model

        self.signals = None
        self.trend = None

    # =====================================================
    # Refit Best Polynomial Model
    # =====================================================
    def fit_best_model(self):

        window = self.best_model["window"]
        degree = self.best_model["degree"]

        y = self.series[-window:]
        x = np.arange(len(y))

        coef = np.polyfit(x, y, degree)
        trend = np.polyval(coef, x)

        self.trend = trend

        return x, y, trend

    # =====================================================
    # Slope Calculation
    # =====================================================
    def calculate_slope(self, trend):

        return np.gradient(trend)

    # =====================================================
    # Signal Generation Logic
    # =====================================================
    def generate_signals(self):

        x, y, trend = self.fit_best_model()

        slope = self.calculate_slope(trend)

        signals = []

        for i in range(len(trend)):

            # Price vs trend deviation
            deviation = y[i] - trend[i]

            # Decision rules
            if slope[i] > 0 and deviation < 0:
                signal = 1   # BUY

            elif slope[i] < 0 and deviation > 0:
                signal = -1  # SELL

            else:
                signal = 0   # HOLD

            signals.append(signal)

        self.signals = np.array(signals)

        return x, y, trend, self.signals

    # =====================================================
    # Convert to DataFrame
    # =====================================================
    def to_dataframe(self):

        x, y, trend, signals = self.generate_signals()

        df_result = pd.DataFrame({

            "t": x,
            "Price": y,
            "Trend": trend,
            "Slope": np.gradient(trend),
            "Signal": signals
        })

        return df_result

    # =====================================================
    # Summary Statistics
    # =====================================================
    def summary(self, df_result):

        print("=" * 60)
        print("SIGNAL SUMMARY")
        print("=" * 60)

        print(df_result["Signal"].value_counts())

        buy = (df_result["Signal"] == 1).sum()
        sell = (df_result["Signal"] == -1).sum()
        hold = (df_result["Signal"] == 0).sum()

        print("\nBuy  :", buy)
        print("Sell :", sell)
        print("Hold :", hold)

    # =====================================================
    # Run Pipeline
    # =====================================================
    def run(self):

        df_result = self.to_dataframe()

        self.summary(df_result)

        return df_result