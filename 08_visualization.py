"""
===========================================================
08_visualization.py

Visualization Module
Adaptive Polynomial Regression Framework

Author : Your Name
===========================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class Visualization:

    def __init__(self, price_series, signal_df, backtest_df=None):

        self.price = pd.Series(price_series).reset_index(drop=True)
        self.signal_df = signal_df.copy()
        self.backtest_df = backtest_df

    # =====================================================
    # Price vs Trend & Signal
    # =====================================================
    def plot_price_signal(self):

        plt.figure(figsize=(14,6))

        plt.plot(
            self.signal_df["t"],
            self.signal_df["Price"],
            label="Price"
        )

        plt.plot(
            self.signal_df["t"],
            self.signal_df["Trend"],
            label="Polynomial Trend",
            linewidth=2
        )

        # Buy / Sell markers
        buy = self.signal_df[self.signal_df["Signal"] == 1]
        sell = self.signal_df[self.signal_df["Signal"] == -1]

        plt.scatter(
            buy["t"],
            buy["Price"],
            marker="^",
            color="green",
            label="BUY"
        )

        plt.scatter(
            sell["t"],
            sell["Price"],
            marker="v",
            color="red",
            label="SELL"
        )

        plt.title("Price vs Polynomial Trend (APR)")
        plt.legend()
        plt.tight_layout()
        plt.show()

    # =====================================================
    # Equity Curve
    # =====================================================
    def plot_equity_curve(self):

        if self.backtest_df is None:
            print("No backtest data provided")
            return

        plt.figure(figsize=(14,6))

        plt.plot(
            self.backtest_df["CumulativeMarket"],
            label="Buy & Hold"
        )

        plt.plot(
            self.backtest_df["CumulativeStrategy"],
            label="APR Strategy"
        )

        plt.title("Equity Curve Comparison")

        plt.legend()

        plt.tight_layout()

        plt.show()

    # =====================================================
    # Drawdown Plot
    # =====================================================
    def plot_drawdown(self):

        if self.backtest_df is None:
            print("No backtest data provided")
            return

        cumulative = self.backtest_df["CumulativeStrategy"]

        peak = cumulative.cummax()

        drawdown = (cumulative - peak) / peak

        plt.figure(figsize=(14,4))

        plt.plot(drawdown, color="red")

        plt.title("Drawdown (APR Strategy)")

        plt.tight_layout()

        plt.show()

    # =====================================================
    # Signal Distribution
    # =====================================================
    def plot_signal_distribution(self):

        dist = self.signal_df["Signal"].value_counts()

        plt.figure(figsize=(6,4))

        dist.plot(kind="bar")

        plt.title("Signal Distribution")

        plt.xticks(rotation=0)

        plt.tight_layout()

        plt.show()

    # =====================================================
    # Run All Plots
    # =====================================================
    def run(self):

        print("=" * 60)
        print("VISUALIZATION STARTED")
        print("=" * 60)

        self.plot_price_signal()

        self.plot_signal_distribution()

        if self.backtest_df is not None:

            self.plot_equity_curve()

            self.plot_drawdown()

        print("Visualization Completed")