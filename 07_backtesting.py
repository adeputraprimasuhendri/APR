"""
===========================================================
07_backtesting.py

Backtesting Module
Adaptive Polynomial Regression Framework

Metrics:
- Cumulative Return
- Strategy Return
- Sharpe Ratio
- Max Drawdown
- Win Rate
- Profit Factor

Author : Your Name
===========================================================
"""

import numpy as np
import pandas as pd


class Backtester:

    def __init__(self, price_series, signal_df):

        self.price = pd.Series(price_series).reset_index(drop=True)
        self.signal_df = signal_df.copy()

        self.results = {}

    # =====================================================
    # Compute Returns
    # =====================================================
    def compute_returns(self):

        self.signal_df["Price"] = self.price

        self.signal_df["MarketReturn"] = self.signal_df["Price"].pct_change()

        # Shift signal to avoid lookahead bias
        self.signal_df["StrategyReturn"] = (
            self.signal_df["Signal"].shift(1)
            * self.signal_df["MarketReturn"]
        )

        self.signal_df.dropna(inplace=True)

    # =====================================================
    # Cumulative Return
    # =====================================================
    def cumulative_return(self):

        self.signal_df["CumulativeMarket"] = (
            1 + self.signal_df["MarketReturn"]
        ).cumprod()

        self.signal_df["CumulativeStrategy"] = (
            1 + self.signal_df["StrategyReturn"]
        ).cumprod()

    # =====================================================
    # Sharpe Ratio
    # =====================================================
    def sharpe_ratio(self, rf=0.0):

        excess = self.signal_df["StrategyReturn"] - rf

        if excess.std() == 0:
            return 0

        return (excess.mean() / excess.std()) * np.sqrt(252)

    # =====================================================
    # Max Drawdown
    # =====================================================
    def max_drawdown(self):

        cumulative = self.signal_df["CumulativeStrategy"]

        peak = cumulative.cummax()

        drawdown = (cumulative - peak) / peak

        return drawdown.min()

    # =====================================================
    # Win Rate
    # =====================================================
    def win_rate(self):

        returns = self.signal_df["StrategyReturn"]

        wins = (returns > 0).sum()

        total = len(returns)

        return wins / total if total > 0 else 0

    # =====================================================
    # Profit Factor
    # =====================================================
    def profit_factor(self):

        returns = self.signal_df["StrategyReturn"]

        gains = returns[returns > 0].sum()

        losses = returns[returns < 0].sum()

        if losses == 0:
            return np.inf

        return abs(gains / losses)

    # =====================================================
    # Run Full Backtest
    # =====================================================
    def run(self):

        print("=" * 60)
        print("BACKTESTING STARTED")
        print("=" * 60)

        self.compute_returns()

        self.cumulative_return()

        self.results = {

            "SharpeRatio": self.sharpe_ratio(),

            "MaxDrawdown": self.max_drawdown(),

            "WinRate": self.win_rate(),

            "ProfitFactor": self.profit_factor(),

            "FinalMarketValue":
                self.signal_df["CumulativeMarket"].iloc[-1],

            "FinalStrategyValue":
                self.signal_df["CumulativeStrategy"].iloc[-1],

        }

        print("=" * 60)
        print("BACKTEST RESULTS")
        print("=" * 60)

        for k, v in self.results.items():

            print(f"{k} : {v}")

        return self.results, self.signal_df