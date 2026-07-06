import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class Visualization:
    def __init__(
        self,
        price_series: np.ndarray,
        signal_df: pd.DataFrame,
        backtest_df: pd.DataFrame,
    ):
        self.price_series = price_series
        self.signal_df    = signal_df
        self.backtest_df  = backtest_df

    def run(self, output_path: str = "results.png"):
        fig, axes = plt.subplots(4, 1, figsize=(14, 16))
        sig = self.signal_df

        # --- 1. Price + APR Fit + Z-Score Bands ---
        ax1 = axes[0]
        ax1.plot(self.price_series, label="Price", color="steelblue", linewidth=1)
        ax1.plot(sig["fitted"].values, label="APR Fit", color="orange",
                 linestyle="--", linewidth=1.2)
        if "upper_band" in sig.columns:
            ax1.plot(sig["upper_band"].values, label="Upper Band",
                     color="red", linestyle=":", linewidth=1)
            ax1.plot(sig["lower_band"].values, label="Lower Band",
                     color="green", linestyle=":", linewidth=1)
            ax1.fill_between(
                sig.index,
                sig["lower_band"].values,
                sig["upper_band"].values,
                alpha=0.08, color="orange",
            )
        ax1.set_title("Price  |  APR Fit  |  Z-Score Bands")
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)

        # --- 2. Z-Score ---
        ax2 = axes[1]
        if "z_score" in sig.columns:
            ax2.plot(sig["z_score"].values, color="purple", linewidth=0.8, label="Z-Score")
            ax2.axhline(0,   color="black",  linewidth=0.8)
            ax2.axhline( 2,  color="red",    linewidth=1, linestyle="--", label="+2σ")
            ax2.axhline(-2,  color="green",  linewidth=1, linestyle="--", label="-2σ")
            ax2.fill_between(sig.index, sig["z_score"].values,  2,
                             where=sig["z_score"].values >  2,
                             color="red",   alpha=0.2, label="Overbought")
            ax2.fill_between(sig.index, sig["z_score"].values, -2,
                             where=sig["z_score"].values < -2,
                             color="green", alpha=0.2, label="Oversold")
        ax2.set_title("Z-Score  (price deviation from APR fit)")
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)

        # --- 3. Buy / Sell Signals on price ---
        ax3 = axes[2]
        ax3.plot(self.price_series, label="Price", color="steelblue",
                 alpha=0.7, linewidth=1)
        if "upper_band" in sig.columns:
            ax3.plot(sig["upper_band"].values, color="red",   linestyle=":",
                     linewidth=0.8, alpha=0.6)
            ax3.plot(sig["lower_band"].values, color="green", linestyle=":",
                     linewidth=0.8, alpha=0.6)
        buy_idx  = sig.index[sig["signal"] == 1]
        sell_idx = sig.index[sig["signal"] == -1]
        ax3.scatter(buy_idx,  self.price_series[buy_idx],
                    marker="^", color="green", s=40, label="Buy",  zorder=5)
        ax3.scatter(sell_idx, self.price_series[sell_idx],
                    marker="v", color="red",   s=40, label="Sell", zorder=5)
        ax3.set_title("Buy / Sell Signals  (Z-Score Band + Slope confirm)")
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3)

        # --- 4. Equity Curve ---
        ax4 = axes[3]
        ax4.plot(self.backtest_df["equity"].values,   label="Strategy",   color="green")
        ax4.plot(self.backtest_df["buy_hold"].values, label="Buy & Hold", color="gray",
                 linestyle="--")
        ax4.set_title("Equity Curve vs Buy & Hold")
        ax4.legend(fontsize=8)
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        plt.savefig(output_path, dpi=150)
        plt.show()
        print(f"[visualization] Chart saved to '{output_path}'")