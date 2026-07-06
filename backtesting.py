import numpy as np
import pandas as pd


class Backtester:
    def __init__(self, series: np.ndarray, signal_df: pd.DataFrame):
        self.series = series
        self.signal_df = signal_df

    def run(self) -> tuple[dict, pd.DataFrame]:
        df = self.signal_df.copy()
        df["returns"] = pd.Series(self.series).pct_change()

        # Strategy enters/exits based on previous bar's signal
        df["strategy_returns"] = df["returns"] * df["signal"].shift(1).clip(lower=0)

        df["equity"] = (1 + df["strategy_returns"].fillna(0)).cumprod()
        df["buy_hold"] = (1 + df["returns"].fillna(0)).cumprod()

        total_return = df["equity"].iloc[-1] - 1
        buy_hold_return = df["buy_hold"].iloc[-1] - 1

        # Annualised Sharpe (daily data, 252 trading days)
        strat_std = df["strategy_returns"].std()
        sharpe = (
            (df["strategy_returns"].mean() / strat_std) * np.sqrt(252)
            if strat_std > 0
            else 0.0
        )

        rolling_max = df["equity"].cummax()
        max_drawdown = ((df["equity"] - rolling_max) / rolling_max).min()

        results = {
            "total_return_%": round(total_return * 100, 2),
            "buy_hold_return_%": round(buy_hold_return * 100, 2),
            "sharpe_ratio": round(sharpe, 4),
            "max_drawdown_%": round(max_drawdown * 100, 2),
        }

        print("\n=== Backtest Results ===")
        for k, v in results.items():
            print(f"  {k}: {v}")

        return results, df