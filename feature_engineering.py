import numpy as np
import pandas as pd


class FeatureEngineering:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def run(self) -> pd.DataFrame:
        df = self.df

        # Moving averages
        df["MA_10"] = df["Close"].rolling(10).mean()
        df["MA_20"] = df["Close"].rolling(20).mean()
        df["MA_50"] = df["Close"].rolling(50).mean()

        # Rolling volatility (std)
        df["Volatility"] = df["Close"].rolling(20).std()

        # RSI
        df["RSI"] = self._rsi(df["Close"])

        # Daily return
        df["Return"] = df["Close"].pct_change()

        df.dropna(inplace=True)
        df.reset_index(drop=True, inplace=True)

        self.df = df
        return self.df

    @staticmethod
    def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = -delta.clip(upper=0).rolling(period).mean()
        rs = gain / loss.replace(0, np.inf)
        return 100 - (100 / (1 + rs))