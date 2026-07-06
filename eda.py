import pandas as pd


class StockEDA:
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def run(self):
        # ==========================================
        # 3. Data Inspection
        # ==========================================
        print(self.df.head())
        print(self.df.tail())

        print(self.df.info())

        print(self.df.describe())

        print("Shape :", self.df.shape)