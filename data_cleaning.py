import os
import pandas as pd


class DataCleaning:
    def __init__(self, df: pd.DataFrame, output_path: str = "data/cleaned_stock.csv"):
        self.df = df.copy()
        self.output_path = output_path

    def run(self) -> pd.DataFrame:
        df = self.df

        # Drop duplicates
        df.drop_duplicates(inplace=True)

        # Drop rows where Close is missing
        df.dropna(subset=["Close"], inplace=True)

        # Forward-fill then back-fill remaining NaNs
        df.ffill(inplace=True)
        df.bfill(inplace=True)

        # Remove non-trading days with zero volume
        df = df[df["Volume"] > 0].reset_index(drop=True)

        self.df = df
        return self.df

    def save(self):
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        self.df.to_csv(self.output_path, index=False)
        print(f"[data_cleaning] Cleaned data saved to '{self.output_path}'")