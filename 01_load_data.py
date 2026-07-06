"""
===========================================================
01_load_data.py

Load and validate historical stock data

Author : Your Name
===========================================================
"""

import pandas as pd


class StockDataLoader:

    def __init__(self, filepath):

        self.filepath = filepath
        self.df = None

    # -------------------------------------------------------
    # Load CSV
    # -------------------------------------------------------
    def load(self):

        print("=" * 60)
        print("Loading dataset...")

        self.df = pd.read_csv(self.filepath)

        print("Dataset loaded successfully.")
        print(f"Rows    : {len(self.df)}")
        print(f"Columns : {len(self.df.columns)}")

        return self.df

    # -------------------------------------------------------
    # Validate Columns
    # -------------------------------------------------------
    def validate_columns(self):

        required = [
            "Date",
            "Open",
            "High",
            "Low",
            "Close",
            "Volume"
        ]

        missing = []

        for col in required:

            if col not in self.df.columns:
                missing.append(col)

        if len(missing) > 0:

            raise ValueError(
                f"Missing required columns : {missing}"
            )

        print("Column validation passed.")

    # -------------------------------------------------------
    # Convert Date
    # -------------------------------------------------------
    def convert_datetime(self):

        self.df["Date"] = pd.to_datetime(
            self.df["Date"]
        )

        self.df = self.df.sort_values("Date")

        self.df.set_index("Date", inplace=True)

        print("Datetime conversion completed.")

    # -------------------------------------------------------
    # Convert Numeric
    # -------------------------------------------------------
    def convert_numeric(self):

        numeric = [
            "Open",
            "High",
            "Low",
            "Close",
            "Volume"
        ]

        for col in numeric:

            self.df[col] = pd.to_numeric(
                self.df[col],
                errors="coerce"
            )

        print("Numeric conversion completed.")

    # -------------------------------------------------------
    # Dataset Information
    # -------------------------------------------------------
    def info(self):

        print("=" * 60)

        print("Dataset Information")

        print(self.df.info())

        print("=" * 60)

        print(self.df.describe())

    # -------------------------------------------------------
    # Check Missing
    # -------------------------------------------------------
    def check_missing(self):

        print("=" * 60)

        print("Missing Values")

        print(self.df.isnull().sum())

    # -------------------------------------------------------
    # Check Duplicate
    # -------------------------------------------------------
    def check_duplicate(self):

        print("=" * 60)

        duplicate = self.df.duplicated().sum()

        print("Duplicate Rows :", duplicate)

    # -------------------------------------------------------
    # Date Range
    # -------------------------------------------------------
    def date_range(self):

        print("=" * 60)

        print("Start :", self.df.index.min())

        print("End   :", self.df.index.max())

    # -------------------------------------------------------
    # Summary
    # -------------------------------------------------------
    def summary(self):

        print("=" * 60)

        print("Rows :", len(self.df))

        print("Columns :", len(self.df.columns))

        print(self.df.head())

    # -------------------------------------------------------
    # Execute
    # -------------------------------------------------------
    def run(self):

        self.load()

        self.validate_columns()

        self.convert_datetime()

        self.convert_numeric()

        self.info()

        self.check_missing()

        self.check_duplicate()

        self.date_range()

        self.summary()

        return self.df


# ===========================================================
# Main
# ===========================================================

if __name__ == "__main__":

    loader = StockDataLoader(
        "./data/BBCA.csv"
    )

    df = loader.run()