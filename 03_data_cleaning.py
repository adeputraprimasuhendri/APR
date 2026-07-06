"""
===========================================================
03_data_cleaning.py

Data Cleaning Module
Adaptive Polynomial Regression Framework

Author : Your Name
===========================================================
"""

import pandas as pd
import numpy as np


class DataCleaning:

    def __init__(self, df):

        self.df = df.copy()

    # =====================================================
    # Dataset Summary
    # =====================================================
    def summary(self):

        print("=" * 60)
        print("DATA CLEANING SUMMARY")
        print("=" * 60)

        print("Rows :", len(self.df))
        print("Columns :", len(self.df.columns))

    # =====================================================
    # Remove Duplicate Rows
    # =====================================================
    def remove_duplicates(self):

        before = len(self.df)

        self.df.drop_duplicates(inplace=True)

        after = len(self.df)

        print(f"Duplicate rows removed : {before-after}")

    # =====================================================
    # Sort by Date Index
    # =====================================================
    def sort_date(self):

        self.df.sort_index(inplace=True)

        print("Date sorted.")

    # =====================================================
    # Handle Missing Values
    # =====================================================
    def handle_missing(self):

        print("=" * 60)
        print("Missing Values Before")
        print(self.df.isnull().sum())

        # Forward Fill
        self.df.ffill(inplace=True)

        # Backward Fill
        self.df.bfill(inplace=True)

        print("=" * 60)
        print("Missing Values After")
        print(self.df.isnull().sum())

    # =====================================================
    # Convert Numeric
    # =====================================================
    def convert_numeric(self):

        numeric_cols = [
            "Open",
            "High",
            "Low",
            "Close",
            "Volume"
        ]

        for col in numeric_cols:

            self.df[col] = pd.to_numeric(
                self.df[col],
                errors="coerce"
            )

        print("Numeric conversion completed.")

    # =====================================================
    # Remove Invalid Prices
    # =====================================================
    def remove_invalid_prices(self):

        before = len(self.df)

        self.df = self.df[
            (self.df["Open"] > 0) &
            (self.df["High"] > 0) &
            (self.df["Low"] > 0) &
            (self.df["Close"] > 0)
        ]

        after = len(self.df)

        print(f"Invalid prices removed : {before-after}")

    # =====================================================
    # Remove Invalid Volume
    # =====================================================
    def remove_invalid_volume(self):

        before = len(self.df)

        self.df = self.df[
            self.df["Volume"] >= 0
        ]

        after = len(self.df)

        print(f"Invalid volume removed : {before-after}")

    # =====================================================
    # Validate OHLC
    # =====================================================
    def validate_ohlc(self):

        before = len(self.df)

        self.df = self.df[
            (self.df["High"] >= self.df["Low"])
        ]

        self.df = self.df[
            (self.df["High"] >= self.df["Open"])
        ]

        self.df = self.df[
            (self.df["High"] >= self.df["Close"])
        ]

        self.df = self.df[
            (self.df["Low"] <= self.df["Open"])
        ]

        self.df = self.df[
            (self.df["Low"] <= self.df["Close"])
        ]

        after = len(self.df)

        print(f"Invalid OHLC rows removed : {before-after}")

    # =====================================================
    # Detect Outliers (Report Only)
    # =====================================================
    def detect_outliers(self):

        q1 = self.df["Close"].quantile(0.25)
        q3 = self.df["Close"].quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = self.df[
            (self.df["Close"] < lower) |
            (self.df["Close"] > upper)
        ]

        print("=" * 60)
        print("OUTLIER REPORT")
        print("=" * 60)

        print("Number of outliers :", len(outliers))

        return outliers

    # =====================================================
    # Check Date Index
    # =====================================================
    def validate_index(self):

        print("=" * 60)

        print("Index sorted :",
              self.df.index.is_monotonic_increasing)

        print("Unique dates :",
              self.df.index.nunique())

        print("Rows :",
              len(self.df))

    # =====================================================
    # Final Validation
    # =====================================================
    def final_validation(self):

        print("=" * 60)

        print("Missing Values")
        print(self.df.isnull().sum())

        print("=" * 60)

        print("Duplicate Rows")
        print(self.df.duplicated().sum())

    # =====================================================
    # Export Clean Data
    # =====================================================
    def save(self,
             filename="output/clean_stock_data.csv"):

        self.df.to_csv(filename)

        print(f"Dataset saved : {filename}")

    # =====================================================
    # Execute All
    # =====================================================
    def run(self):

        self.summary()

        self.convert_numeric()

        self.remove_duplicates()

        self.sort_date()

        self.handle_missing()

        self.remove_invalid_prices()

        self.remove_invalid_volume()

        self.validate_ohlc()

        self.detect_outliers()

        self.validate_index()

        self.final_validation()

        return self.df