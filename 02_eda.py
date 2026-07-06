"""
===========================================================
02_eda.py

Exploratory Data Analysis (EDA)
Adaptive Polynomial Regression Framework

Author : Your Name
===========================================================
"""

import os
import matplotlib.pyplot as plt
import pandas as pd


class StockEDA:

    def __init__(self, df, output_dir="output/eda"):

        self.df = df.copy()
        self.output_dir = output_dir

        os.makedirs(output_dir, exist_ok=True)

    # ======================================================
    # Dataset Overview
    # ======================================================
    def overview(self):

        print("=" * 60)
        print("DATASET OVERVIEW")
        print("=" * 60)

        print("\nShape")
        print(self.df.shape)

        print("\nColumns")
        print(self.df.columns.tolist())

        print("\nData Types")
        print(self.df.dtypes)

        print("\nHead")
        print(self.df.head())

        print("\nTail")
        print(self.df.tail())

    # ======================================================
    # Statistics
    # ======================================================
    def statistics(self):

        print("=" * 60)
        print("DESCRIPTIVE STATISTICS")
        print("=" * 60)

        print(self.df.describe())

    # ======================================================
    # Missing Values
    # ======================================================
    def missing_values(self):

        print("=" * 60)
        print("MISSING VALUES")
        print("=" * 60)

        print(self.df.isnull().sum())

    # ======================================================
    # Duplicate Rows
    # ======================================================
    def duplicates(self):

        print("=" * 60)
        print("DUPLICATE ROWS")
        print("=" * 60)

        print(self.df.duplicated().sum())

    # ======================================================
    # Date Range
    # ======================================================
    def date_information(self):

        print("=" * 60)
        print("DATE INFORMATION")
        print("=" * 60)

        print("Start :", self.df.index.min())
        print("End   :", self.df.index.max())
        print("Rows  :", len(self.df))

    # ======================================================
    # Price Plot
    # ======================================================
    def plot_close(self):

        plt.figure(figsize=(14,5))

        plt.plot(
            self.df.index,
            self.df["Close"]
        )

        plt.title("Closing Price")
        plt.xlabel("Date")
        plt.ylabel("Price")

        plt.tight_layout()

        plt.savefig(
            f"{self.output_dir}/close_price.png",
            dpi=300
        )

        plt.close()

    # ======================================================
    # Volume Plot
    # ======================================================
    def plot_volume(self):

        plt.figure(figsize=(14,4))

        plt.bar(
            self.df.index,
            self.df["Volume"]
        )

        plt.title("Trading Volume")

        plt.tight_layout()

        plt.savefig(
            f"{self.output_dir}/volume.png",
            dpi=300
        )

        plt.close()

    # ======================================================
    # Histogram
    # ======================================================
    def histogram(self):

        plt.figure(figsize=(8,5))

        self.df["Close"].hist(bins=40)

        plt.title("Distribution of Closing Price")

        plt.tight_layout()

        plt.savefig(
            f"{self.output_dir}/hist_close.png",
            dpi=300
        )

        plt.close()

    # ======================================================
    # Boxplot
    # ======================================================
    def boxplot(self):

        plt.figure(figsize=(5,5))

        plt.boxplot(self.df["Close"])

        plt.title("Close Price")

        plt.tight_layout()

        plt.savefig(
            f"{self.output_dir}/boxplot_close.png",
            dpi=300
        )

        plt.close()

    # ======================================================
    # Daily Return
    # ======================================================
    def daily_return(self):

        returns = self.df["Close"].pct_change()

        plt.figure(figsize=(14,4))

        plt.plot(
            self.df.index,
            returns
        )

        plt.title("Daily Return")

        plt.tight_layout()

        plt.savefig(
            f"{self.output_dir}/daily_return.png",
            dpi=300
        )

        plt.close()

    # ======================================================
    # Rolling Statistics
    # ======================================================
    def rolling_statistics(self):

        rolling_mean = self.df["Close"].rolling(20).mean()

        rolling_std = self.df["Close"].rolling(20).std()

        plt.figure(figsize=(14,5))

        plt.plot(
            self.df.index,
            self.df["Close"],
            label="Close"
        )

        plt.plot(
            self.df.index,
            rolling_mean,
            label="Rolling Mean (20)"
        )

        plt.plot(
            self.df.index,
            rolling_std,
            label="Rolling Std (20)"
        )

        plt.legend()

        plt.tight_layout()

        plt.savefig(
            f"{self.output_dir}/rolling_statistics.png",
            dpi=300
        )

        plt.close()

    # ======================================================
    # Correlation
    # ======================================================
    def correlation(self):

        numeric = self.df.select_dtypes(include="number")

        corr = numeric.corr()

        print("=" * 60)
        print("CORRELATION")
        print("=" * 60)

        print(corr)

        corr.to_csv(
            f"{self.output_dir}/correlation.csv"
        )

    # ======================================================
    # Run All
    # ======================================================
    def run(self):

        self.overview()

        self.statistics()

        self.missing_values()

        self.duplicates()

        self.date_information()

        self.correlation()

        self.plot_close()

        self.plot_volume()

        self.histogram()

        self.boxplot()

        self.daily_return()

        self.rolling_statistics()

        print("=" * 60)
        print("EDA COMPLETED")
        print(f"Output Folder : {self.output_dir}")
        print("=" * 60)