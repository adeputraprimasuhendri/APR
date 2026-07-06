# =========================================================
# main.py
# Full Pipeline: Adaptive Polynomial Regression (APR)
# =========================================================

import glob
import os

from load_data import StockDataLoader
from eda import StockEDA
from data_cleaning import DataCleaning
from feature_engineering import FeatureEngineering
from adaptive_optimizer import AdaptivePolynomialOptimizer
from signal_generation import SignalGenerator
from backtesting import Backtester
from visualization import Visualization
from evaluation import APREvaluator


# =========================================================
# SYMBOLS — auto-detect all CSVs in data/
# =========================================================
SYMBOLS = sorted(glob.glob("data/*.csv"))

all_summaries = []


def run_pipeline(filepath: str):
    symbol = os.path.splitext(os.path.basename(filepath))[0]

    print("\n" + "=" * 60)
    print(f"  RUNNING PIPELINE : {symbol}")
    print("=" * 60)

    # =========================================================
    # 1. LOAD DATA
    # =========================================================
    loader = StockDataLoader(filepath)
    df = loader.run()

    # =========================================================
    # 2. EDA
    # =========================================================
    eda = StockEDA(df)
    eda.run()

    # =========================================================
    # 3. DATA CLEANING
    # =========================================================
    cleaner = DataCleaning(df, output_path=f"data/cleaned_{symbol}.csv")
    df = cleaner.run()
    cleaner.save()

    # =========================================================
    # 4. FEATURE ENGINEERING
    # =========================================================
    fe = FeatureEngineering(df)
    df = fe.run()

    # =========================================================
    # 5. ADAPTIVE OPTIMIZATION
    # =========================================================
    series = df["Close"].values

    optimizer = AdaptivePolynomialOptimizer(series)
    optimizer.optimize(iterations=60)

    best_model = optimizer.get_best()
    results_df = optimizer.results_df()

    # =========================================================
    # 6. SIGNAL GENERATION
    # =========================================================
    signal_gen = SignalGenerator(series, best_model, z_threshold=best_model.get("z_threshold", 2.0))
    signal_df  = signal_gen.run()

    # =========================================================
    # 7. BACKTESTING
    # =========================================================
    backtest = Backtester(series, signal_df)
    results, bt_df = backtest.run()

    # =========================================================
    # 8. EVALUATION — 4 LAYER ANALYSIS
    # =========================================================
    evaluator = APREvaluator(
        series=series,
        signal_df=signal_df,
        backtest_df=bt_df,
        best_model=best_model,
        results_df=results_df,
    )
    eval_results = evaluator.run(output_dir=f"results/{symbol}")

    # =========================================================
    # 9. VISUALIZATION
    # =========================================================
    viz = Visualization(
        price_series=series,
        signal_df=signal_df,
        backtest_df=bt_df,
    )
    viz.run(output_path=f"results/{symbol}/chart.png")

    # collect summary row
    summary = {"symbol": symbol}
    summary.update(eval_results["layer1_model_fit"])
    summary.update(eval_results["layer2_trading"])
    summary.update(eval_results["layer3_risk"])
    summary.update(eval_results["layer4_signal"])
    # drop non-scalar keys
    summary.pop("residuals",        None)
    summary.pop("drawdown_series",  None)
    return summary


# =========================================================
# RUN ALL SYMBOLS
# =========================================================
for filepath in SYMBOLS:
    try:
        summary = run_pipeline(filepath)
        all_summaries.append(summary)
    except Exception as e:
        symbol = os.path.splitext(os.path.basename(filepath))[0]
        print(f"\n[ERROR] {symbol}: {e}")


# =========================================================
# COMBINED SUMMARY CSV
# =========================================================
import pandas as pd

os.makedirs("results", exist_ok=True)
summary_df = pd.DataFrame(all_summaries)
summary_df.to_csv("results/all_symbols_summary.csv", index=False)

print("\n" + "=" * 60)
print("PIPELINE COMPLETED — ALL SYMBOLS")
print("=" * 60)
print(summary_df[["symbol", "sharpe", "max_drawdown_%",
                   "win_rate", "profit_factor",
                   "final_strategy_x", "buy_hold_x"]].to_string(index=False))
print(f"\nFull summary saved to 'results/all_symbols_summary.csv'")
print("=" * 60)