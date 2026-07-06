import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats


class APREvaluator:
    """
    Evaluasi APR dalam 4 layer:
      1. Model Fit Quality
      2. Trading Performance
      3. Risk Analysis
      4. Signal Behavior Analysis
    """

    def __init__(
        self,
        series: np.ndarray,
        signal_df: pd.DataFrame,
        backtest_df: pd.DataFrame,
        best_model: dict,
        results_df: pd.DataFrame,
    ):
        self.series = series
        self.signal_df = signal_df
        self.bt_df = backtest_df
        self.best_model = best_model
        self.results_df = results_df

    def run(self, save_csv: bool = True, output_dir: str = "results"):
        print("\n" + "=" * 60)
        print("       EVALUASI APR — 4 LAYER ANALYSIS")
        print("=" * 60)

        layer1 = self._layer1_model_fit()
        layer2 = self._layer2_trading_performance()
        layer3 = self._layer3_risk_analysis()
        layer4 = self._layer4_signal_behavior()

        self._print_summary(layer1, layer2, layer3, layer4)
        self._plot(layer1, layer2, layer3, layer4)

        if save_csv:
            self._save_csv(layer1, layer2, layer3, layer4, output_dir)

        return {
            "layer1_model_fit": layer1,
            "layer2_trading": layer2,
            "layer3_risk": layer3,
            "layer4_signal": layer4,
        }

    # ----------------------------------------------------------
    # LAYER 1 — Model Fit Quality
    # ----------------------------------------------------------
    def _layer1_model_fit(self) -> dict:
        actual = self.series
        fitted = self.signal_df["fitted"].values

        mask = ~np.isnan(fitted)
        a = actual[mask]
        f = fitted[mask]

        residuals = a - f
        mse  = float(np.mean(residuals ** 2))
        rmse = float(np.sqrt(mse))
        mae  = float(np.mean(np.abs(residuals)))

        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((a - np.mean(a)) ** 2)
        r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

        # Residual normality (Shapiro-Wilk on sample)
        sample = residuals[:5000] if len(residuals) > 5000 else residuals
        _, p_normality = stats.shapiro(sample)

        result = {
            "degree":      self.best_model["degree"],
            "window":      self.best_model["window"],
            "mse":         round(mse,  4),
            "rmse":        round(rmse, 4),
            "mae":         round(mae,  4),
            "r2":          round(r2,   4),
            "p_normality": round(float(p_normality), 4),
            "residuals":   residuals,
        }

        print("\n[ LAYER 1 — Model Fit Quality ]")
        print(f"  Best Degree    : {result['degree']}")
        print(f"  Best Window    : {result['window']}")
        print(f"  MSE            : {result['mse']}")
        print(f"  RMSE           : {result['rmse']}")
        print(f"  MAE            : {result['mae']}")
        print(f"  R²             : {result['r2']}")
        print(f"  Residual p-norm: {result['p_normality']}  "
              f"({'normal' if p_normality > 0.05 else 'non-normal'})")

        return result

    # ----------------------------------------------------------
    # LAYER 2 — Trading Performance
    # ----------------------------------------------------------
    def _layer2_trading_performance(self) -> dict:
        df = self.bt_df
        strat = df["strategy_returns"].dropna()

        total_return    = float(df["equity"].iloc[-1] - 1)
        buy_hold_return = float(df["buy_hold"].iloc[-1] - 1)
        alpha           = total_return - buy_hold_return

        std = strat.std()
        sharpe = float((strat.mean() / std) * np.sqrt(252)) if std > 0 else 0.0

        # Win rate
        winning = strat[strat > 0]
        losing  = strat[strat < 0]
        win_rate = float(len(winning) / len(strat)) if len(strat) > 0 else 0.0

        # Profit factor
        gross_profit = float(winning.sum())
        gross_loss   = float(abs(losing.sum()))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf

        # CAGR (assume 252 trading days/year)
        n_years = len(strat) / 252
        cagr = float((df["equity"].iloc[-1] ** (1 / n_years)) - 1) if n_years > 0 else 0.0

        result = {
            "total_return_%":    round(total_return * 100,    2),
            "buy_hold_return_%": round(buy_hold_return * 100, 2),
            "alpha_%":           round(alpha * 100,           2),
            "cagr_%":            round(cagr * 100,            2),
            "sharpe":            round(sharpe,                4),
            "win_rate":          round(win_rate,              4),
            "profit_factor":     round(profit_factor,         4),
            "final_strategy_x":  round(float(df["equity"].iloc[-1]),   2),
            "buy_hold_x":        round(float(df["buy_hold"].iloc[-1]),  2),
        }

        print("\n[ LAYER 2 — Trading Performance ]")
        print(f"  Total Return   : {result['total_return_%']} %")
        print(f"  Buy & Hold     : {result['buy_hold_return_%']} %")
        print(f"  Alpha          : {result['alpha_%']} %")
        print(f"  CAGR           : {result['cagr_%']} %")
        print(f"  Sharpe Ratio   : {result['sharpe']}")
        print(f"  Win Rate       : {result['win_rate']}")
        print(f"  Profit Factor  : {result['profit_factor']}")

        return result

    # ----------------------------------------------------------
    # LAYER 3 — Risk Analysis
    # ----------------------------------------------------------
    def _layer3_risk_analysis(self) -> dict:
        df   = self.bt_df
        strat = df["strategy_returns"].dropna()

        # Max Drawdown
        rolling_max  = df["equity"].cummax()
        drawdown     = (df["equity"] - rolling_max) / rolling_max
        max_dd       = float(drawdown.min())

        # Drawdown duration
        in_dd        = drawdown < 0
        dd_duration  = int(in_dd.sum())

        # VaR & CVaR (95%)
        var_95  = float(np.percentile(strat, 5))
        cvar_95 = float(strat[strat <= var_95].mean())

        # Sortino Ratio
        downside = strat[strat < 0].std()
        sortino  = float((strat.mean() / downside) * np.sqrt(252)) if downside > 0 else 0.0

        # Calmar Ratio
        n_years = len(strat) / 252
        cagr    = float((df["equity"].iloc[-1] ** (1 / n_years)) - 1) if n_years > 0 else 0.0
        calmar  = float(cagr / abs(max_dd)) if max_dd != 0 else 0.0

        # Volatility (annualised)
        volatility = float(strat.std() * np.sqrt(252))

        result = {
            "max_drawdown_%":  round(max_dd * 100,   2),
            "dd_duration_days": dd_duration,
            "var_95_%":        round(var_95 * 100,   4),
            "cvar_95_%":       round(cvar_95 * 100,  4),
            "sortino":         round(sortino,         4),
            "calmar":          round(calmar,          4),
            "volatility_%":    round(volatility * 100, 2),
            "drawdown_series": drawdown,
        }

        print("\n[ LAYER 3 — Risk Analysis ]")
        print(f"  Max Drawdown   : {result['max_drawdown_%']} %")
        print(f"  DD Duration    : {result['dd_duration_days']} days")
        print(f"  VaR (95%)      : {result['var_95_%']} %")
        print(f"  CVaR (95%)     : {result['cvar_95_%']} %")
        print(f"  Sortino Ratio  : {result['sortino']}")
        print(f"  Calmar Ratio   : {result['calmar']}")
        print(f"  Annualised Vol : {result['volatility_%']} %")

        return result

    # ----------------------------------------------------------
    # LAYER 4 — Signal Behavior Analysis
    # ----------------------------------------------------------
    def _layer4_signal_behavior(self) -> dict:
        sig = self.signal_df["signal"]

        n_buy  = int((sig == 1).sum())
        n_sell = int((sig == -1).sum())
        n_flat = int((sig == 0).sum())
        total  = len(sig)

        # Signal switches (transitions)
        switches = int((sig.diff().fillna(0) != 0).sum())

        # Average holding period per trade
        avg_hold = float(total / switches) if switches > 0 else float(total)

        # Signal autocorrelation (persistence)
        autocorr = float(sig.autocorr(lag=1))

        # Slope distribution
        slope = self.signal_df["slope"].dropna()
        slope_mean = float(slope.mean())
        slope_std  = float(slope.std())

        result = {
            "n_buy":       n_buy,
            "n_sell":      n_sell,
            "n_flat":      n_flat,
            "buy_%":       round(n_buy  / total * 100, 2),
            "sell_%":      round(n_sell / total * 100, 2),
            "flat_%":      round(n_flat / total * 100, 2),
            "n_switches":  switches,
            "avg_hold_days": round(avg_hold, 2),
            "autocorr":    round(autocorr,   4),
            "slope_mean":  round(slope_mean, 4),
            "slope_std":   round(slope_std,  4),
        }

        print("\n[ LAYER 4 — Signal Behavior Analysis ]")
        print(f"  Buy  Signals   : {result['n_buy']}  ({result['buy_%']} %)")
        print(f"  Sell Signals   : {result['n_sell']} ({result['sell_%']} %)")
        print(f"  Flat Signals   : {result['n_flat']} ({result['flat_%']} %)")
        print(f"  Signal Switches: {result['n_switches']}")
        print(f"  Avg Hold (days): {result['avg_hold_days']}")
        print(f"  Autocorrelation: {result['autocorr']}  "
              f"({'persistent' if abs(result['autocorr']) > 0.7 else 'moderate' if abs(result['autocorr']) > 0.4 else 'weak'})")
        print(f"  Slope Mean     : {result['slope_mean']}")
        print(f"  Slope Std      : {result['slope_std']}")

        return result

    # ----------------------------------------------------------
    # Summary verdict
    # ----------------------------------------------------------
    def _print_summary(self, l1, l2, l3, l4):
        print("\n" + "=" * 60)
        print("                  SUMMARY VERDICT")
        print("=" * 60)

        fit_ok     = l1["r2"] >= 0.8
        perf_ok    = l2["total_return_%"] > l2["buy_hold_return_%"]
        risk_ok    = l3["max_drawdown_%"] > -30
        signal_ok  = l4["autocorr"] > 0.4

        print(f"  Model Fit      : {'GOOD  (R²={:.2f})'.format(l1['r2']) if fit_ok else 'WEAK  (R²={:.2f})'.format(l1['r2'])}")
        print(f"  Performance    : {'BEATS Buy&Hold (+{:.1f}%)'.format(l2['alpha_%']) if perf_ok else 'BELOW Buy&Hold ({:.1f}%)'.format(l2['alpha_%'])}")
        print(f"  Risk           : {'ACCEPTABLE (DD={:.1f}%)'.format(l3['max_drawdown_%']) if risk_ok else 'HIGH DD ({:.1f}%)'.format(l3['max_drawdown_%'])}")
        print(f"  Signal         : {'PERSISTENT (autocorr={:.2f})'.format(l4['autocorr']) if signal_ok else 'CHOPPY (autocorr={:.2f})'.format(l4['autocorr'])}")
        print("-" * 60)
        print(f"  Sharpe Ratio   : {l2['sharpe']}")
        print(f"  Max Drawdown   : {round(l3['max_drawdown_%'] / 100, 4)}")
        print(f"  Win Rate       : {l2['win_rate']}")
        print(f"  Profit Factor  : {l2['profit_factor']}")
        print(f"  Final Strategy : {l2['final_strategy_x']}x")
        print(f"  Buy & Hold     : {l2['buy_hold_x']}x")
        print("=" * 60)

    # ----------------------------------------------------------
    # Save results to CSV
    # ----------------------------------------------------------
    def _save_csv(self, l1, l2, l3, l4, output_dir: str):
        import os
        os.makedirs(output_dir, exist_ok=True)

        # --- 1. Summary metrics (all 4 layers in one row) ---
        summary = {
            # Layer 1
            "degree":            l1["degree"],
            "window":            l1["window"],
            "mse":               l1["mse"],
            "rmse":              l1["rmse"],
            "mae":               l1["mae"],
            "r2":                l1["r2"],
            "p_normality":       l1["p_normality"],
            # Layer 2
            "total_return_%":    l2["total_return_%"],
            "buy_hold_return_%": l2["buy_hold_return_%"],
            "alpha_%":           l2["alpha_%"],
            "cagr_%":            l2["cagr_%"],
            "sharpe":            l2["sharpe"],
            "win_rate":          l2["win_rate"],
            "profit_factor":     l2["profit_factor"],
            "final_strategy_x":  l2["final_strategy_x"],
            "buy_hold_x":        l2["buy_hold_x"],
            # Layer 3
            "max_drawdown_%":    l3["max_drawdown_%"],
            "dd_duration_days":  l3["dd_duration_days"],
            "var_95_%":          l3["var_95_%"],
            "cvar_95_%":         l3["cvar_95_%"],
            "sortino":           l3["sortino"],
            "calmar":            l3["calmar"],
            "volatility_%":      l3["volatility_%"],
            # Layer 4
            "n_buy":             l4["n_buy"],
            "n_sell":            l4["n_sell"],
            "n_flat":            l4["n_flat"],
            "buy_%":             l4["buy_%"],
            "sell_%":            l4["sell_%"],
            "flat_%":            l4["flat_%"],
            "n_switches":        l4["n_switches"],
            "avg_hold_days":     l4["avg_hold_days"],
            "autocorr":          l4["autocorr"],
            "slope_mean":        l4["slope_mean"],
            "slope_std":         l4["slope_std"],
        }
        pd.DataFrame([summary]).to_csv(
            os.path.join(output_dir, "evaluation_summary.csv"), index=False
        )

        # --- 2. Optimizer search results ---
        self.results_df.to_csv(
            os.path.join(output_dir, "optimizer_results.csv"), index=False
        )

        # --- 3. Signal + backtest per-bar detail ---
        detail = self.signal_df.copy()
        detail["equity"]           = self.bt_df["equity"].values
        detail["buy_hold"]         = self.bt_df["buy_hold"].values
        detail["strategy_returns"] = self.bt_df["strategy_returns"].values
        detail["drawdown"]         = l3["drawdown_series"].values
        detail.to_csv(
            os.path.join(output_dir, "signal_backtest_detail.csv"), index=False
        )

        print(f"\n[evaluation] CSVs saved to '{output_dir}/'")
        print(f"  - evaluation_summary.csv     (all metrics, 1 row)")
        print(f"  - optimizer_results.csv      (degree/window search)")
        print(f"  - signal_backtest_detail.csv (per-bar price/signal/equity)")

    # ----------------------------------------------------------
    # Visualization — 4 panel chart
    # ----------------------------------------------------------
    def _plot(self, l1, l2, l3, l4):
        fig = plt.figure(figsize=(16, 14))
        fig.suptitle("APR Evaluation — 4 Layer Analysis", fontsize=15, fontweight="bold")
        gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

        # --- L1a: Actual vs Fitted ---
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(self.series, label="Actual Price", color="steelblue", linewidth=1)
        ax1.plot(
            self.signal_df["fitted"].values,
            label=f"APR Fit (deg={l1['degree']}, win={l1['window']})",
            color="orange", linestyle="--", linewidth=1.2,
        )
        ax1.set_title(f"Layer 1 — Model Fit  |  R²={l1['r2']}  RMSE={l1['rmse']}")
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)

        # --- L1b: Residual distribution ---
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.hist(l1["residuals"], bins=60, color="steelblue", edgecolor="white", alpha=0.8)
        ax2.axvline(0, color="red", linestyle="--")
        ax2.set_title("Layer 1 — Residual Distribution")
        ax2.set_xlabel("Residual")
        ax2.grid(True, alpha=0.3)

        # --- L2: Equity curve ---
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.plot(self.bt_df["equity"].values, label="Strategy", color="green")
        ax3.plot(self.bt_df["buy_hold"].values, label="Buy & Hold", color="gray", linestyle="--")
        ax3.set_title(
            f"Layer 2 — Performance  |  Return={l2['total_return_%']}%  "
            f"Sharpe={l2['sharpe']}"
        )
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3)

        # --- L3: Drawdown ---
        ax4 = fig.add_subplot(gs[2, 0])
        ax4.fill_between(
            range(len(l3["drawdown_series"])),
            l3["drawdown_series"].values * 100,
            0, color="red", alpha=0.4,
        )
        ax4.set_title(
            f"Layer 3 — Drawdown  |  Max={l3['max_drawdown_%']}%  "
            f"Sortino={l3['sortino']}"
        )
        ax4.set_ylabel("Drawdown (%)")
        ax4.grid(True, alpha=0.3)

        # --- L4: Signal distribution bar ---
        ax5 = fig.add_subplot(gs[2, 1])
        labels = ["Buy", "Sell", "Flat"]
        values = [l4["buy_%"], l4["sell_%"], l4["flat_%"]]
        colors = ["green", "red", "gray"]
        bars = ax5.bar(labels, values, color=colors, alpha=0.8, edgecolor="white")
        for bar, v in zip(bars, values):
            ax5.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                     f"{v}%", ha="center", va="bottom", fontsize=9)
        ax5.set_title(
            f"Layer 4 — Signal Mix  |  Switches={l4['n_switches']}  "
            f"AvgHold={l4['avg_hold_days']}d"
        )
        ax5.set_ylabel("% of Bars")
        ax5.grid(True, alpha=0.3, axis="y")

        plt.savefig("evaluation.png", dpi=150, bbox_inches="tight")
        plt.show()
        print("[evaluation] Chart saved to 'evaluation.png'")