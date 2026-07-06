from itertools import product

import numpy as np
import pandas as pd


class AdaptivePolynomialOptimizer:
    def __init__(self, series: np.ndarray):
        self.series   = np.asarray(series, dtype=float)
        self._results: list[dict] = []
        self._best:    dict | None = None
        self._buyhold: dict | None = None
        self._lstm:    dict | None = None
        self._kan:     dict | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def optimize(self, iterations: int = 60):
        degrees      = [1, 2, 3]
        windows      = [30, 50, 60, 100, 120, 140, 160, 180, 200]
        z_thresholds = [1.0, 1.5, 2.0, 2.5]

        combos = [
            (d, w, z)
            for d, w, z in product(degrees, windows, z_thresholds)
            if w <= len(self.series)
        ][:iterations]

        self._buyhold = self._buyhold_metrics()

        print(f"[optimizer] Evaluating {len(combos)} degree/window/z combinations...")
        for degree, window, z in combos:
            metrics = self._evaluate(degree, window, z)
            self._results.append(
                {"degree": degree, "window": window, "z_threshold": z, **metrics}
            )

        self._results.sort(
            key=lambda x: (x["calmar"], x["total_return"], -x["max_drawdown"]),
            reverse=True,
        )
        self._best = self._results[0]
        print(
            f"[optimizer] Best → degree={self._best['degree']}, "
            f"window={self._best['window']}, "
            f"z={self._best['z_threshold']}, "
            f"return={self._best['total_return']:.4f}, "
            f"max_dd={self._best['max_drawdown']:.4f}, "
            f"calmar={self._best['calmar']:.4f}"
        )

        best_window = self._best["window"]
        self._lstm = self._lstm_metrics(window=best_window)
        self._kan  = self._kan_metrics(window=best_window)

        self.compare()

    def get_best(self) -> dict:
        if self._best is None:
            raise RuntimeError("Call optimize() before get_best().")
        return self._best

    def results_df(self) -> pd.DataFrame:
        return pd.DataFrame(self._results)

    def compare(self) -> dict:
        """
        Print a head-to-head table: Strategy vs LSTM vs KAN vs Buy&Hold.
        Win? = Strategy is best on that metric across all available benchmarks.
        """
        if self._best is None or self._buyhold is None:
            raise RuntimeError("Call optimize() first.")

        strat = self._best
        bh    = self._buyhold
        lstm  = self._lstm   # may be None if tensorflow unavailable
        kan   = self._kan    # may be None if pykan / efficient-kan unavailable

        benchmarks = {k: v for k, v in [("LSTM", lstm), ("KAN", kan), ("Buy&Hold", bh)] if v is not None}

        def best_of_all(key, lower_is_better=False):
            rivals = [v[key] for v in benchmarks.values()]
            return strat[key] < min(rivals) if lower_is_better else strat[key] > max(rivals)

        win_return   = best_of_all("total_return")
        win_drawdown = best_of_all("max_drawdown", lower_is_better=True)
        win_calmar   = best_of_all("calmar")
        wins         = sum([win_return, win_drawdown, win_calmar])

        rivals_label = " vs ".join(benchmarks.keys())
        verdict = (
            f"BEATS {rivals_label} on all metrics"    if wins == 3 else
            f"PARTIAL win ({wins}/3 vs {rivals_label})" if wins >= 1 else
            f"LOSES to {rivals_label}"
        )

        # Build table dynamically based on available benchmarks
        cols_data = [("Strategy", strat)] + [(k, v) for k, v in benchmarks.items()]
        nc   = 12
        lcol = 14
        W    = lcol + sum(nc + 1 for _ in cols_data) + 2 + 4

        header = f"{'Metric':<{lcol}}" + "".join(f" {label:>{nc}}" for label, _ in cols_data) + f"  {'Win?':>4}"
        print("\n" + "=" * W)
        print(header)
        print("-" * W)

        def row(label, key, lower_is_better=False):
            win_sym = "✓" if (best_of_all(key, lower_is_better)) else "✗"
            vals = "".join(f" {d[key]:>{nc}.4f}" for _, d in cols_data)
            return f"{label:<{lcol}}{vals}  {win_sym:>4}"

        print(row("Total return", "total_return"))
        print(row("Max drawdown", "max_drawdown", lower_is_better=True))
        print(row("Calmar ratio", "calmar"))
        print("=" * W)
        print(f"Verdict: {verdict}")
        print("=" * W + "\n")

        return {
            "win_return":   win_return,
            "win_drawdown": win_drawdown,
            "win_calmar":   win_calmar,
            "wins":         wins,
            "verdict":      verdict,
        }

    # ------------------------------------------------------------------
    # Shared equity-curve helper
    # ------------------------------------------------------------------

    def _equity_metrics(self, positions: np.ndarray) -> dict:
        """Return total_return / max_drawdown / calmar from a position array."""
        series = self.series
        price_returns = np.diff(series) / np.where(series[:-1] != 0, series[:-1], np.nan)
        strat_returns = positions[:-1] * np.nan_to_num(price_returns)

        if strat_returns.size == 0 or not np.any(positions != 0):
            return {"total_return": 0.0, "max_drawdown": 0.0, "calmar": 0.0}

        equity       = np.cumprod(1.0 + strat_returns)
        total_return = float(equity[-1] - 1.0)
        running_max  = np.maximum.accumulate(equity)
        drawdowns    = (equity - running_max) / running_max
        max_drawdown = float(abs(drawdowns.min()))
        calmar = (total_return / max_drawdown if max_drawdown > 0
                  else total_return * 10.0    if total_return > 0
                  else 0.0)
        return {"total_return": total_return, "max_drawdown": max_drawdown, "calmar": calmar}

    # ------------------------------------------------------------------
    # Benchmarks
    # ------------------------------------------------------------------

    def _buyhold_metrics(self) -> dict:
        return self._equity_metrics(np.ones(len(self.series)))

    def _lstm_metrics(self, window: int = 60, epochs: int = 20) -> dict | None:
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            print("[LSTM] torch not installed — skipping LSTM benchmark.")
            return None

        series = self.series
        n      = len(series)
        if n < window * 2:
            return None

        lo, hi = series.min(), series.max()
        normed = (series - lo) / (hi - lo + 1e-12)

        X = np.array([normed[i - window:i] for i in range(window, n)], dtype=np.float32)
        y = normed[window:].astype(np.float32)

        split = int(len(X) * 0.7)
        if split < 10:
            return None

        X_tr = torch.tensor(X[:split]).unsqueeze(2)   # (N, window, 1)
        y_tr = torch.tensor(y[:split]).unsqueeze(1)   # (N, 1)
        X_te = torch.tensor(X[split:]).unsqueeze(2)

        class _LSTMModel(nn.Module):
            def __init__(self, win: int):
                super().__init__()
                self.lstm   = nn.LSTM(input_size=1, hidden_size=32, batch_first=True)
                self.linear = nn.Linear(32, 1)
            def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                out, _ = self.lstm(x)
                return self.linear(out[:, -1, :])

        model     = _LSTMModel(window)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn   = nn.MSELoss()
        for _ in range(epochs):
            optimizer.zero_grad()
            loss_fn(model.forward(X_tr), y_tr).backward()
            optimizer.step()

        print("[LSTM] Training complete.")
        with torch.no_grad():
            preds = model.forward(X_te).squeeze().numpy()

        test_start = window + split
        positions  = np.zeros(n)
        for k, pred in enumerate(preds):
            idx = test_start + k
            if idx >= n:
                break
            positions[idx] = 1.0 if pred > normed[idx - 1] else -1.0

        return self._equity_metrics(positions)

    def _kan_metrics(self, window: int = 60, steps: int = 50) -> dict | None:
        """
        Train a KAN (Kolmogorov-Arnold Network) for 1-step-ahead price prediction.
        Tries pykan first, then falls back to efficient-kan.
        """
        backend = None
        try:
            import kan as _kan_lib  # noqa: F401
            backend = "pykan"
        except ImportError:
            try:
                import efficient_kan as _eff_lib  # noqa: F401
                backend = "efficient_kan"
            except ImportError:
                pass

        if backend is None:
            print("[KAN] Neither pykan nor efficient-kan installed — skipping KAN benchmark.")
            return None

        try:
            import torch
        except ImportError:
            print("[KAN] torch not installed — skipping KAN benchmark.")
            return None

        series = self.series
        n      = len(series)
        if n < window * 2:
            return None

        lo, hi = series.min(), series.max()
        normed = (series - lo) / (hi - lo + 1e-12)

        X = np.array([normed[i - window:i] for i in range(window, n)], dtype=np.float32)
        y = normed[window:].astype(np.float32)

        split  = int(len(X) * 0.7)
        if split < 10:
            return None

        X_tr = torch.tensor(X[:split])
        y_tr = torch.tensor(y[:split]).unsqueeze(1)
        X_te = torch.tensor(X[split:])
        y_te = torch.tensor(y[split:]).unsqueeze(1)

        if backend == "pykan":
            from kan import KAN  # type: ignore
            kan_model = KAN(width=[window, 4, 1], grid=3, k=3, seed=0)
            dataset   = {"train_input": X_tr, "train_label": y_tr,
                         "test_input":  X_te, "test_label":  y_te}
            # pykan ≥0.2 uses .fit(); older versions use .train()
            train_fn = getattr(kan_model, "fit", None) or getattr(kan_model, "train")
            train_fn(dataset, opt="Adam", steps=steps, lr=1e-3)
            with torch.no_grad():
                preds = kan_model.forward(X_te).squeeze().numpy()

        else:  # efficient_kan
            import torch.nn as nn
            from efficient_kan import KANLinear  # type: ignore

            class _KANModel(nn.Module):
                def __init__(self, win: int):
                    super().__init__()
                    self.l1 = KANLinear(win, 8)
                    self.l2 = KANLinear(8, 1)
                def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                    return self.l2(self.l1(x))

            kan_model = _KANModel(window)
            optimizer = torch.optim.Adam(kan_model.parameters(), lr=1e-3)
            loss_fn   = nn.MSELoss()
            for _ in range(steps):
                optimizer.zero_grad()
                loss_fn(kan_model.forward(X_tr), y_tr).backward()
                optimizer.step()
            with torch.no_grad():
                preds = kan_model.forward(X_te).squeeze().numpy()

        print(f"[KAN/{backend}] Training complete.")

        test_start = window + split
        positions  = np.zeros(n)
        for k, pred in enumerate(preds):
            idx = test_start + k
            if idx >= n:
                break
            positions[idx] = 1.0 if pred > normed[idx - 1] else -1.0

        return self._equity_metrics(positions)

    # ------------------------------------------------------------------
    # Core polynomial evaluation
    # ------------------------------------------------------------------

    def _evaluate(self, degree: int, window: int, z_threshold: float) -> dict:
        """
        Fit a polynomial to the rolling `window`, z-score the last residual,
        go long/short when |z| > z_threshold, score by Calmar ratio.
        """
        series    = self.series
        n         = len(series)
        positions = np.zeros(n)

        for i in range(window, n):
            segment  = series[i - window : i]
            x        = np.arange(window, dtype=float)
            coeffs   = np.polyfit(x, segment, degree)
            fitted   = np.polyval(coeffs, x)
            residuals = segment - fitted
            std       = np.std(residuals)
            if std == 0:
                continue
            z_score = residuals[-1] / std
            if z_score < -z_threshold:
                positions[i] =  1.0   # long
            elif z_score > z_threshold:
                positions[i] = -1.0   # short

        return self._equity_metrics(positions)