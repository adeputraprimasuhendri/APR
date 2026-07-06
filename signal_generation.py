import numpy as np
import pandas as pd


class SignalGenerator:
    def __init__(self, series: np.ndarray, best_model: dict, z_threshold: float = 2.0):
        self.series      = series
        self.degree      = best_model["degree"]
        self.window      = best_model["window"]
        self.z_threshold = z_threshold

    def run(self) -> pd.DataFrame:
        series      = self.series
        degree      = self.degree
        window      = self.window
        z_threshold = self.z_threshold
        n           = len(series)

        fitted     = np.full(n, np.nan)
        slope      = np.full(n, np.nan)
        upper_band = np.full(n, np.nan)
        lower_band = np.full(n, np.nan)
        z_score    = np.full(n, np.nan)

        for i in range(window, n):
            segment = series[i - window : i]
            x       = np.arange(window)
            coeffs  = np.polyfit(x, segment, degree)

            fit_i          = np.polyval(coeffs, window - 1)
            fitted[i]      = fit_i

            deriv_coeffs   = np.polyder(coeffs)
            slope[i]       = np.polyval(deriv_coeffs, window - 1)

            # residuals of the window segment against its own fit
            fit_window     = np.polyval(coeffs, x)
            residuals      = segment - fit_window
            std_res        = residuals.std()

            if std_res > 0:
                upper_band[i] = fit_i + z_threshold * std_res
                lower_band[i] = fit_i - z_threshold * std_res
                z_score[i]    = (series[i] - fit_i) / std_res
            else:
                upper_band[i] = fit_i
                lower_band[i] = fit_i
                z_score[i]    = 0.0

        # ── Signal logic ───────────────────────────────────────
        # BUY  : price below lower band AND slope positive  →  mean-reversion + trend confirm
        # SELL : price above upper band AND slope negative  →  overextended + trend confirm
        # FLAT : price inside bands
        signal = np.zeros(n, dtype=int)
        for i in range(window, n):
            if np.isnan(z_score[i]):
                continue
            below_band = series[i] < lower_band[i]
            above_band = series[i] > upper_band[i]
            slope_up   = slope[i] > 0
            slope_down = slope[i] < 0

            if below_band and slope_up:
                signal[i] = 1       # BUY
            elif above_band and slope_down:
                signal[i] = -1      # SELL
            else:
                signal[i] = 0       # FLAT

        print(f"[signal] z_threshold={z_threshold}  "
              f"buy={int((signal==1).sum())}  "
              f"sell={int((signal==-1).sum())}  "
              f"flat={int((signal==0).sum())}")

        return pd.DataFrame({
            "price":      series,
            "fitted":     fitted,
            "upper_band": upper_band,
            "lower_band": lower_band,
            "z_score":    z_score,
            "slope":      slope,
            "signal":     signal,
        })
