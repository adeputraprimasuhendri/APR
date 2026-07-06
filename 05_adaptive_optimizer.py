"""
===========================================================
05_adaptive_optimizer.py

Adaptive Polynomial Regression Optimizer
(Bayesian Optimization Approach)

Constraints:
- Window: 30 - 120
- Degree: 1 - 3
- Objective: Max R2, Min RMSE
- Constraint: R2 >= 0.65

Author : Your Name
===========================================================
"""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error


class AdaptivePolynomialOptimizer:

    def __init__(self, series):

        self.series = np.array(series)

        self.results = []

        self.best_model = None

    # =====================================================
    # Polynomial Fit Evaluation
    # =====================================================
    def evaluate(self, window, degree):

        y = self.series[-window:]
        x = np.arange(len(y))

        coef = np.polyfit(x, y, degree)
        pred = np.polyval(coef, x)

        r2 = r2_score(y, pred)
        rmse = np.sqrt(mean_squared_error(y, pred))

        return {
            "window": window,
            "degree": degree,
            "r2": r2,
            "rmse": rmse,
            "coef": coef,
            "pred": pred
        }

    # =====================================================
    # Acquisition Function (custom Bayesian style)
    # =====================================================
    def acquisition(self, r2, rmse):

        # Normalize objective (simple scalar score)
        return r2 - (rmse * 0.01)

    # =====================================================
    # Random Initialization (Bayesian seed)
    # =====================================================
    def initialize_samples(self, n=10):

        samples = []

        for _ in range(n):

            window = np.random.randint(30, 121)

            degree = np.random.randint(1, 4)

            result = self.evaluate(window, degree)

            if result["r2"] >= 0.65:

                score = self.acquisition(
                    result["r2"],
                    result["rmse"]
                )

                result["score"] = score

                samples.append(result)

        return samples

    # =====================================================
    # Bayesian Optimization Loop (simplified)
    # =====================================================
    def optimize(self, iterations=50):

        print("=" * 60)
        print("Adaptive Bayesian Optimization Started")
        print("=" * 60)

        # Initial samples
        self.results = self.initialize_samples(n=15)

        for i in range(iterations):

            # Pick best current sample
            if len(self.results) == 0:
                continue

            best_current = max(
                self.results,
                key=lambda x: x["score"]
            )

            # Exploitation + Exploration
            window_candidate = int(
                np.clip(
                    np.random.normal(best_current["window"], 5),
                    30,
                    120
                )
            )

            degree_candidate = np.random.choice([1, 2, 3])

            result = self.evaluate(
                window_candidate,
                degree_candidate
            )

            if result["r2"] < 0.65:
                continue

            result["score"] = self.acquisition(
                result["r2"],
                result["rmse"]
            )

            self.results.append(result)

            print(
                f"Iter {i+1} | "
                f"Win={window_candidate} | "
                f"Deg={degree_candidate} | "
                f"R2={result['r2']:.4f} | "
                f"RMSE={result['rmse']:.4f}"
            )

        return self.results

    # =====================================================
    # Get Best Model
    # =====================================================
    def get_best(self):

        if len(self.results) == 0:
            return None

        best = max(
            self.results,
            key=lambda x: x["score"]
        )

        self.best_model = best

        print("=" * 60)
        print("BEST MODEL FOUND")
        print("=" * 60)

        print(best)

        return best

    # =====================================================
    # Convert to DataFrame
    # =====================================================
    def results_df(self):

        return pd.DataFrame(self.results)