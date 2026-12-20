"""Fit the selector separately inside each chronological cross-validation fold."""

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from mifsift import MIFSiftSelector


def main():
    # Synthetic rows in event order. The old score is available before each event.
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        rng.normal(size=(5000, 5)),
        columns=["old_score", "amount", "velocity", "noise_1", "noise_2"],
    )
    probability = expit(-4.8 + X.old_score + 1.6 * X.velocity + 0.9 * X.amount)
    y = pd.Series(rng.binomial(1, probability), index=X.index, name="fraud")
    X.loc[::19, "amount"] = np.nan

    pipe = Pipeline(
        [
            (
                "screen",
                MIFSiftSelector(
                    method=["mi", "anova"], conditional=["old_score"], top_k=2, device="cpu"
                ),
            ),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression()),
        ]
    )
    validation = cross_validate(
        pipe,
        X,
        y,
        cv=TimeSeriesSplit(n_splits=3, gap=20),
        scoring="average_precision",
        return_estimator=True,
        error_score="raise",
    )
    for model, ap in zip(validation["estimator"], validation["test_score"]):
        screen = model.named_steps["screen"]
        print(f"AP={ap:.4f}  new={screen.selected_features_}")

    # Fit the deployable pipeline after the evaluation. The CV clones are independent.
    pipe.fit(X, y)
    print("Final model inputs", pipe.named_steps["screen"].get_feature_names_out().tolist())


if __name__ == "__main__":
    main()
