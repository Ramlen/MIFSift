"""Run with python examples/tabular.py. Timestamps and labels are simulated."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import mifsift as ms


def main():
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(2, 4000))
    at = pd.date_range("2025-01-01", periods=len(a), freq="min")
    df = pd.DataFrame(
        dict(
            a=a,
            b=b,
            copy=a,
            empty=np.nan,
            constant=0,
            at=at,
            known=at + pd.Timedelta("10min"),
            flag=(a * b + rng.normal(0, 0.5, len(a)) > 1.8).astype(int),
        )
    )
    train, test = df.iloc[:3000], df.iloc[3000:]
    features = ["a", "b", "copy", "empty", "constant"]
    _, reasons = ms.clean_features(train, features=features, return_report=True)
    print(reasons.to_string(index=False))
    gen = ms.FeatureGenerator(
        features=features,
        time="at",
        label_available_at="known",
        effort="medium",
        feature_set="all",
        operations=["product", "geometry"],
    )
    created = gen.fit_transform(train, "flag")
    future = gen.transform(test[["a", "b", "at"]])
    print(
        gen.report_.sort_values("rank")[["feature", "formula", "coverage", "score"]].to_string(
            index=False
        )
    )

    # Train the downstream model only on labels known at the training cutoff.
    known = train.known <= train["at"].iloc[-1]
    for name, z, z_new in [
        ("raw", train[["a", "b"]], test[["a", "b"]]),
        ("product", created.iloc[:, :1], future.iloc[:, :1]),
        ("geometry", created.iloc[:, 1:], future.iloc[:, 1:]),
        ("both", created, future),
    ]:
        model = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
        )
        model.fit(z.loc[known], train.loc[known, "flag"])
        score = average_precision_score(test.flag, model.predict_proba(z_new)[:, 1])
        print(f"{name:10s} AP = {score:.4f}")


if __name__ == "__main__":
    main()
