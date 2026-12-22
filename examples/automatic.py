"""Automatic selection on an event log. No files, downloads or extras required."""

import argparse

import numpy as np
import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import mifsift as ms


def events():
    rng = np.random.default_rng(42)
    n = 6000
    amounts = rng.lognormal(2, 1, n)
    data = pd.DataFrame(
        dict(
            customer_id=np.arange(n) % 60,
            timestamp=pd.date_range("2025-01-01", periods=n, freq="min"),
            channel=rng.choice(["app", "web", "pos"], n),
            device_id=rng.integers(0, 140, n),
            amount=amounts,
        )
    )
    # The previous amount matters. Selection receives no precomputed lags.
    prev = data.groupby("customer_id").amount.shift()
    rate = np.where(prev > 30, 0.38, 0.004) + 0.025 * (data.channel == "web")
    data["fraud"] = rng.binomial(1, rate)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--effort", choices=["light", "medium", "heavy"], default="medium")
    parser.add_argument("--output", help="Write a standalone report to this HTML file")
    args = parser.parse_args()
    x = events()
    y = x.pop("fraud")
    cut = 4800
    select = ms.AutoSelector(effort=args.effort)
    # The selector preserves categories, missing values and the original index.
    prepare = make_column_transformer(
        (
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
            make_column_selector(dtype_include=np.number),
        ),
        (OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude=np.number)),
    )
    pipeline = make_pipeline(select, prepare, LogisticRegression(max_iter=300))
    pipeline.fit(x.iloc[:cut], y.iloc[:cut])
    print(select.generation_plan_.to_string(index=False))
    print("Required inputs", select.required_features_)
    print(select.validation_blocks_.to_string(index=False))
    print(
        select.passport_[["feature", "sources", "status", "frequency", "loco"]].to_string(
            index=False
        )
    )
    print(
        select.family_loco_[["kind", "family", "contribution", "accepted", "reason"]].to_string(
            index=False
        )
    )
    print(select.funnel_.to_string(index=False))
    print(
        select.generated_cleaning_[["feature", "reason", "representative"]]
        .head()
        .to_string(index=False)
    )
    print(select.conclusion_)
    print(select.transform(x.iloc[cut:]).head(3).to_string())
    prediction = pipeline.predict_proba(x.iloc[cut:])[:, 1]
    print("External AP", round(average_precision_score(y.iloc[cut:], prediction), 4))
    if args.output:
        select.to_html(args.output)


if __name__ == "__main__":
    main()
