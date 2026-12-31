"""Report automatic generator choices on synthetic ordered events."""

import argparse

import numpy as np
import pandas as pd

import mifsift as ms


def demo(n=3200):
    rng = np.random.default_rng(12803)
    a = rng.normal(size=(n, 4))
    b = rng.normal(size=(n, 4))
    gaps = rng.integers(1, 10, n)
    X = pd.DataFrame(
        {
            "amount": rng.lognormal(size=n),
            "client": 0,
            "at": pd.to_datetime(gaps.cumsum(), unit="s"),
            "sender": list(a),
            "recipient": list(b),
        }
    )
    event = (gaps > 6) & ((a * b).sum(axis=1) > 0)
    y = rng.binomial(1, np.where(event, 0.82, 0.039))
    return X, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="families.html")
    args = parser.parse_args()
    X, y = demo()
    spec = ms.VectorSpec(4, "payments", "v1")
    selector = ms.AutoSelector(
        effort="medium",
        schema={"features": ["amount"]},
        builders=[
            ms.TemporalFeatures("client", "at", windows=(3,)),
            ms.EmbeddingFeatures(
                {"sender": spec, "recipient": spec}, pairs=[("sender", "recipient")]
            ),
        ],
        family_tournament="auto",
    )
    train = selector.fit_transform(X.iloc[:2400], y[:2400])
    future = selector.transform(X.iloc[2400:][selector.required_features_])
    assert future.columns.equals(train.columns)
    print(selector.family_tournament_[["families", "size", "delta", "reason", "selected"]])
    print(selector.conclusion_)
    print(selector.selected_features_)
    selector.to_html(args.output)


if __name__ == "__main__":
    main()
