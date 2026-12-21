"""Identify a cheap copy and retain a correlated pair with an informative difference."""

import numpy as np
import pandas as pd

import mifsift as ms


def main():
    rng = np.random.default_rng(42)
    x, delta = rng.normal(size=(2, 6000))
    df = pd.DataFrame(
        {
            "amount": x,
            "amount_copy": x,
            "limit": x + 1e-5 * delta,
            "fraud": (delta > 1.5).astype(int),
        }
    )
    train = df.iloc[:4800]
    names = ["amount", "amount_copy", "limit"]
    pairs = ms.dependence_report(train, names, method="pearson")
    print(pairs.to_string(index=False))
    result = ms.prune_redundancy(
        train,
        "fraud",
        names,
        method="pearson",
        strategy="cost",
        costs={"amount": 1, "amount_copy": 5, "limit": 2},
    )
    print(result[["feature", "selected", "reason", "loss", "contrast"]].to_string(index=False))
    keep = result.loc[result.selected, "feature"].tolist()
    future = df.iloc[4800:][keep]
    print("Future shape", future.shape)


if __name__ == "__main__":
    main()
