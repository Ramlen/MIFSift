"""Compare categorical encoders on identical chronological folds. Synthetic rows only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import TimeSeriesSplit

from mifsift import Config, select


def dataset(n=100_000, seed=144):
    rng = np.random.default_rng(seed)
    # The latent risk is independent of the identifier's numeric value and frequency.
    lookup = np.zeros(1000)
    lookup[rng.choice(len(lookup), 65, replace=False)] = 3.5
    vendor = rng.integers(0, len(lookup), n)
    channel = rng.choice(["web", "app", "qr"], n, p=[0.3, 0.55, 0.15])
    base = -5.7 + 0.6 * rng.normal(size=n)
    y = rng.binomial(1, expit(base + lookup[vendor] + 1.15 * (channel == "qr")))
    return pd.DataFrame(dict(vendor=vendor, channel=channel, base=base, event=y))


def compare():
    df = dataset()
    folds = list(TimeSeriesSplit(n_splits=3, gap=200).split(df))
    runs = []
    for mode in ("native", "onehot", "frequency", "ordered", "auto"):
        r = select(
            df,
            "event",
            ["vendor", "channel"],
            baseline="base",
            categorical=["vendor"],
            method=["tree", "boost"],
            metric="ap",
            device="cpu",
            cv=folds,
            config=Config(cat_encoding=mode, cat_order="time", iterations=15, depth=3),
        )
        r["mode"] = mode
        runs.append(r)
    table = pd.concat(runs, ignore_index=True)
    print(f"{len(df)} synthetic rows, {df.event.mean():.3%} events")
    print(table.pivot(index=["method", "feature"], columns="mode", values="score").to_string())
    print(
        table.loc[table["mode"] == "auto", ["method", "feature", "encoder_by_fold"]].to_string(
            index=False
        )
    )
    return table


if __name__ == "__main__":
    compare()
