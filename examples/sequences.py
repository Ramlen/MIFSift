"""Learn history windows, transform later events and compare with known past labels."""

import numpy as np
import pandas as pd

from mifsift import SequenceSelector, select_sequences


def events(n=8000):
    """Generate an ordered event stream. Fraud is more likely after a spike in spending."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "client": np.arange(n) % 40,
            "at": pd.date_range("2025-01-01", periods=n, freq="min"),
            "amount": rng.lognormal(3.0, 0.9, n).round(2),
        }
    )
    recent = df.groupby("client").amount.transform(
        lambda values: values.shift().rolling(5, min_periods=5).mean()
    )
    df["fraud"] = rng.binomial(1, np.where(recent > 40, 0.18, 0.01))
    df["known_at"] = df["at"] + pd.to_timedelta(rng.integers(10, 100, n), unit="min")
    return df


def main():
    df = events()
    # Restrict training to events whose labels are known before the first prediction.
    cut = 6400
    history = df.iloc[:cut]
    train = history.iloc[:-100]
    assert train.known_at.max() < df["at"].iloc[cut]
    schema = dict(sequences="amount", entity="client", time="at", device="cpu")
    fs = SequenceSelector(
        **schema,
        current=True,
        windows=[3, 5, 10, "4h", "1d"],
        feature_set="all",
        top_k=4,
        options={"label_available_at": "known_at"},
    )
    fs.fit(train.drop(columns="fraud"), train.fraud)
    print(fs.report_.loc[fs.report_.selected, ["feature", "coverage", "score", "decision"]])
    print("Audit AP gain", round(fs.report_.attrs["audit"]["gain"], 5))
    # No outcome or release column is needed to apply the selected recipes.
    inputs = ["client", "at", "amount"]
    future = fs.transform(df.iloc[cut:][inputs], context=history[inputs])
    print(future.head(3).round(2))

    # Optional. Condition on the two most recent labels already available at prediction.
    info = select_sequences(
        train,
        "fraud",
        **schema,
        method="transfer_entropy",
        label_available_at="known_at",
        label_lags=2,
        windows=[3, 5, 10],
        aggregations=["mean", "max"],
    )
    print(info[["feature", "transfer_entropy", "incremental_mi", "label_coverage"]].round(5))

    # Equivalent array input for the last ten events of each client.
    rows = [np.arange(max(i % 40, i - 400), i, 40) for i in range(len(df))]
    arrays = pd.DataFrame(
        {
            "past": [df.amount.to_numpy()[idx] for idx in rows],
            "times": [df["at"].to_numpy()[idx] for idx in rows],
            "at": df["at"],
            "amount": df.amount,
        }
    )
    report = select_sequences(
        arrays,
        df.fraud,
        sequences=["past"],
        timestamps="times",
        time="at",
        current="amount",
        method="mi",
        windows=[3, 5, 10, "4h"],
        device="cpu",
        selected_only=True,
    )
    print(report[["feature", "score", "coverage"]].round(5))


if __name__ == "__main__":
    main()
