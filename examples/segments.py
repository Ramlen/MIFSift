"""Learn segment aggregates from a stream. Run with python examples/segments.py."""

import numpy as np
import pandas as pd

from mifsift import SequenceSelector, select_sequences


def events(seed=91):
    """The event rate depends on prior app turnover within the last 20 payments."""
    rng = np.random.default_rng(seed)
    n = 10000
    frame = pd.DataFrame(
        dict(
            at=pd.date_range("2025-01-01", periods=n, freq="min"),
            client=np.arange(n) % 40,
            amount=rng.exponential(100, n).round(2),
            fee=rng.uniform(0, 3, n).round(2),
            channel=rng.choice(["app", "pos", "atm"], size=n),
            currency=rng.choice(["USD", "EUR"], size=n),
        )
    )
    app = frame.amount.where(frame.channel == "app", 0.0)
    previous = app.groupby(frame.client).transform(
        lambda group: group.shift().rolling(20, min_periods=1).sum()
    )
    frame["fraud"] = rng.binomial(1, np.where(previous > 1150, 0.28, 0.006))
    return frame


def main():
    df = events()
    train, future = df.iloc[:8000], df.iloc[8000:]
    features = dict(
        sequences=["amount", "fee"],
        entity="client",
        time="at",
        windows=[5, 20, "1d"],
        aggregations={"amount": ["sum", "max"], "fee": ["mean"]},
        segments={"channel": ["app", "atm"], ("channel", "currency"): [("app", "EUR")]},
        same_as_current=["channel", ("channel", "currency")],
        segment_aggregations={"amount": ["sum", "count", "sum_share"], "fee": ["mean"]},
        segment_window="both",
        device="cpu",
    )
    ranking = select_sequences(train, "fraud", **features, method="mi")
    columns = ["feature", "segment_mode", "match_rate", "score"]
    print(ranking[columns].head(6).to_string(index=False))

    # Keep the existing channel as a baseline input, independently of the history rules.
    selector = SequenceSelector(**features, conditional=["channel"], top_k=4)
    selector.fit(train.drop(columns="fraud"), train.fraud)
    print("Selected", selector.selected_features_)
    print("Audit", selector.report_.attrs["audit"]["decision"])
    X_next = selector.transform(future.drop(columns="fraud"), context=train.drop(columns="fraud"))
    print(X_next.head(3).to_string())

    # If channel values are unknown in advance, learn frequent values at fit time.
    automatic = select_sequences(
        train,
        "fraud",
        "amount",
        entity="client",
        time="at",
        method="mi",
        windows=[20],
        segments=["channel", ("channel", "currency")],
        max_segments=2,
        aggregations=[],
        segment_aggregations=["sum"],
        device="cpu",
    )
    print(automatic[["segment_by", "segment_value", "score"]].to_string(index=False))


if __name__ == "__main__":
    main()
