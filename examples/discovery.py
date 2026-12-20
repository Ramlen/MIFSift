"""Learn on early transactions, evaluate frozen features on a later period."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import mifsift as ms


def transactions(n=16000):
    """Two planted signals. The base score knows neither interaction."""
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(
        {
            "client": rng.integers(0, 60, n),
            "at": pd.date_range("2025-01-01", periods=n, freq="min"),
            "amount": rng.lognormal(3, 1, n),
            "channel": rng.choice(["app", "web", "pos"], n),
            "new_device": rng.binomial(1, 0.2, n),
        }
    )
    channel = frame.groupby("client")["channel"]
    sequence = channel.shift(2).eq("pos") & channel.shift(1).eq("app")
    rule = frame.channel.eq("web") & frame.new_device.eq(1) & frame.amount.gt(40)
    frame["risk"] = 0.006 + 0.01 * frame.amount.gt(50)
    frame["fraud"] = rng.binomial(1, frame.risk + 0.14 * sequence + 0.62 * rule)
    return frame


def main(output=None):
    data = transactions()
    train, later = data.iloc[:8000], data.iloc[8000:]
    base = dict(baseline="risk", baseline_kind="probability", device="cpu")
    rules = ms.discover_rules(
        train,
        "fraud",
        features=["amount", "channel", "new_device"],
        method="bias_scan",
        search="hybrid",
        budget=256,
        top_k=4,
        **base,
    )
    patterns = ms.discover_sequences(
        train,
        "fraud",
        entity="client",
        time="at",
        events="channel",
        values="amount",
        windows=[2, 5, 10],
        max_gap=0,
        aggregations=["mean", "max"],
        score="mi",
        top_k=4,
        device="cpu",
    )
    for name, generator in [("rules", rules), ("patterns", patterns)]:
        print(
            generator.report_.loc[
                lambda r: r.selected, ["feature", "description", "score", "support", "positives"]
            ].to_string(index=False)
        )
        if output is not None:
            output.mkdir(exist_ok=True, parents=True)
            ms.visualize(generator).to_html(output / f"{name}.html")
    print(rules.to_sql())
    # No later labels enter candidate generation. Earlier events supply context only.
    answer = ms.recommend(
        later,
        "fraud",
        discovery=[rules, patterns],
        context=train.drop(columns="fraud"),
        method=["mi", "anova"],
        final_model="boost",
        top_k=4,
        on_failure="reject",
        **base,
    )
    print(answer.audit[["baseline", "score", "gain", "decision"]].to_string(index=False))
    print(answer.features_to_add)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Directory for two standalone HTML reports")
    main(parser.parse_args().output)
