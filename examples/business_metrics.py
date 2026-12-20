"""Examples of monetary recall and detections under a review budget."""

from functools import partial

import numpy as np
import pandas as pd

from mifsift import quick_select, recommend, select


def at_budget(score, value, k):
    """Expected total in the top k, breaking score ties uniformly at random."""
    k = min(k, len(score))
    if k <= 0:
        return 0.0
    threshold = np.partition(score, -k)[-k]
    above = score > threshold
    tied = score == threshold
    fraction = (k - above.sum()) / tied.sum()
    return float(value[above].sum() + fraction * value[tied].sum())


def ruble_recall(y_true, y_score, *, amount, share=0.05):
    """Fraction of the monetary fraud volume found by reviewing a share of rows."""
    fraud = y_true * amount
    total = fraud.sum()
    k = int(np.ceil(share * len(y_true)))
    return at_budget(y_score, fraud, k) / total if total else 0.0


def detections(y_true, y_score, *, budget):
    """Expected number of true alerts for a fixed maximum number of reviews."""
    return at_budget(y_score, y_true, budget)


def missed_rubles(y_true, y_score, *, amount, budget):
    """Monetary loss remaining after reviewing up to budget transactions."""
    fraud = y_true * amount
    return float(fraud.sum() - at_budget(y_score, fraud, budget))


def transactions():
    rng = np.random.default_rng(42)
    n = 15000
    velocity, device, noise = rng.normal(size=(3, n))
    amount = np.round(rng.lognormal(7, 0.8, n), 2)
    p = 1 / (1 + np.exp(5 - 2 * velocity - device))
    return pd.DataFrame(
        dict(
            velocity=velocity,
            device=device,
            noise=noise,
            amount_rub=amount,
            fraud=rng.binomial(1, p),
        )
    )


def main():
    df = transactions()
    data = {"amount": "amount_rub"}
    # A metric-only column is not an implicit candidate.
    fast = quick_select(
        df,
        "fraud",
        metric=ruble_recall,
        metric_data=data,
        top_k=2,
        return_report=True,
        device="cpu",
        on_failure="reject",
    )
    print(fast.features_to_add)
    print(fast.audit[["metric_name", "baseline", "score", "gain", "decision"]])

    # The review budget applies separately to each evaluation sample.
    hits = select(
        df,
        "fraud",
        features=["velocity", "device", "noise"],
        method="boost",
        metric=partial(detections, budget=100),
        device="cpu",
    )
    print(hits[["feature", "base_custom", "custom", "delta_custom"]])

    # Use the same loss for discovery models and for the final validation.
    cost = partial(missed_rubles, budget=100)
    result = recommend(
        df,
        "fraud",
        method=["mi", "boost"],
        metric=cost,
        final_metric=cost,
        greater_is_better=False,
        metric_data=data,
        time_windows=1,
        top_k=2,
        final_model="boost",
        device="cpu",
        on_failure="reject",
    )
    print(result.features_to_add)
    print(result.audit[["metric_name", "baseline", "score", "gain", "decision"]])


if __name__ == "__main__":
    main()
