"""Reproduce the example from the README. Run python examples/report.py."""

import numpy as np
import pandas as pd
from scipy.special import expit

from mifsift import Config, select


def dataset():
    rng = np.random.default_rng(42)
    n = 6000
    known = rng.binomial(1, 0.15, n)
    velocity = rng.normal(size=n)
    log_age = rng.normal(size=n)
    noise = rng.normal(size=n)
    base = -4.5 + 1.5 * known
    y = rng.binomial(1, expit(base - 1.0 + 1.05 * velocity - 0.9 * log_age))
    return pd.DataFrame(
        dict(
            velocity=velocity,
            age_days=np.exp(5 + log_age),
            noise=noise,
            known_copy=known,
            known=known,
            baseline=base,
            fraud=y,
        )
    )


def example(*, filter_by_q=True, p_value=True):
    df = dataset()
    return select(
        df,
        "fraud",
        features=["velocity", "age_days", "noise", "known_copy"],
        conditional=["known"],
        baseline="baseline",
        method=["raw_roc_auc", "raw_ap", "raw_pr_auc", "mi", "newton"],
        p_value=p_value,
        n_bootstrap=499,
        confidence_level=0.95,
        filter_by_q=filter_by_q,
        alpha=0.05,
        cv=3,
        device="cpu",
        config=Config(bins=8),
        random_state=42,
    )


if __name__ == "__main__":
    df = dataset()
    print(f"{len(df)} rows, {df.fraud.sum()} events ({df.fraud.mean():.3%})")
    report = example()
    view = [
        "method",
        "rank",
        "feature",
        "score_up",
        "score_down",
        "direction",
        "score",
        "ci_low",
        "ci_high",
        "p_value",
        "q_value",
        "selected",
        "reason",
    ]
    print(report[view].to_string(index=False, float_format=lambda x: f"{x:.5g}", na_rep="—"))
