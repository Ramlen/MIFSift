"""Chronological example with a frozen score, missingness and rare events.

Run python examples/antifraud.py [--catboost] [--device cpu|cuda|mps|auto].
No real transactions or network access required.
"""

import argparse

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, log_loss

from mifsift import Config, select


def transactions(n=100_000, seed=92):
    rng = np.random.default_rng(seed)
    old = rng.normal(size=n)
    velocity = rng.normal(size=n)
    foreign = rng.random(n) < 0.07
    raw = -6.1 + 1.15 * old
    # Draw labels once from the original heterogeneous population. No case-control sampling.
    rate = expit(raw + 1.30 * velocity + 1.9 * foreign - 0.95)
    y = rng.binomial(1, rate)
    df = pd.DataFrame(
        dict(
            old_logit=raw,
            velocity=velocity,
            region=np.where(foreign, "cross_border", "local"),
            repeat_score=raw.copy(),
            noise=rng.normal(size=n),
            random_vendor=rng.integers(0, 2000, n),
            fraud=y,
        )
    )
    df.loc[rng.random(n) < 0.04, "velocity"] = np.nan
    return df


def demo(use_catboost=False, device="cpu", seed=92):
    frame = transactions(seed=seed)
    # The last 20% stay outside screening. Features are assumed available at transaction time.
    study, future = frame.iloc[:80_000], frame.iloc[80_000:]
    folds = [(np.arange(end - 500), np.arange(end, end + 20_000)) for end in (40_000, 60_000)]
    methods = ["mi", "cmim", "newton", "ap", "precision_at_k"]
    if use_catboost:
        methods.extend(["catboost", "catboost_batch"])
    cfg = Config(bins=12, iterations=25, alert_fraction=0.005, threads=2)
    report = select(
        study,
        "fraud",
        conditional=["old_logit"],
        baseline="old_logit",
        categorical=["random_vendor"],
        method=methods,
        cv=folds,
        device=device,
        min_positive_folds=2,
        top_k=2,
        config=cfg,
    )
    print(f"Screening fraud rate {study.fraud.mean():.3%}, {study.fraud.sum()} events")
    print(report[["method", "rank", "feature", "score", "reason"]].to_string(index=False))
    shortlist = report.loc[(report.method == "newton") & report.selected, "feature"].tolist()
    print("Selected by validation log-loss", shortlist)
    # Final refit is intentionally outside MIFSift. Score each transaction once on future data.
    from sklearn.linear_model import LogisticRegression

    def design(df):
        parts = {}
        if "velocity" in shortlist:
            parts["velocity"] = df.velocity.fillna(study.velocity.median())
        if "region" in shortlist:
            parts["foreign"] = (df.region == "cross_border").astype(int)
        for c in set(shortlist) - {"velocity", "region"}:
            parts[c] = df[c]
        return pd.DataFrame({"old_logit": df.old_logit, **parts})

    def evaluate(prob):
        return dict(
            logloss=log_loss(future.fraud, prob), ap=average_precision_score(future.fraud, prob)
        )

    xtr, xte = design(study), design(future)

    def fit(cols):
        model = LogisticRegression(max_iter=250).fit(xtr[cols], study.fraud)
        return evaluate(model.predict_proba(xte[cols])[:, 1])

    print(f"Future fraud rate {future.fraud.mean():.3%}, {future.fraud.sum()} events")
    print("Frozen", evaluate(expit(future.old_logit)))
    print("Refitted baseline", fit(["old_logit"]))
    print("Refitted baseline + shortlist", fit(list(xtr.columns)))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--catboost", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=92)
    args = parser.parse_args()
    demo(args.catboost, args.device, args.seed)
