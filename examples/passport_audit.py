"""An external Brier audit and local feature costs on independent synthetic records."""

import argparse

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import FunctionTransformer

import mifsift as ms


def feature(frame, name):
    """Time one complete numeric formula, including DataFrame access and construction."""
    if name == "log_amount":
        values = np.log1p(frame.amount)
    elif name == "amount_to_balance":
        values = frame.amount / (frame.balance + 1)
    elif name == "hour_sin":
        values = np.sin(frame.hour * (2 * np.pi / 24))
    elif name == "device_age_days":
        values = frame.age_seconds / 86400
    else:
        raise KeyError(name)
    return values.to_frame(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="passport-audit.html")
    args = parser.parse_args()
    rng = np.random.default_rng(103)
    n = 40000
    raw = pd.DataFrame(
        dict(
            amount=rng.lognormal(3, 1, n),
            balance=rng.lognormal(5, 0.9, n),
            age_seconds=rng.exponential(30 * 86400, n),
            hour=rng.integers(24, size=n),
        )
    )
    names = ["log_amount", "hour_sin", "device_age_days", "amount_to_balance"]
    X = pd.concat([feature(raw, c) for c in names], axis=1)
    logit = -4.5 + 2.25 * (X.log_amount - 3) + 1.55 * X.hour_sin + 1.6 * (X.device_age_days < 3)
    y = pd.Series(rng.binomial(1, expit(logit)))
    start = 12000
    selector = ms.auto_select(X.iloc[:start], y.iloc[:start], generation="off", effort="medium")
    chosen = selector.selected_features_

    def predictions(columns):
        if not columns:
            return np.full(n - start, y.iloc[:start].mean())
        model = HistGradientBoostingClassifier(max_iter=60, early_stopping=False, random_state=42)
        model.fit(X[columns].iloc[:start], y.iloc[:start])
        return model.predict_proba(X[columns].iloc[start:])[:, 1]

    full = predictions(chosen)
    reduced = pd.DataFrame(
        {name: predictions([c for c in chosen if c != name]) for name in chosen},
        index=X.index[start:],
    )
    # All comparisons are fixed before consulting the external audit labels.
    audit = ms.audit_contributions(y.iloc[start:], full, reduced, independent=True)
    ops = {
        c: FunctionTransformer(feature, kw_args={"name": c}).fit(raw.iloc[:start]) for c in chosen
    }
    timing = ms.transform_cost(ops, raw.iloc[start : start + 1024], repeats=15)
    costs = timing.set_index("operator").us_per_row.to_dict()
    selector.to_html(args.output, contributions=audit, costs=costs)
    print(audit.to_string(index=False))
    print(timing.to_string(index=False))


if __name__ == "__main__":
    main()
