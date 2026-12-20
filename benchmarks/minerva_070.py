"""Reproduce the small MINERVA comparison with generated data only.

Run from the checkout with PYTHONPATH=src python benchmarks/minerva_070.py.
The evaluation fixes the budget at three ranked features for every method.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from mifsift import Config, select

SEEDS = (17, 67, 113, 149, 229)
PENALTIES = ("ratio", "interval", "interval_l1", "segment_l2", "none")
SCENARIOS = {
    # number of columns, intercept and coefficients of x0, x1, and (x2**2 - 1)
    "strong": (12, -4.4, 1.25, -1.0, 0.6),
    "weak": (24, -4.9, 1.1, -0.5, 0.3),
}


def sample(rng, n, scenario):
    """Three informative variables and independent Gaussian distractors."""
    m, bias, a, b, c = SCENARIOS[scenario]
    x = rng.standard_normal((n, m))
    logit = bias + a * x[:, 0] + b * x[:, 1] + c * (x[:, 2] ** 2 - 1)
    return x, rng.binomial(1, expit(logit))


def compare(seed, scenario):
    rng = np.random.default_rng(seed)
    train, y = sample(rng, 3000, scenario)
    test, target = sample(rng, 2500, scenario)
    checked = {}
    for penalty in PENALTIES:
        cfg = Config(
            gate_regularizer=penalty,
            interval_strength=0.01,
            sparsity=0.01,
            neural_steps=80,
            gate_steps=60,
            hidden=24,
            neural_batch_size=256,
        )
        report = select(
            train, y, method="minerva", device="cpu", cv=2, random_state=seed, config=cfg
        )
        # Compare equally sized lists, including low scores if fewer than
        # three pass screening. The test target never sets a threshold.
        names = tuple(sorted(report.feature.head(3)))
        if names not in checked:
            clf = HistGradientBoostingClassifier(
                max_iter=70, max_depth=3, early_stopping=False, random_state=seed
            )
            clf.fit(train[:, names], y)
            prob = clf.predict_proba(test[:, names])[:, 1]
            checked[names] = average_precision_score(target, prob)
        yield dict(
            scenario=scenario,
            seed=seed,
            penalty=penalty,
            prevalence=target.mean(),
            features=names,
            hits=len(set(names) & {0, 1, 2}),
            ap=checked[names],
            abs_noise=report.loc[report.feature >= 3, "gate_abs"].mean(),
            outside=report.gate_outside_fraction.mean(),
        )


def main():
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        rows = pd.DataFrame(
            [row for scenario in SCENARIOS for seed in SEEDS for row in compare(seed, scenario)]
        )
    print(rows.to_string(index=False))
    print("Means across seeds (AP standard deviation uses ddof=1)")
    print(
        rows.groupby(["scenario", "penalty"], sort=False)
        .agg(
            prevalence=("prevalence", "mean"),
            hits=("hits", "mean"),
            ap=("ap", "mean"),
            ap_std=("ap", "std"),
            abs_noise=("abs_noise", "mean"),
            outside=("outside", "mean"),
        )
        .to_string()
    )


if __name__ == "__main__":
    main()
