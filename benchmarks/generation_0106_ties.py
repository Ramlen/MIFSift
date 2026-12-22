"""Explore the effect of independent noise in one binary conjunction control.

This fixed-subset diagnostic is independent of selector code. Run from the
repository root, redirecting stdout to generation_0106_ties.json.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from discovery_0100 import SCORES
from discovery_data import tabular
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

SEEDS = (259, 2593, 2753, 3011, 3347, 4001, 4789, 5087, 5669, 6311)
SUBSETS = [
    ["a", "c", "b", "noise0", "noise3"],
    ["a", "c", "b", "noise3"],
    ["a", "c", "b"],
]


def score(y, p):
    _, keys = np.unique(p, return_inverse=True)
    pos = np.bincount(keys, weights=y)
    neg = np.bincount(keys, weights=1 - y)
    return dict(
        ap=float(average_precision_score(y, p)),
        auc=float(roc_auc_score(y, p)),
        log_loss=float(log_loss(y, p)),
        tied_pairs=float(pos @ neg / (pos.sum() * neg.sum())),
    )


def evaluate():
    data = tabular(29)
    cut = data.end
    rows = len(data.y) - cut
    samples = [data, *(tabular(seed) for seed in SEEDS)]
    test = pd.concat([s.inputs.iloc[cut:] for s in samples])
    target = np.stack([s.y[cut:] for s in samples])
    results = []
    for names in SUBSETS:
        for seed in range(42, 52):
            model = CatBoostClassifier(**dict(SCORES, random_seed=seed))
            model.fit(data.inputs[names].iloc[:cut], data.y[:cut], cat_features=[])
            predictions = model.predict_proba(test[names], thread_count=2)[:, 1].reshape(
                target.shape
            )
            results.append(
                dict(
                    columns=names,
                    seed=seed,
                    blocks=[
                        dict(dataset_seed=s.seed, **score(s.y[cut:], p))
                        for s, p in zip(samples, predictions)
                    ],
                )
            )
    return dict(train=cut, test=rows, train_seed=29, model=SCORES, rows=results)


if __name__ == "__main__":
    print(json.dumps(evaluate(), allow_nan=False, indent=2))
