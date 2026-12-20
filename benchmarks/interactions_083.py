"""Information on small known interactions. No external files required."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import catboost
import numpy as np
import sklearn
import torch
from information_082 import BINS, SEEDS, K, synthetic
from public_data import predict
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import mifsift as ms

DISCRETE = ("mi", "unique_mi", "shapley_mi")
METHODS = (*DISCRETE, "permutation", "minerva", "loco", "masked_mine")
TASKS = ("xor3", "rare_xor3", "copies")


def trial(name, seed):
    x, y, xt, yt, truth = synthetic(name, seed)
    train = len(y) * 4 // 5
    split = [(np.arange(train), np.arange(train, len(y)))]
    scores = {}
    methods = {}
    for method in METHODS:
        start = perf_counter()
        report = ms.select(
            x,
            y,
            method=method,
            device="cpu",
            random_state=42,
            cv=split,
            categorical=list(x) if method in DISCRETE else None,
            config=ms.Config(bins=BINS, neural_batch_size=512),
            top_k=K,
        )
        elapsed = perf_counter() - start
        chosen = tuple(c for c in x if c in report.feature[report.selected].values)
        if chosen not in scores:
            scores[chosen] = float(average_precision_score(yt, predict(x, y, xt, chosen)))
        covered = sum(bool(set(g).intersection(chosen)) for g in truth)
        methods[method] = dict(
            seconds=round(elapsed, 6),
            selected=chosen,
            ap=scores[chosen],
            covered=covered,
            scores=dict(zip(report.feature, report.score)),
        )
    print(name, seed, [r["covered"] for r in methods.values()], flush=True)
    return dict(dataset=name, seed=seed, truth=truth, methods=methods)


def main():
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        trials = [trial(name, seed) for name in TASKS for seed in range(SEEDS)]
    out = dict(
        versions=dict(
            mifsift=ms.__version__,
            torch=torch.__version__,
            catboost=catboost.__version__,
            sklearn=sklearn.__version__,
            numpy=np.__version__,
        ),
        trials=trials,
    )
    Path(__file__).with_name("interactions_results_083.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for name in TASKS:
        for method in METHODS:
            rows = [r["methods"][method] for r in trials if r["dataset"] == name]
            print(
                name,
                method,
                sum(r["covered"] == 3 for r in rows),
                round(np.mean([r["ap"] for r in rows]), 6),
                round(np.median([r["seconds"] for r in rows]), 4),
            )


if __name__ == "__main__":
    main()
