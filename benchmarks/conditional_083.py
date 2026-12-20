"""Independent stress test fixed after the public-data runs. Binary, rare and wide."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from public_data import predict
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import mifsift as ms

N, TRAIN, DISCOVERY = 20_000, 5000, 4000
WIDTH, SEEDS = 256, 5
METHODS = ("mi", "extra_trees", "permutation", "minerva", "loco", "masked_mine")


def trial(seed):
    rng = np.random.default_rng([83, 256, seed])
    old = rng.binomial(1, 0.15, N)
    # Match the marginal distributions of the signals and distractors.
    freq = np.resize([0.025, 0.14, 0.14, 0.08], WIDTH)
    x = rng.binomial(1, freq, (N, WIDTH)).astype(np.int8)
    a, b, c, e = x[:, :4].T
    p = 0.002 + 0.06 * old + 0.28 * a + 0.30 * b * c + 0.10 * e
    y = (rng.random(N) < p).astype(np.int8)
    order = rng.permutation(WIDTH)
    truth = {f"x{i}" for i in np.flatnonzero(order < 4)}
    frame = pd.DataFrame(x[:, order]).add_prefix("x").assign(old=old)
    train, test = frame.iloc[:TRAIN], frame.iloc[TRAIN:]
    result = {}
    for method in ("baseline", *METHODS, "oracle", "all"):
        seconds = 0.0
        if method in METHODS:
            start = perf_counter()
            report = ms.select(
                train,
                y[:TRAIN],
                conditional=["old"],
                method=method,
                random_state=42,
                device="cpu",
                cv=[(np.arange(DISCOVERY), np.arange(DISCOVERY, TRAIN))],
                config=ms.Config(
                    loco_model="tree",
                    bins=2,
                    neural_steps=100,
                    gate_steps=100,
                    neural_batch_size=512,
                ),
                top_k=4,
            )
            seconds = perf_counter() - start
            cols = report.feature[report.selected].tolist()
        elif method == "all":
            cols = list(frame)[:-1]
        else:
            cols = sorted(truth) if method == "oracle" else []
        pred = predict(train, y[:TRAIN], test, cols + ["old"])
        ap = average_precision_score(y[TRAIN:], pred)
        result[method] = dict(
            seconds=round(seconds, 6),
            selected=cols if method != "all" else None,
            recovered=len(truth.intersection(cols)),
            ap=float(ap),
        )
        print(seed, method, round(ap, 5), round(seconds, 3), flush=True)
    return dict(seed=seed, truth=sorted(truth), prevalence=float(y.mean()), methods=result)


def main():
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        trials = [trial(i) for i in range(SEEDS)]
    Path(__file__).with_name("conditional_results_083.json").write_text(
        json.dumps(trials, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for method in trials[0]["methods"]:
        data = pd.DataFrame([t["methods"][method] for t in trials])
        print(method, data.ap.mean(), data.recovered.mean(), data.seconds.median())


if __name__ == "__main__":
    main()
