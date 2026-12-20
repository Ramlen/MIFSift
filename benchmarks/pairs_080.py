"""Reproducible pure interaction simulations. No candidate is screened on test data."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import mifsift as ms

SCENARIOS = ("xor", "rare_binary", "rare_sign", "rare_checkerboard", "null")
SEEDS = range(5)
TRAIN, TEST, WIDTH = 16_000, 20_000, 16
# With two discoveries and WIDTH=16, even the smallest simulated p must clear
# both the (WIDTH-1) partner correction and BH over WIDTH candidates.
DRAWS = 2999


def sample(scenario, seed):
    rng = np.random.default_rng([seed, SCENARIOS.index(scenario)])
    i, j = sorted(rng.choice(WIDTH, 2, replace=False).tolist())
    n = TRAIN + TEST
    binary = scenario in ("xor", "rare_binary")
    if binary:
        x = rng.integers(0, 2, size=(n, WIDTH))
        if scenario == "xor":
            y = (x[:, i] ^ x[:, j]) ^ (rng.random(n) < 0.08)
        else:
            # Both inputs have identical Bernoulli(0.5) marginals in both classes.
            flip = rng.random(n) < 0.02
            x[:, j] = x[:, i] ^ flip
            y = rng.random(n) < np.where(flip, 0.45, 0.001)
    else:
        x = rng.uniform(-1, 1, size=(n, WIDTH))
        if scenario == "rare_sign":
            flip = (x[:, i] > 0) ^ (x[:, j] > 0)
            y = rng.random(n) < np.where(flip, 0.0195, 0.0005)
        elif scenario == "rare_checkerboard":
            match = np.floor(4 * (x[:, i] + 1)) == np.floor(4 * (x[:, j] + 1))
            y = rng.random(n) < np.where(match, 0.073, 0.001)
        else:
            y = rng.random(n) < 0.01
    truth = None if scenario == "null" else [i, j]
    return x, y.astype(np.int8), truth, binary


def forest(seed):
    return ExtraTreesClassifier(
        n_estimators=64,
        min_samples_leaf=8,
        random_state=seed,
        class_weight="balanced",
        n_jobs=2,
    )


def rank(x, y, binary, seed):
    policies = {}
    for method in ("anova", "sklearn_mi", "extra_trees", "mi", "jmi", "mrmr", "pair_mi"):
        start = perf_counter()
        if method in ("mi", "jmi", "mrmr", "pair_mi"):
            report = ms.select(x, y, method=method, top_k=2, device="cpu", random_state=seed)
            chosen = report.loc[report.selected, "feature"].tolist()
        else:
            if method == "anova":
                score = f_classif(x, y)[0]
            elif method == "sklearn_mi":
                score = mutual_info_classif(x, y, discrete_features=binary, random_state=seed)
            else:
                score = forest(seed).fit(x, y).feature_importances_
            chosen = np.argsort(-score, kind="stable")[:2].tolist()
        policies[method] = dict(features=sorted(chosen), seconds=perf_counter() - start)
    # Inference is outside the timing and never changes the two-column shortlist.
    full = ms.select(
        x,
        y,
        method="pair_mi",
        top_k=2,
        device="cpu",
        random_state=seed,
        p_value=True,
        n_bootstrap=DRAWS,
    )
    top = full[full.selected]
    pair = policies["pair_mi"]
    assert sorted(top.feature.tolist()) == pair["features"]
    if len(top):
        assert len(top) == 2 and top.pair_partner.tolist() == top.feature.tolist()[::-1]
    pair.update(
        score=float(full.score.iloc[0]),
        p_value=float(full.p_value.iloc[0]),
        q_value=float(full.q_value.iloc[0]),
        ci_low=float(full.ci_low.iloc[0]),
        ci_high=float(full.ci_high.iloc[0]),
        passes_q=bool(len(top) == 2 and top.passes_fdr.all()),
    )
    return policies


def trial(scenario, seed):
    x, y, truth, binary = sample(scenario, seed)
    policies = rank(x[:TRAIN], y[:TRAIN], binary, seed)
    # Every method uses the same held-out model and source-column order.
    cache = {}
    for row in policies.values():
        cols = tuple(row["features"])
        if cols not in cache:
            if not cols:
                pred = np.full(TEST, y[:TRAIN].mean())
            else:
                model = forest(seed).fit(x[:TRAIN, cols], y[:TRAIN])
                pred = model.predict_proba(x[TRAIN:, cols])[:, 1]
            cache[cols] = float(average_precision_score(y[TRAIN:], pred))
        row["test_ap"] = cache[cols]
        row["recovered"] = row["features"] == truth if truth is not None else None
    return dict(
        scenario=scenario,
        seed=seed,
        truth=truth,
        train_positives=int(y[:TRAIN].sum()),
        test_positives=int(y[TRAIN:].sum()),
        methods=policies,
    )


def conditional(n, width):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(n, width + 1))
    z = x[:, -1] = rng.integers(2, size=n)
    y = ((x[:, 16] > 0) ^ (x[:, 22] > 0) ^ z.astype(bool)) & (rng.random(n) < 0.02)
    start = perf_counter()
    report = ms.select(x, y, method="pair_mi", top_k=2, conditional=[width], device="cpu")
    elapsed = perf_counter() - start
    return dict(
        rows=n,
        width=width,
        pairs=width * (width - 1) // 2,
        positives=int(y.sum()),
        truth=[16, 22],
        selected=report.loc[report.selected, "feature"].tolist(),
        seconds=elapsed,
    )


def run():
    trials = []
    for scenario in SCENARIOS:
        for seed in SEEDS:
            trials.append(trial(scenario, seed))
            print(scenario, seed, "complete", flush=True)
    return dict(
        packages=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            sklearn=sklearn.__version__,
            mifsift=ms.__version__,
        ),
        train_n=TRAIN,
        test_n=TEST,
        candidates=WIDTH,
        bootstrap=DRAWS,
        trials=trials,
        conditional=[conditional(18_000, 32), conditional(50_000, 40)],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        data = run()
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
