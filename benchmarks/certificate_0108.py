"""Paired lower-bound comparison. Run with python benchmarks/certificate_0108.py.

Each synthetic replicate uses fresh training and audit draws, including the
negative controls. WDBC is a replay on an exposed data family. No tuning on
the reported audit, seed search or selection between the bounds is performed.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.stats import binomtest
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from mifsift import information_loss

SEED = 108216
REPEATS = 200
BOUNDS = ("hoeffding", "log")
SIZES = {
    # Audit rows, training rows.
    "weak": (6000, 2500),
    "null": (6000, 2500),
    "reversed": (6000, 2500),
    "sparse": (6000, 2500),
    "rare_small": (3000, 8000),
    "rare": (30000, 8000),
    "rare_null": (30000, 8000),
    "continuous": (6000, 2500),
    "stratified": (3000, 2500),
    "stratified_null": (3000, 2500),
    "strong": (60000, 0),
}


def learn(index, target, cells):
    # Smoothed empirical probabilities on the training sample only.
    totals = np.bincount(index, minlength=cells)
    return (np.bincount(index, weights=target, minlength=cells) + 1) / (totals + 2)


def scenario(name, rng):
    n, train = SIZES[name]
    total = n + train
    if name.startswith("rare"):
        x = rng.binomial(1, 0.015, total)
        risk = np.where(x == 1, 0.6, 0.002)
        prior = 0.6 * 0.015 + 0.002 * 0.985
        theta = 0.015 * 0.985 * (0.6 - 0.002) ** 2
        if name == "rare_null":
            risk[train:] = prior
            theta = 0
        y = rng.binomial(1, risk)
        g = learn(x[:train], y[:train], 2)[x[train:]]
        return y[train:], g, None, {}, theta, prior

    x = rng.integers(2, size=total)
    if name == "continuous":
        z = rng.uniform(-1, 1, total)
        X = np.column_stack((np.ones(total), z, 2 * x - 1))
        y = rng.binomial(1, X @ [0.5, 0.2, 0.13])
        coef = np.linalg.lstsq(X[:train], y[:train], rcond=None)[0]
        g = np.clip(X[train:] @ coef, 0, 1)
        return y[train:], g, z[train:], dict(continuous=True, lipschitz=0.2), 0.13**2, 0.5

    if name == "strong":
        z = rng.integers(2, size=n)
        g = x ^ z
        return g, g, z, {}, 0.25, 0.5

    options = {}
    if name.startswith("stratified"):
        p = np.array([0.8, 0.15, 0.05])
        z = np.r_[rng.choice(3, size=train, p=p), np.repeat(np.arange(3), n // 3)]
        base = np.array([0.2, 0.4, 0.7])
        strength = np.array([0.12, 0.06, 0.10])
        options = dict(population_weights=dict(enumerate(p)))
    else:
        p = np.array([0.2, 0.3, 0.5])
        z = rng.choice(3, size=total, p=p)
        base = np.array([0.28, 0.45, 0.60])
        strength = np.repeat(0.12, 3)
    sign = 2 * (x ^ (z % 2)) - 1
    risk = base[z] + sign * strength[z]
    theta = p @ (strength**2)
    if name in ("null", "stratified_null"):
        risk[train:] = base[z[train:]]
        theta = 0
    if name == "reversed":
        risk[train:] = base[z[train:]] - sign[train:] * strength[z[train:]]
    y = rng.binomial(1, risk)
    idx = 2 * z + x
    g = learn(idx[:train], y[:train], 6)[idx[train:]]
    retained = z[train:]
    if name == "sparse":
        retained = np.column_stack((retained, rng.integers(25000, size=n)))
    return y[train:], g, retained, options, theta, p @ base


def compare(y, g, z, options, seed):
    rows = [
        information_loss(
            y, g, z, independent_audit=True, random_state=seed, bound=bound, **options
        ).iloc[0]
        for bound in BOUNDS
    ]
    assert rows[0].observed == rows[1].observed
    return rows


def rate(hits):
    k, n = int(np.sum(hits)), len(hits)
    ci = binomtest(k, n).proportion_ci(confidence_level=0.95)
    return dict(count=k, n=n, rate=k / n, ci95=[float(ci.low), float(ci.high)])


def simulate(name, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for rep in range(REPEATS):
        y, g, z, options, theta, prior = scenario(name, rng)
        pair = compare(y, g, z, options, SEED + rep)
        rows.append([[r.observed, r.matched_mass, r.brier_lower, r.pearson_lower] for r in pair])
    result = np.asarray(rows)
    metrics = {}
    for i, method in enumerate(BOUNDS):
        brier, pearson = result[:, i, 2:].T
        metrics[method] = dict(
            brier_mean=float(brier.mean()),
            detected=rate(brier > 0),
            coverage=rate(brier <= theta),
            simultaneous_coverage=rate(
                (brier <= theta) & (pearson <= theta / (prior * (1 - prior)))
            ),
        )
    return dict(
        seed=seed,
        train=SIZES[name][1],
        audit=SIZES[name][0],
        theta=float(theta),
        prior=float(prior),
        observed=float(result[:, 0, 0].mean()),
        matched_mass=float(result[:, 0, 1].mean()),
        **metrics,
    )


def wdbc():
    # WDBC was used in comparison_080.py. The new partition is label-blind.
    data = load_breast_cancer()
    X, y = data.data, 1 - data.target
    order = np.random.default_rng(SEED).permutation(len(y))
    train, audit = order[:260], order[260:]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X[train], y[train])
    g = model.predict_proba(X[audit])[:, 1]
    z = X[audit, list(data.feature_names).index("mean texture")] >= 20
    pair = compare(y[audit], g, z, {}, SEED)
    return dict(
        exposure="Previously used in comparison_080.py. New split, descriptive replay assuming independent cases.",
        seed=SEED,
        retained="mean texture >= 20",
        input_sha256=hashlib.sha256(
            X.astype("<f8").tobytes() + y.astype("u1").tobytes()
        ).hexdigest(),
        train=len(train),
        audit=len(audit),
        positives=int(y[audit].sum()),
        brier=float(brier_score_loss(y[audit], g)),
        **{method: row.to_dict() for method, row in zip(BOUNDS, pair)},
    )


def main():
    with threadpool_limits(limits=1):
        output = dict(
            seed=SEED,
            repeats=REPEATS,
            confidence_level=0.95,
            exposure="Development results after first use. All cases and both bounds reported.",
            numpy=np.__version__,
            scipy=scipy.__version__,
            sklearn=sklearn.__version__,
            certificate_sha256=hashlib.sha256(
                Path(inspect.getfile(information_loss)).read_bytes()
            ).hexdigest(),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            cases={name: simulate(name, SEED + 1000 * (i + 1)) for i, name in enumerate(SIZES)},
            wdbc=wdbc(),
        )
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
