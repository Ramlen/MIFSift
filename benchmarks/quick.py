"""Reproducible bounded quick screen and pure-noise checks. Only synthetic data."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit

from mifsift import quick_select


def large(n):
    rng = np.random.default_rng(515)
    x = rng.standard_normal(n, dtype=np.float32)
    flag = rng.random(n, dtype=np.float32) < 0.06
    df = pd.DataFrame(dict(signal=x, flag=flag), copy=False)
    for i in range(4):
        df[f"noise_{i}"] = rng.standard_normal(n, dtype=np.float32)
    y = rng.binomial(1, expit(-7.3 + 1.65 * x + 1.45 * flag)).astype(np.int8)
    start = perf_counter()
    r = quick_select(df, y, device="cpu", return_report=True)
    print(f"{n:,} rows, {y.sum():,} events, {perf_counter() - start:.3f} s")
    print(r.features_to_add)
    print(r.audit.to_string(index=False))


def noise(repeats):
    for n, width in [(10_000, 12), (100_000, 5)]:
        proposed = accepted = positive = 0
        for seed in range(8100, 8100 + repeats):
            rng = np.random.default_rng(seed)
            x = rng.normal(size=(n, width)).astype(np.float32)
            y = rng.binomial(1, 0.01, n)
            r = quick_select(x, y, device="cpu", return_report=True)
            proposed += bool(r.selected_features)
            positive += r.audit.gain.item() > 0
            accepted += bool(r.features_to_add)
        print(n, width, repeats, "proposed", proposed, "gain>0", positive, "accepted", accepted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--noise-repeats", type=int, default=0)
    args = parser.parse_args()
    large(args.rows)
    if args.noise_repeats:
        noise(args.noise_repeats)
