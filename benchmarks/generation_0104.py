"""Controlled tests of automatic generation. Run separately from the fixed suite.

python benchmarks/generation_0104.py --baseline .baseline --candidate src \
    --output results.json --jobs 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from auto_0104 import SCORES, VERSIONS, compare, snapshot, summarize

SEEDS = (107, 227, 347)
TRAIN = 6000


def sample(case, seed):
    rng = np.random.default_rng(seed)
    n = 8000
    if case == "parity":
        signs = rng.choice([-1.0, 1.0], size=(n, 5))
        x = pd.DataFrame(signs + rng.normal(0, 0.02, signs.shape), columns=list("abcde"))
        x["at"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.arange(n) // 2, unit="min")
        x["customer_id"] = np.arange(n) % 500
        p = np.where(np.prod(signs, axis=1) > 0, 0.92, 0.08)
        return x, rng.binomial(1, p)
    a, b = rng.normal(size=(2, n))
    x = pd.DataFrame(dict(a=a, b=b, c=rng.normal(size=n), d=rng.normal(size=n)))
    if case == "product":
        y = a * b + rng.normal(scale=0.35, size=n) > 1.7
    else:
        # Negative control with a single useful variable and three distractors.
        y = a + rng.normal(scale=0.35, size=n) > 1.7
    return x, y.astype(int)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=Path("src"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(max_workers=args.jobs) as pool:
        root = Path(folder)
        sources = {
            v: snapshot(source, root / v)
            for v, source in zip(VERSIONS, (args.baseline, args.candidate))
        }
        pending = []
        for seed in SEEDS:
            for case in ("product", "parity", "univariate"):
                x, y = sample(case, seed)
                i = len(pending)
                path = root / f"{i}.csv"
                x.assign(target=y).to_csv(path, index=False)
                row = dict(
                    dataset=case,
                    seed=seed,
                    train=TRAIN,
                    test=len(y) - TRAIN,
                    positives=int(y[TRAIN:].sum()),
                    columns=x.shape[1],
                    csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    methods={},
                )
                pending.append(pool.submit(compare, root, i, row, 1))
        trials = [job.result() for job in pending]
        stats = {
            case: summarize([r for r in trials if r["dataset"] == case])
            for case in ("product", "parity", "univariate")
        }
        report = dict(source_sha256=sources, model=SCORES, repeats=1, trials=trials, summary=stats)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
