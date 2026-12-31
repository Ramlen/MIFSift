"""Paired CPU microbenchmark, independent of generator policy changes.

python benchmarks/efficiency_0109.py --baseline old/src --output speed.json
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn

SEED = 109577
REPEATS = 5


def measure():
    from threadpoolctl import threadpool_limits

    from mifsift import auto_search as search

    rng = np.random.default_rng(SEED)
    n = 24000
    y = rng.binomial(1, 0.034, size=n)
    time = np.arange(n) // 3

    # Tied predictions in both arms of the paired comparison.
    def predictions():
        p = np.round(rng.random(n) * 0.9 + 0.1 * y, 3)
        return np.column_stack((1 - p, p))

    left, right = predictions(), predictions()
    x = pd.DataFrame(rng.normal(size=(12000, 18))).add_prefix("x")
    target = rng.binomial(1, np.where(x.x2 + x.x0 > 2.4, 0.44, 0.014))
    groups = [tuple(x.columns[np.roll(np.arange(18), i)[:5]]) for i in range(18)]
    with threadpool_limits(limits=1):
        # Exclude imports, warm-up and startup costs. Each run has its own cache.
        search._paired_error(y, left, right, time)
        search._Probe(x, target, 8000, 12000, 64 << 20).evaluate(groups[0])
        probe = search._Probe(x, target, 8000, 12000, 64 << 20)
        start = perf_counter()
        values = [probe.evaluate(names)[0] for names in groups]
        order = np.argsort(values)[::-1]
        top = [probe.predict(groups[i]) for i in order[:6]]
        fit_seconds = perf_counter() - start
        start = perf_counter()
        for _ in range(20):
            error = search._paired_error(y, left, right, time)
        paired_seconds = perf_counter() - start
    digest = hashlib.sha256(np.asarray(values + [error]).tobytes())
    for pred in top:
        digest.update(pred.tobytes())
    return dict(
        fits=probe.fits,
        fits_seconds=fit_seconds,
        paired_seconds=paired_seconds,
        hash=digest.hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(measure()))
        return
    if not args.baseline or not args.output:
        parser.error("--baseline and --output are required")
    sources = {"0.10.8": args.baseline.resolve(), "0.10.9": Path("src").resolve()}
    runs = {version: [] for version in sources}
    for i in range(REPEATS):
        for version in list(sources)[:: -1 if i % 2 else 1]:
            env = dict(
                os.environ,
                PYTHONPATH=str(sources[version]),
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
            )
            data = subprocess.check_output(
                [sys.executable, __file__, "--worker"], text=True, env=env
            )
            runs[version].append(json.loads(data))
    if len({r["hash"] for group in runs.values() for r in group}) != 1:
        raise RuntimeError("The paired error, scores or finalist probabilities changed")
    medians = {
        version: {
            k: median(r[k] for r in group) for k in ("fits", "fits_seconds", "paired_seconds")
        }
        for version, group in runs.items()
    }
    result = dict(
        protocol="18 five-feature proposals, then revisit the six best. Train 8000, tune 4000, 64 MiB budget. Separate timing for 20 paired delete-block errors on 24000 tied binary scores. Alternating fresh CPU processes. Synthetic diagnostic only.",
        seed=SEED,
        repeats=REPEATS,
        python=platform.python_version(),
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        source_sha256={
            v: hashlib.sha256((p / "mifsift/auto_search.py").read_bytes()).hexdigest()
            for v, p in sources.items()
        },
        medians=medians,
        runs=runs,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(medians)


if __name__ == "__main__":
    main()
