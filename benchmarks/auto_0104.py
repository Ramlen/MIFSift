r"""Compare both releases on the fixed 17 tasks and three redundancy series.

    python benchmarks/auto_0104.py --baseline .baseline --candidate src \
        --data .benchmark-data --download --output results --jobs 4

Use --series new to run only the additional replication seeds.
The 0.10.3 worker already checks the imported version, independent holdout,
repeatability of the first transformed batch and consistency of output schema.
Reuse that exact protocol, including input loading and timing boundaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, median

import catboost
import numpy as np
import pandas as pd
import scipy
import sklearn
from auto_0103 import EFFORTS, snapshot
from discovery_0100 import SCORES
from threadpoolctl import threadpool_limits

VERSIONS = ("0.10.3", "0.10.4")
SEEDS = {
    "redundancy_0104": (19, 29, 39),
    "redundancy_0104_independent": (49, 59, 69),
    "redundancy_0104_new": (79, 89, 99),
}
WORKER = Path(__file__).with_name("auto_0103.py")


def datasets(group, data, download):
    if group == "auto_0104":
        from auto_0101 import datasets as original

        yield from original(data, download)
    else:
        from redundancy_0103 import CASES, TRAIN, sample

        for case in CASES:
            for seed in SEEDS[group]:
                frame, y = sample(case, seed)
                yield case, seed, frame, y, TRAIN


def prepare_csv(path, x, y):
    """Use exactly the same bytes for both versions and detect changed data on replay."""
    x.assign(target=y).to_csv(path, index=False)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def worker(root, version, path, train, effort, script=WORKER):
    raw = subprocess.check_output(
        [sys.executable, script, "_worker", path, str(train), effort, version],
        text=True,
        env=dict(
            os.environ,
            PYTHONPATH=str(root / version),
            PYTHONHASHSEED="0",
            LOKY_MAX_CPU_COUNT="2",
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",
        ),
    )
    return json.loads(raw)


def compare(root, index, row, repeats):
    """Run each matched pair in order. Schedule only different datasets concurrently."""
    path = root / f"{index}.csv"
    for j, effort in enumerate(EFFORTS):
        pair = row["methods"][effort] = {version: [] for version in VERSIONS}
        for rep in range(repeats):
            for version in VERSIONS[::-1] if (index + j + rep) % 2 else VERSIONS:
                result = worker(root, version, path, row["train"], effort)
                # The historical worker only recorded final pruning for one version.
                result.pop("dropped", None)
                pair[version].append(result)
                print(
                    row["dataset"],
                    row["seed"],
                    effort,
                    rep + 1,
                    version,
                    round(result["ap"], 6),
                    len(result["features"]),
                    result["seconds"],
                    result["peak_mib"],
                    flush=True,
                )
    return row


def summarize(rows):
    report = {}
    for effort in EFFORTS:
        pairs = [row["methods"][effort] for row in rows]
        stats = report[effort] = {}
        for version in VERSIONS:
            groups = [pair[version] for pair in pairs]
            stats[version] = dict(
                ap=mean(mean(r["ap"] for r in g) for g in groups),
                features=mean(mean(len(r["features"]) for r in g) for g in groups),
                seconds=median(median(r["seconds"] for r in g) for g in groups),
                peak_mib=median(median(r["peak_mib"] for r in g) for g in groups),
            )
        delta = [
            mean(r["ap"] for r in pair[VERSIONS[1]]) - mean(r["ap"] for r in pair[VERSIONS[0]])
            for pair in pairs
        ]
        stats["wins"] = sum(x > 1e-12 for x in delta)
        stats["losses"] = sum(x < -1e-12 for x in delta)
        stats["ties"] = len(pairs) - stats["wins"] - stats["losses"]
    return report


def run():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=Path("src"))
    parser.add_argument("--data", type=Path, default=Path(".benchmark-data"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--series", choices=("all", "previous", "new"), default="all")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    args.output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        sources = {
            v: snapshot(source, root / v)
            for v, source in zip(VERSIONS, (args.baseline, args.candidate))
        }
        sys.path.insert(0, str(root / VERSIONS[0]))
        metadata = dict(
            python=platform.python_version(),
            platform=platform.system(),
            architecture=platform.machine(),
            catboost=catboost.__version__,
            pandas=pd.__version__,
            sklearn=sklearn.__version__,
            numpy=np.__version__,
            scipy=scipy.__version__,
            model=SCORES,
            source_sha256=sources,
            jobs=args.jobs,
        )
        series = ("auto_0104", *SEEDS)
        if args.series == "previous":
            series = series[:-1]
        elif args.series == "new":
            series = series[-1:]
        for group in series:
            repeats = 2 if group == "auto_0104" else 1
            cases = []
            for i, (name, seed, x, y, n) in enumerate(datasets(group, args.data, args.download)):
                path = root / f"{i}.csv"
                digest = prepare_csv(path, x, y)
                cases.append(
                    dict(
                        dataset=name,
                        seed=seed,
                        train=n,
                        test=len(y) - n,
                        columns=x.shape[1],
                        positives=int(y[n:].sum()),
                        csv_sha256=digest,
                        methods={},
                    )
                )
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                tasks = {
                    pool.submit(compare, root, i, row, repeats): i for i, row in enumerate(cases)
                }
                complete = {}
                for future in as_completed(tasks):
                    complete[tasks[future]] = future.result()
                    trials = [complete[k] for k in sorted(complete)]
                    report = dict(
                        **metadata, repeats=repeats, trials=trials, summary=summarize(trials)
                    )
                    (args.output / f"{group}.json").write_text(
                        json.dumps(report, indent=2, allow_nan=False) + "\n"
                    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
