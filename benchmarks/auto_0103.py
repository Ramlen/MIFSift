r"""Paired AutoSelector benchmark on the 17 fixed splits of auto_0101.

Pass directories containing the mifsift package. For example, from the checkout:

    python -m pip install --no-deps --target .baseline mifsift==0.10.2
    python benchmarks/auto_0103.py --baseline .baseline --candidate src \
        --data .benchmark-data --download --jobs 4 --repeats 2 --output results.json

The same interpreter and dependencies run both versions in fresh workers.
By default each run is sequential. --jobs lets different datasets overlap.
On each dataset the versions always run consecutively in alternating order.
Only the two mifsift packages are copied into isolated import roots.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import catboost
import numpy as np
import pandas as pd
import scipy
import sklearn
from discovery_0100 import SCORES, rss
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

VERSIONS = ("0.10.2", "0.10.3")
EFFORTS = ("light", "medium", "heavy")


def evaluate(path, n, effort, version):
    """Match auto_0101.evaluate, saving the new redundancy decisions as well."""
    import mifsift as ms

    if ms.__version__ != version:
        raise RuntimeError(f"Expected {version}, imported {ms.__version__} from {ms.__file__}")
    data = pd.read_csv(path, float_precision="round_trip")
    if "at" in data:
        data["at"] = pd.to_datetime(data["at"])
    y = data.pop("target").to_numpy(dtype=np.int8)
    early, future = data.iloc[:n], data.iloc[n:]
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always", ms.UnconfirmedSelectionWarning)
        start = perf_counter()
        selector = ms.auto_select(early, y[:n], effort=effort)
        train = selector.transform(early)
        test = selector.transform(future)
        seconds = perf_counter() - start
        peak = rss()
        pd.testing.assert_frame_equal(test.iloc[:128], selector.transform(future.iloc[:128]))
    if peak is None:
        raise RuntimeError("The benchmark requires process peak RSS via resource.getrusage")
    assert train.index.equals(early.index) and test.index.equals(future.index)
    assert train.columns.equals(test.columns)
    if len(train.columns):
        cats = [c for c in train if not pd.api.types.is_numeric_dtype(train[c])]
        model = catboost.CatBoostClassifier(**SCORES).fit(train, y[:n], cat_features=cats)
        pred = model.predict_proba(test, thread_count=2)[:, 1]
    else:
        pred = np.full(len(test), y[:n].mean())
    result = dict(
        ap=float(average_precision_score(y[n:], pred)),
        seconds=round(seconds, 5),
        peak_mib=peak,
        features=list(train),
        provisional=any(issubclass(w.category, ms.UnconfirmedSelectionWarning) for w in seen),
        decision=selector.audit_.iloc[0].decision,
        used_rows=selector.sample_["used_rows"],
    )
    if version == VERSIONS[1]:
        report = selector.redundancy_
        result["dropped"] = int(report["dropped"].sum()) if len(report) else 0
    return result


def snapshot(source, root):
    """Freeze the source tree so all repetitions see identical package code."""
    package = root / "mifsift"
    shutil.copytree(source / "mifsift", package, ignore=shutil.ignore_patterns("__pycache__"))
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode() + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def summarize(trials):
    """Average AP and median time/RSS across tasks after combining repetitions per task."""
    summary = {}
    for effort in EFFORTS:
        pairs = [row["methods"][effort] for row in trials]
        stats = summary[effort] = {}
        for version in VERSIONS:
            groups = [pair[version] for pair in pairs]
            stats[version] = dict(
                ap=mean(mean(r["ap"] for r in group) for group in groups),
                seconds=median(median(r["seconds"] for r in group) for group in groups),
                peak_mib=median(median(r["peak_mib"] for r in group) for group in groups),
            )
        delta = [
            mean(r["ap"] for r in pair[VERSIONS[1]]) - mean(r["ap"] for r in pair[VERSIONS[0]])
            for pair in pairs
        ]
        stats["wins"] = sum(d > 1e-12 for d in delta)
        stats["losses"] = sum(d < -1e-12 for d in delta)
        stats["ties"] = len(pairs) - stats["wins"] - stats["losses"]
        stats["dropped_total"] = sum(
            mean(r["dropped"] for r in pair[VERSIONS[1]]) for pair in pairs
        )
    return summary


def compare(root, i, row, repeats):
    """Run all efforts sequentially on one immutable CSV, alternating versions."""
    path = root / f"{i}.csv"
    for j, effort in enumerate(EFFORTS):
        pair = row["methods"][effort] = {version: [] for version in VERSIONS}
        for rep in range(repeats):
            order = VERSIONS[::-1] if (i + j + rep) % 2 else VERSIONS
            for version in order:
                raw = subprocess.check_output(
                    [sys.executable, __file__, "_worker", path, str(row["train"]), effort, version],
                    text=True,
                    env=dict(
                        os.environ,
                        PYTHONPATH=str(root / version),
                        PYTHONHASHSEED="0",
                        LOKY_MAX_CPU_COUNT="2",
                    ),
                )
                r = json.loads(raw)
                pair[version].append(r)
                print(
                    row["dataset"],
                    row["seed"],
                    effort,
                    rep + 1,
                    version,
                    round(r["ap"], 6),
                    r["seconds"],
                    r["peak_mib"],
                    r.get("dropped", "-"),
                    flush=True,
                )
    return row


def run():
    from concurrent.futures import ThreadPoolExecutor

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=Path("src"))
    parser.add_argument("--data", type=Path, default=Path(".benchmark-data"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--jobs", type=int, default=1, help="Datasets to process concurrently")
    args = parser.parse_args()
    if args.repeats < 1 or args.jobs < 1:
        parser.error("--repeats and --jobs must be positive")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        sources = {
            version: snapshot(source, root / version)
            for version, source in zip(VERSIONS, (args.baseline, args.candidate))
        }
        sys.path.insert(0, str(root / VERSIONS[0]))
        from auto_0101 import datasets

        results = dict(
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
            repeats=args.repeats,
            jobs=args.jobs,
            trials=[],
        )
        jobs = []
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for i, (name, seed, x, y, n) in enumerate(datasets(args.data, args.download)):
                x.assign(target=y).to_csv(root / f"{i}.csv", index=False)
                row = dict(
                    dataset=name,
                    seed=seed,
                    train=n,
                    test=len(y) - n,
                    columns=x.shape[1],
                    positives=int(y[n:].sum()),
                    methods={},
                )
                jobs.append(pool.submit(compare, root, i, row, args.repeats))
            for job in jobs:
                results["trials"].append(job.result())
                results["summary"] = summarize(results["trials"])
                args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        if sys.argv[1:2] == ["_worker"]:
            result = evaluate(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5])
            print(json.dumps(result, allow_nan=False))
        else:
            run()
