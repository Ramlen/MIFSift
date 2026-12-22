"""Repeat only the external CatBoost fit for material changes in all series.

Point --output to a completed run of auto_0106.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from auto_0106 import SCORES, SERIES, VERSIONS, datasets, prepare_csv, snapshot, worker
from redundancy_0105_sensitivity import SEEDS, rescore
from threadpoolctl import threadpool_limits


def chosen(row):
    """Pool equal ordered pairs on one dataset, preserving all effort labels."""
    groups = {}
    for effort, pair in row["methods"].items():
        old, new = (pair[v][0] for v in VERSIONS)
        if abs(old["ap"] - new["ap"]) >= 0.004:
            key = tuple(old["features"]), tuple(new["features"])
            groups.setdefault(key, []).append(effort)
    return list(groups.values())


def evaluate(root, path, row, efforts):
    mode = efforts[0]
    result = dict(dataset=row["dataset"], seed=row["seed"], efforts=efforts)
    for version in VERSIONS:
        observed = worker(root, version, path, row["train"], mode, __file__)
        for effort in efforts:
            expected = row["methods"][effort][version][0]
            if (
                observed["features"] != expected["features"]
                or abs(observed["ap"][0] - expected["ap"]) > 1e-12
            ):
                raise ValueError(f"{path.name} {effort} {version} did not reproduce seed 42")
        result[version] = observed["ap"]
    return result


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=Path("src"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path(".benchmark-data"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        sources = {
            v: snapshot(source, root / v)
            for v, source in zip(VERSIONS, (args.baseline, args.candidate))
        }
        sys.path.insert(0, str(root / VERSIONS[0]))
        jobs = []
        for series in SERIES:
            data = json.loads((args.output / f"{series}.json").read_text())
            if sources != data["source_sha256"] or data["model"] != SCORES:
                raise ValueError(f"Re-run {series} with the current source and scoring model")
            cases = {(row["dataset"], row["seed"]): row for row in data["trials"]}
            for name, seed, x, y, _ in datasets(series, args.data, False):
                row = cases.pop((name, seed))
                groups = chosen(row)
                if not groups:
                    continue
                path = root / f"{name}-{seed}.csv"
                if row["csv_sha256"] != prepare_csv(path, x, y):
                    raise ValueError(f"Changed input for {path.name}")
                jobs.extend((root, path, row, group) for group in groups)
            if cases:
                raise ValueError(f"Missing datasets for {series}")
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            trials = list(pool.map(lambda job: evaluate(*job), jobs))
        result = dict(random_seed=list(SEEDS), source_sha256=sources, trials=trials)
        (args.output / "redundancy_0106_sensitivity.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        if sys.argv[1:2] == ["_worker"]:
            print(json.dumps(rescore(sys.argv[2], int(sys.argv[3]), *sys.argv[4:])))
        else:
            run()
