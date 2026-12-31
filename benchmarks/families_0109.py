"""Replay the eight exposed 0.10.8 builder cases twice with the exact same worker.

    PYTHONPATH=src python benchmarks/families_0109.py --baseline old/src \
        --bike bike.zip --output families_0109.json --table builders.csv
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean

import families_0108 as worker
import numpy as np
from regression_0109 import BASELINE, CANDIDATE, VERSIONS, arguments, snapshots, write
from validation_0107 import paired

PRIOR = json.loads(Path(__file__).with_name("families_0108.json").read_text())


def input_hashes(bike):
    """Hash the original archive and all synthetic / digit inputs in row order."""
    digest = hashlib.sha256(bike.read_bytes()).hexdigest()
    if digest != PRIOR["bike_sha256"] or worker.SEED != PRIOR["seed"]:
        raise ValueError("Check Bike Sharing input and model seed")
    hashes = {"bike": digest}
    for case in ("digits", "sphere", "null"):
        x, y, splits, _ = worker.vectors(case)
        h = hashlib.sha256()
        for array in (np.stack(x.left), np.stack(x.right), y, *splits):
            h.update(array.tobytes())
        hashes[case] = h.hexdigest()
    return hashes


def run_worker(root, args, dataset, effort, version):
    env = dict(
        os.environ, PYTHONPATH=str(root / version), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    command = [
        sys.executable,
        worker.__file__,
        "--case",
        dataset,
        "--effort",
        effort,
        "--bike",
        args.bike,
    ]
    run = json.loads(subprocess.check_output(command, env=env, text=True).splitlines()[-1])
    if run["version"] != version or run["assisted"]:
        raise RuntimeError("Unexpected package version or manual replay")
    print(dataset, effort, version, run["ap"], len(run["features"]), run["seconds"], flush=True)
    return run


def compare(root, args, index, case, repeats):
    dataset, effort = case["dataset"], case["effort"]
    runs = {}
    for rep in range(repeats):
        for version in VERSIONS[::-1] if (index + rep) % 2 else VERSIONS:
            row = run_worker(root, args, dataset, effort, version)
            timings = {name: row.pop(name) for name in ("seconds", "peak_mib")}
            if not rep:
                runs[version] = dict(row, measurements=[])
            run = runs[version]
            if row != {k: v for k, v in run.items() if k != "measurements"}:
                raise RuntimeError(f"Unstable replay for {dataset} {effort} {version}")
            run["measurements"].append(timings)
    a, b = runs[BASELINE], runs[CANDIDATE]
    truth = a.pop("truth")
    if (
        truth != b.pop("truth")
        or a["sizes"] != b["sizes"]
        or a["sizes"] != case["runs"][BASELINE]["sizes"]
    ):
        raise RuntimeError(f"Different splits or targets for {dataset} {effort}")
    change = paired(
        np.asarray(truth),
        np.asarray(a.pop("scores")),
        np.asarray(b.pop("scores")),
        case["change"]["block"],
    )
    record = dict(dataset=dataset, effort=effort)
    for version in VERSIONS:
        run = runs[version]
        for field in ("seconds", "peak_mib"):
            run[field] = mean(r[field] for r in run["measurements"])
        for field in ("ap", "seconds", "peak_mib", "features", "assisted", "confirmed"):
            record[f"{field}_{version}"] = len(run[field]) if field == "features" else run[field]
    return dict(dataset=dataset, effort=effort, runs=runs, change=change), record


def main():
    args = arguments("bike", __doc__)
    records = []
    with snapshots(args) as (root, results):
        hashes = input_hashes(args.bike)
        results.update(
            exposure="Development. All eight cases and splits reused from families_0108.",
            seed=worker.SEED,
            bike_sha256=hashes["bike"],
            input_sha256=hashes,
        )
        for index, case in enumerate(PRIOR["trials"]):
            row, record = compare(root, args, index, case, results["repeats"])
            results["trials"].append(row)
            records.append(record)
        if input_hashes(args.bike) != hashes:
            raise RuntimeError("Inputs changed during the benchmark")
    write(args, results, records)


if __name__ == "__main__":
    main()
