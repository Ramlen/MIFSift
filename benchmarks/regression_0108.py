"""Replay the five exposed 0.10.7 tasks in separate, paired CPU processes.

    python benchmarks/regression_0108.py --baseline old/src --candidate src \
        --csv canonical-csv --output regression_0108.json --table comparison.csv

The CSV inputs are the canonical <dataset>-0.csv files from auto_0106.
Both Python packages are snapshotted before timing, and input hashes, baseline
and model are checked against the previous release. The target is unavailable
to the selector on the external test block. Each task is one resampling unit.
"""

import argparse
import csv
import hashlib
import json
import platform
import tempfile
from pathlib import Path
from statistics import mean

import auto_0106 as protocol
import numpy as np

BASELINE, CANDIDATE = "0.10.7", "0.10.8"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def comparison(trials):
    """Match repeats by task and effort. Report changed selections even on equal AP."""
    for row in trials:
        for effort, pair in row["methods"].items():
            record = dict(
                dataset=row["dataset"],
                effort=effort,
                train=row["train"],
                audit=row["test"],
                positives=row["positives"],
            )
            for version in (BASELINE, CANDIDATE):
                runs = pair[version]
                for key in ("ap", "seconds", "peak_mib"):
                    record[f"{key}_{version}"] = mean(run[key] for run in runs)
                record[f"features_{version}"] = mean(len(run["features"]) for run in runs)
            selections = [r["features"] for runs in pair.values() for r in runs]
            record["same_set"] = all(set(s) == set(selections[0]) for s in selections)
            record["same_order"] = all(s == selections[0] for s in selections)
            yield record


def paired_changes(records):
    """Resample all three efforts together within each dataset, as in 0.10.7."""
    # Preserve the protocol's input order for exactly reproducible draws.
    datasets = list(dict.fromkeys(row["dataset"] for row in records))
    idx = np.random.default_rng(42).integers(len(datasets), size=(9999, len(datasets)))
    changes = {"seed": 42, "draws": len(idx), "unit": "dataset"}
    for key in ("ap", "features", "seconds", "peak_mib"):
        relative = key in ("seconds", "peak_mib")
        delta = []
        for name in datasets:
            rows = [row for row in records if row["dataset"] == name]
            values = []
            for row in rows:
                old, new = row[f"{key}_{BASELINE}"], row[f"{key}_{CANDIDATE}"]
                values.append(100 * (new / old - 1) if relative else new - old)
            delta.append(mean(values))
        sample = np.asarray(delta)[idx].mean(axis=1)
        changes[key] = dict(
            unit="percent" if relative else "absolute",
            mean=mean(delta),
            quantiles_025_975=np.quantile(sample, [0.025, 0.975]).tolist(),
        )
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "csv", "output", "table"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    prior = json.loads(Path(__file__).with_name("regression_0107.json").read_text())
    if protocol.SCORES != prior["model"]:
        raise ValueError("The evaluation model differs from 0.10.7")
    cases = prior["trials"]
    paths = [args.csv / f"{row['dataset']}-{row['seed']}.csv" for row in cases]
    for path, row in zip(paths, cases, strict=True):
        if digest(path) != row["csv_sha256"]:
            raise ValueError(f"Different input for {row['dataset']}")

    protocol.VERSIONS = (BASELINE, CANDIDATE)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        sources = {
            BASELINE: protocol.snapshot(args.baseline, root / BASELINE),
            CANDIDATE: protocol.snapshot(args.candidate, root / CANDIDATE),
        }
        if sources[BASELINE] != prior["source_sha256"][BASELINE]:
            raise ValueError("Baseline differs from the 0.10.7 source snapshot")
        results = dict(
            exposure="development: same five CSV files and splits as regression_0107",
            source_sha256=sources,
            python=platform.python_version(),
            platform=platform.system(),
            architecture=platform.machine(),
            catboost=protocol.catboost.__version__,
            pandas=protocol.pd.__version__,
            sklearn=protocol.sklearn.__version__,
            numpy=np.__version__,
            scipy=protocol.scipy.__version__,
            model=protocol.SCORES,
            repeats=prior["repeats"],
            jobs=1,
            trials=[],
        )
        for i, (path, row) in enumerate(zip(paths, cases, strict=True)):
            trial = protocol.compare(root, path, i, {**row, "methods": {}}, prior["repeats"])
            results["trials"].append(trial)

    trials = results["trials"]
    records = list(comparison(trials))
    results["summary"] = protocol.summarize(trials)
    results["paired_changes"] = paired_changes(records)
    results["matching_sets"] = sum(r["same_set"] for r in records)
    results["matching_orders"] = sum(r["same_order"] for r in records)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    with args.table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
