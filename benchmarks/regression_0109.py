"""Reproduce the exposed five-dataset benchmark in paired, fresh CPU processes.

    python benchmarks/regression_0109.py --baseline old/src --csv canonical-csv \
        --output regression_0109.json --table comparison.csv

The worker, measurement boundaries and paired resampling are those of 0.10.8.
"""

import argparse
import csv
import json
import platform
import tempfile
from contextlib import contextmanager
from pathlib import Path

import auto_0106 as protocol
import regression_0108 as previous

BASELINE, CANDIDATE = VERSIONS = ("0.10.8", "0.10.9")
PRIOR = json.loads(Path(__file__).with_name("regression_0108.json").read_text())


def arguments(data, doc):
    parser = argparse.ArgumentParser(description=doc)
    parser.add_argument("--candidate", default=Path("src"), type=Path)
    for name in ("baseline", data, "output", "table"):
        parser.add_argument("--" + name, required=True, type=Path)
    return parser.parse_args()


@contextmanager
def snapshots(args):
    """Keep immutable source copies and reject a run across a source edit."""

    def freeze(root):
        return {
            v: protocol.snapshot(src, root / v)
            for v, src in zip(VERSIONS, (args.baseline, args.candidate), strict=True)
        }

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        digests = freeze(root)
        if digests[BASELINE] != PRIOR["source_sha256"][BASELINE]:
            raise ValueError(f"Expected the exact {BASELINE} source snapshot")
        yield (
            root,
            dict(
                source_sha256=digests,
                python=platform.python_version(),
                platform=platform.system(),
                architecture=platform.machine(),
                catboost=protocol.catboost.__version__,
                pandas=protocol.pd.__version__,
                sklearn=protocol.sklearn.__version__,
                numpy=protocol.np.__version__,
                scipy=protocol.scipy.__version__,
                repeats=PRIOR["repeats"],
                jobs=1,
                trials=[],
            ),
        )
        if digests != freeze(root / "end"):
            raise RuntimeError("Package sources changed during the benchmark")


def write(args, results, records):
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    with args.table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def inputs(folder):
    for row in PRIOR["trials"]:
        path = folder / f"{row['dataset']}-{row['seed']}.csv"
        if previous.digest(path) != row["csv_sha256"]:
            raise ValueError(f"Different input for {row['dataset']}")
        yield path, row


def main():
    args = arguments("csv", __doc__)
    if protocol.SCORES != PRIOR["model"]:
        raise ValueError("The evaluation model differs from 0.10.8")
    # Configure the historical scripts' worker ordering and report column names.
    protocol.VERSIONS = VERSIONS
    previous.BASELINE, previous.CANDIDATE = VERSIONS
    with snapshots(args) as (root, results):
        results.update(
            exposure="Development. Identical five datasets and splits as regression_0108.",
            model=protocol.SCORES,
        )
        for i, (path, row) in enumerate(inputs(args.csv)):
            trial = protocol.compare(root, path, i, {**row, "methods": {}}, results["repeats"])
            if previous.digest(path) != row["csv_sha256"]:
                raise RuntimeError(f"Changed input for {row['dataset']}")
            results["trials"].append(trial)

    trials = results["trials"]
    records = list(previous.comparison(trials))
    by_name = {r["dataset"]: r["methods"] for r in trials}
    for record in records:
        for version in VERSIONS:
            runs = by_name[record["dataset"]][record["effort"]][version]
            record[f"confirmed_{version}"] = all(r["decision"] == "confirmed" for r in runs)
    results.update(
        summary=protocol.summarize(trials),
        paired_changes=previous.paired_changes(records),
        matching_sets=sum(r["same_set"] for r in records),
        matching_orders=sum(r["same_order"] for r in records),
    )
    write(args, results, records)


if __name__ == "__main__":
    main()
