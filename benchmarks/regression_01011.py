"""Replay default AP selection on the five previously exposed 0.10.10 tasks.

    python benchmarks/regression_01011.py --baseline old/src --csv canonical-csv \
        --output benchmarks/regression_01011.json --table comparison.csv

The historical worker alternates version order, measures selection and both
transforms, samples peak process RSS, then fits the external evaluation model.
"""

import json
from pathlib import Path

import regression_0109 as replay
from regression_0109 import previous, protocol

VERSIONS = ("0.10.10", "0.10.11")
PRIOR = json.loads(Path(__file__).with_name("regression_01010.json").read_text())


def configure():
    """Set the historical harness's release identifiers in this CLI process."""
    if protocol.SCORES != PRIOR["model"]:
        raise ValueError("The evaluation model differs from 0.10.10")
    replay.PRIOR = PRIOR
    replay.BASELINE, replay.CANDIDATE = replay.VERSIONS = VERSIONS
    protocol.VERSIONS = VERSIONS
    previous.BASELINE, previous.CANDIDATE = VERSIONS


def main():
    args = replay.arguments("csv", __doc__)
    configure()
    cases = list(replay.inputs(args.csv))
    with replay.snapshots(args) as (root, results):
        trials = results["trials"]
        for i, (path, row) in enumerate(cases):
            trial = protocol.compare(root, path, i, {**row, "methods": {}}, results["repeats"])
            if previous.digest(path) != row["csv_sha256"]:
                raise RuntimeError(f"Changed input for {row['dataset']}")
            trials.append(trial)

    records = list(previous.comparison(trials))
    methods = {row["dataset"]: row["methods"] for row in trials}
    for record in records:
        pair = methods[record["dataset"]][record["effort"]]
        for version, runs in pair.items():
            record[f"confirmed_{version}"] = all(r["decision"] == "confirmed" for r in runs)
    results.update(
        exposure="Development. Identical five datasets and splits as regression_01010.",
        model=protocol.SCORES,
        summary=protocol.summarize(trials),
        paired_changes=previous.paired_changes(records),
        matching_sets=sum(r["same_set"] for r in records),
        matching_orders=sum(r["same_order"] for r in records),
    )
    replay.write(args, results, records)


if __name__ == "__main__":
    main()
