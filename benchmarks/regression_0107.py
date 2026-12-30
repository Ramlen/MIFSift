"""Replay the four exposed open datasets and simulator of auto_0106 on immutable code snapshots."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import auto_0106 as protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["baseline", "candidate", "csv", "output"]:
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    previous = json.loads(Path(__file__).with_name("auto_0106.json").read_text())
    cases = previous["trials"][:5]
    protocol.VERSIONS = ("0.10.6", "0.10.7")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        sources = {
            v: protocol.snapshot(source, root / v)
            for v, source in zip(protocol.VERSIONS, [args.baseline, args.candidate])
        }
        results = dict(
            exposure="development: same splits as auto_0106",
            source_sha256=sources,
            model=previous["model"],
            repeats=2,
            trials=[],
        )
        for i, row in enumerate(cases):
            path = args.csv / (row["dataset"] + "-0.csv")
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row["csv_sha256"]
            row["methods"] = {}
            results["trials"].append(protocol.compare(root, path, i, row, 2))
            results["summary"] = protocol.summarize(results["trials"])
            args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
