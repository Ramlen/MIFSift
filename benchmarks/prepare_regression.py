"""Recreate the five byte-checked CSV files shared by the 0.10.x comparisons.

    python benchmarks/prepare_regression.py --data public-raw --csv canonical-csv --download

By default use only existing public archives. The simulator runs locally. Output
must be a new directory. No model fitting or prior benchmark run is needed.
"""

import argparse
import json
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory


def prepare(folder, source, expected, write):
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        staged = []
        for record, case in zip(expected, islice(source, len(expected)), strict=True):
            name, seed, frame, y, split = case
            observed = (name, seed, len(y), split)
            reference = (
                record["dataset"],
                record["seed"],
                record["train"] + record["test"],
                record["train"],
            )
            if observed != reference:
                raise ValueError(f"Different split. Expected {reference}, got {observed}")
            path = Path(tmp) / f"{name}-{seed}.csv"
            digest = write(path, frame, y)
            if digest != record["csv_sha256"]:
                raise ValueError(
                    f"Different CSV bytes for {name}. Check the data and dependency versions "
                    "listed in docs/BENCHMARK_01011.md."
                )
            print(name, len(y), digest)
            staged.append(path)
        folder.mkdir()
        for path in staged:
            path.rename(folder / path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Local public archive directory")
    parser.add_argument("--csv", type=Path, required=True, help="New directory for the CSV files")
    parser.add_argument("--download", action="store_true", help="Download missing public archives")
    args = parser.parse_args()
    from auto_0101 import datasets
    from auto_0104 import prepare_csv

    protocol = Path(__file__).with_name("regression_01010.json")
    expected = json.loads(protocol.read_text(encoding="utf-8"))["trials"]
    prepare(args.csv, datasets(args.data, args.download), expected, prepare_csv)


if __name__ == "__main__":
    main()
