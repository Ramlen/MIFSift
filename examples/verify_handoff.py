"""Send this script and a synthetic fixture between two installations of MIFSift.

Use "write NEW_DIR" on the producer and "check COPIED_DIR" on the consumer.
Run both checks with an installed wheel. Only load trusted local files.
"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

import mifsift as ms

# Restart within a group of simultaneous decisions, with late updates still in flight.
POSITION = 2311


def example():
    i = np.arange(4096, dtype=np.int64)
    stamp = pd.Timestamp("2025-11-02T03:00:00Z") + pd.to_timedelta(i // 4, unit="min")
    stamp = stamp.tz_convert("America/New_York")
    data = pd.DataFrame(
        {
            "id": np.uint64(2**64 - 17) + (i % 16).astype(np.uint64),
            "tag": np.take(["a", "рынок", "店"], i % 3),
            "at": stamp,
            "event": stamp - pd.to_timedelta(i % 7, unit="min"),
            "known": stamp + pd.to_timedelta(i % 61, unit="min"),
            "limit": (i * 13 % 97 - 50) / 8,
            "quota": (i * 119 % 179 - 90) / 16,
            "amount": (i * 43 % 251 - 70) / 8,
            "balance": (i * 113 % 149 - 100) / 32,
        }
    )
    data.loc[::13, "known"] = pd.NaT
    data.loc[::53, "quota"] = np.nan
    data.loc[::37, "amount"] = np.nan
    return data


def history():
    return ms.DecayFeatures(
        ["id", "tag"],
        "event",
        ["amount", "balance"],
        decision_time="at",
        available_at="known",
        half_lives=["15min", "4h"],
        statistics=["mass", "sum", "std", "mean", "effective_n"],
    )


def versions():
    return dict(
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        mifsift=ms.__version__,
    )


def reference(folder):
    frame = example()
    train, future = frame.iloc[:POSITION], frame.iloc[POSITION:]
    # The two current inputs are immediately available. Only the history sees late amounts.
    inputs = ["limit", "quota"]
    formulas = ms.FeatureGenerator(operations=["xor", "both", "relative_gap", "log_ratio"]).fit(
        train[inputs]
    )
    expected = formulas.transform(future[inputs])
    profiles = history().fit_transform(frame).iloc[POSITION:]
    folder.mkdir()
    formulas.export_plan(folder / "plan.json")
    history().fit(train).save_checkpoint(folder / "profiles.jsonl", position=POSITION)
    np.savez(
        folder / "expected.npz",
        formulas=expected.to_numpy(dtype=float),
        profiles=profiles.to_numpy(dtype=float),
    )
    record = dict(producer=versions(), formulas=list(expected), profiles=list(profiles))
    (folder / "manifest.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Wrote", folder, record["producer"])


def check(folder):
    future = example().iloc[POSITION:]
    plan = ms.FeaturePlan.load(folder / "plan.json")
    op = history().load_checkpoint(folder / "profiles.jsonl", position=POSITION)
    batches = [future.iloc[i : i + 113] for i in range(0, len(future), 113)]
    formulas = pd.concat(plan.transform_batches(future[plan.required_features_], batch_size=113))
    profiles = pd.concat(op.partial_fit_transform(part) for part in batches)
    record = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    print("Producer", record["producer"], "consumer", versions())
    with np.load(folder / "expected.npz", allow_pickle=False) as expected:
        for name, result in [("formulas", formulas), ("profiles", profiles)]:
            if list(result) != record[name] or not result.index.equals(future.index):
                raise ValueError(f"{name} column or row order differs")
            values = result.to_numpy(dtype=float)
            np.testing.assert_allclose(
                values, expected[name], equal_nan=True, atol=1e-12, rtol=1e-12
            )
            exact = np.array_equal(values, expected[name], equal_nan=True)
            print(name, values.shape, "OK, exact:", exact)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["write", "check"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    (reference if args.action == "write" else check)(args.folder)
