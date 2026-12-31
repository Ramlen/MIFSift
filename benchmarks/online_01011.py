"""One-pass state updates versus score-then-update at equal states.

    PYTHONPATH=src python benchmarks/online_01011.py --output online.json --table online.csv

Two arms in a single process, alternating call order by request. The latency
statistics exclude input creation, bank construction and equality checks.
They are local CPU times, not end-to-end network service percentiles.
"""

import argparse
import json
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
from auto_0103 import snapshot
from cohorts_01011 import digest
from threadpoolctl import threadpool_limits

import mifsift as ms

SEED = 114002
HISTORY = 250_000
REQUESTS = 256
WARM_UP = 16
CASES = {"immediate": 0, "waiting": 7 * 24 * 3600, "mixed": -1}
SIZES = (1, 128)


def _events(kind, size):
    rng = np.random.default_rng(SEED)
    end = HISTORY + (REQUESTS + WARM_UP) * size
    clock = pd.date_range("2020", periods=end, freq="s")
    ids = np.arange(end) % HISTORY
    delay = CASES[kind]
    if delay < 0:
        delay = np.where(ids % 2 == 0, rng.integers(0, 200_000, len(ids)), 0)
    return pd.DataFrame(
        dict(
            person=ids,
            clock=clock,
            available=clock + pd.to_timedelta(delay, unit="s"),
            amount=rng.normal(size=len(ids)),
        )
    )


def _bank(history):
    return ms.DecayFeatures(
        "person",
        "clock",
        "amount",
        available_at="available",
        half_lives=["1h", "1d"],
        statistics=["mass", "mean", "std", "zscore"],
    ).fit(history)


def _measure(op, rows, fused):
    start = perf_counter_ns()
    if fused:
        out = op.partial_fit_transform(rows)
    else:
        out = op.transform(rows)
        op.partial_fit(rows)
    return (perf_counter_ns() - start) / 1e6, out


def trial(kind, size):
    data = _events(kind, size)
    banks = [_bank(data.iloc[:HISTORY]) for _ in range(2)]
    initial = banks[0].state_summary_
    reference = banks[0].transform(data.iloc[HISTORY:])
    samples = []
    for i in range(REQUESTS + WARM_UP):
        interval = slice(HISTORY + size * i, HISTORY + size * (i + 1))
        rows = data.iloc[interval]
        for j in [i % 2, 1 - i % 2]:
            latency, out = _measure(banks[j], rows, j == 1)
            pd.testing.assert_frame_equal(
                out, reference.iloc[i * size : (i + 1) * size], check_exact=True
            )
            if i >= WARM_UP:
                samples.append(
                    dict(
                        scenario=kind,
                        size=size,
                        request=i - WARM_UP,
                        branch="one_pass" if j else "two_calls",
                        milliseconds=latency,
                        entities=initial["entities"],
                        pending=initial["pending"],
                    )
                )
        assert banks[0].state_summary_ == banks[1].state_summary_
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    src = Path(ms.__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as work, threadpool_limits(limits=1):
        before = snapshot(src, Path(work) / "before")
        table = pd.DataFrame(
            r for scenario in CASES for size in SIZES for r in trial(scenario, size)
        )
        assert before == snapshot(src, Path(work) / "after")
    table.to_csv(args.table, index=False)
    summary = (
        table.groupby(["scenario", "size", "entities", "pending", "branch"])
        .milliseconds.quantile([0.50, 0.95, 0.99])
        .unstack()
    )
    summary.columns = ["p50", "p95", "p99"]
    print(summary)
    report = dict(
        summary=summary.reset_index().to_dict("records"),
        seed=SEED,
        history=HISTORY,
        requests=REQUESTS,
        warmup=WARM_UP,
        version=ms.__version__,
        source_sha256=before,
        runner_sha256=digest(Path(__file__)),
        exposure="Engineering benchmark on synthetic events. Development probes used similar sizes.",
        unit="milliseconds per local request. Two calls = transform then partial_fit. One pass = partial_fit_transform.",
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
