"""Paired CPU kernels, queue and bounded-memory stress runs for 0.10.11.

    python benchmarks/performance_01011.py --baseline old/src --output speed.json \
        --table speed.csv

Source loading and imports are outside the clock. Data production is included
for stream and history tasks. RSS covers the entire worker including imports.
The stream is generated, not read from a remote store. No input files persist.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
from auto_0103 import snapshot
from discovery_0100 import rss
from threadpoolctl import threadpool_limits

OLD, NEW = "0.10.10", "0.10.11"
SMALL = ["marginal", "ordered", "forward", "formulas"]
SEED = 110413
RANKS = ["raw_roc_auc", "raw_ap", "raw_pr_auc", "ks"]
SHARED = ["mi", "hellinger"]
BINS = ["binned_" + k.removeprefix("raw_") for k in RANKS + ["cvm", "xi"]]


def _signature(scores):
    by_column = scores.set_index(["method", "feature"]).sort_index()
    return dict(
        order=[list(k) for k in by_column.index],
        scores=by_column.score.to_list(),
        ranks=by_column["rank"].to_list(),
        selection=by_column.selected.to_list(),
    )


def _kernel(ms, key, version):
    n, w = 62500, 64
    rng = np.random.default_rng(SEED)
    values = rng.standard_normal((n, w))
    y = (values[:, 17] * values[:, 27] + values[:, 55] ** 2 > 5).astype(np.int32)
    df = pd.DataFrame(values).add_prefix("x")
    if key == "ordered":
        # Repeated values, complete ties and missing values.
        df = pd.DataFrame(np.rint(values * 12)).add_prefix("x")
        df.iloc[::29, :] = np.nan
    if key == "formulas":
        args = {} if version == OLD else dict(pair_search="ordered")
        op = ms.FeatureGenerator(effort="heavy", top_k=12, **args)
        start = perf_counter()
        z = op.fit_transform(df, y)
        dt = perf_counter() - start
        result = dict(
            names=list(z), sha=hashlib.sha256(z.to_numpy(dtype="<f8").tobytes()).hexdigest()
        )
    else:
        methods = {
            "marginal": ["mi", "pearson", "anova", "hellinger", "raw_ap"],
            "ordered": RANKS,
            "forward": ["mrmr", "jmi", "cmim"],
        }[key]
        start = perf_counter()
        ranks = ms.select(df, y, method=methods, top_k=8, device="cpu")
        dt = perf_counter() - start
        result = _signature(ranks)
    return n, w, dt, result, {}


def _stream(ms, key, n):
    w = 128
    batch = 131072
    rng = np.random.default_rng(SEED)
    names = [f"x{i}" for i in range(w)]
    rows = 0
    positives = 0

    def chunks():
        nonlocal rows, positives
        for start in range(0, n, batch):
            size = min(batch, n - start)
            tile = rng.integers(0, 256, (size, w), dtype=np.uint8)
            flags = rng.random(size) < 0.005
            # One informative score with dilution and a noisy high tail.
            tile[flags, 0] = rng.integers(224, 256, int(flags.sum()), dtype=np.uint8)
            part = pd.DataFrame(tile, columns=names, copy=False)
            part["label"] = flags.astype(np.uint8)
            positives += int(flags.sum())
            rows += len(part)
            yield part

    methods = SHARED + (BINS if key == "stream8" else [])
    begin = perf_counter()
    report = ms.select_stream(
        chunks, "label", method=methods, discrete=True, device="cpu", top_k=1, batch_size=batch
    )
    dt = perf_counter() - begin
    assert rows == n == report.attrs["mifsift"]["n_rows"]
    assert report.attrs["mifsift"]["passes"] == 1
    winners = report.loc[report["rank"] == 1].set_index("method")
    if n >= 10_000_000:
        assert winners.feature.eq("x0").all()
    return (
        n,
        w,
        dt,
        _signature(report[report.method.isin(SHARED)]),
        dict(
            rows_read=rows,
            positives=positives,
            methods=len(methods),
            batch_size=batch,
            top=winners.feature.to_dict(),
            effects=winners.score.to_dict(),
        ),
    )


def _queue(ms, key, n):
    rng = np.random.default_rng(SEED)
    scores = np.round(rng.random(n), decimals=5)
    begin = perf_counter()
    output = ms.allocate_alerts(
        scores, max_alert_rate=0.01, threshold=0.5, return_mask=key == "mask"
    )
    dt = perf_counter() - begin
    mask = output if key == "mask" else output.alert
    assert mask.mean() <= 0.01
    return (
        n,
        1,
        dt,
        dict(sha=hashlib.sha256(mask.to_numpy().tobytes()).hexdigest()),
        dict(alerts=int(mask.sum())),
    )


def _history(ms, n):
    rng = np.random.default_rng(SEED)
    batch = 32767

    def chunks():
        for i in range(0, n, batch):
            ts = np.arange(i, min(n, i + batch)) // 2
            delay = rng.choice([0, 5, 120], size=len(ts), p=[0.97, 0.02, 0.01])
            yield pd.DataFrame(
                dict(
                    person=rng.integers(0, 50000, size=len(ts)),
                    amount=rng.lognormal(size=len(ts)),
                    time=pd.to_datetime(ts, unit="s", utc=True),
                    known=pd.to_datetime(ts + delay, unit="s", utc=True),
                )
            )

    op = ms.DecayFeatures("person", "time", "amount", available_at="known", half_lives=["1h", "1d"])
    begin = perf_counter()
    stream = chunks()
    rows = 0
    finite = 0
    op.fit_batches([])
    for frame in op.transform_batches(stream):
        rows += len(frame)
        finite += int(np.isfinite(frame.to_numpy()).sum())
    dt = perf_counter() - begin
    assert rows == n and finite >= 2 * n
    return n, 4, dt, dict(rows=rows, finite=finite), dict(outputs=8, batch_size=batch)


def _child():
    import mifsift as ms

    key, version, rows = sys.argv[2:]
    assert ms.__version__ == version
    rows = int(rows)
    with threadpool_limits(limits=2):
        if key in SMALL:
            info = _kernel(ms, key, version)
        elif key.startswith("stream"):
            info = _stream(ms, key, rows)
        elif key == "history":
            info = _history(ms, rows)
        else:
            assert key in ("mask", "full_queue")
            info = _queue(ms, key, rows)
    n, w, dt, signature, extra = info
    item = dict(
        key=key, version=version, n=n, width=w, seconds=round(dt, 6), peak_mib=rss(), **extra
    )
    assert item["peak_mib"] is not None
    print(json.dumps([item, signature], allow_nan=False))


def _compare(actual, old):
    if actual.keys() != old.keys():
        raise ValueError("Measured schemas differ")
    err = 0.0
    for field in old:
        if field == "scores":
            np.testing.assert_allclose(actual[field], old[field], atol=1e-12, rtol=1e-12)
            err = float(np.max(np.abs(np.subtract(actual[field], old[field]))))
        elif actual[field] != old[field]:
            raise ValueError(f"Different {field} in matched trials")
    return err


def _tasks(args):
    for index, key in enumerate(SMALL):
        for repeat in range(1, args.repeats + 1):
            order = (OLD, NEW) if (index + repeat) % 2 else (NEW, OLD)
            for version in order:
                yield key, version, 0, repeat
    for repeat in range(1, args.repeats + 1):
        for key in ("mask", "full_queue") if repeat % 2 else ("full_queue", "mask"):
            yield key, NEW, args.queue_rows, repeat
    for repeat in range(1, args.repeats + 1):
        yield "history", NEW, args.history_rows, repeat
        # A single large stream is particularly sensitive to unrelated host load.
        # Repeat it in fresh processes, alternating the order of the matched pair.
        for version in (OLD, NEW) if repeat % 2 else (NEW, OLD):
            yield "stream2", version, args.stream_rows, repeat
        yield "stream8", NEW, args.stream_rows, repeat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", type=Path, default=Path("src"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--stream-rows", type=int, default=100_000_000)
    parser.add_argument("--history-rows", type=int, default=1_000_000)
    parser.add_argument("--queue-rows", type=int, default=2_000_000)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--table", required=True, type=Path)
    args = parser.parse_args()
    if min(args.repeats, args.stream_rows, args.history_rows, args.queue_rows) < 1:
        parser.error("Use positive sample sizes and repetitions")
    trials = []
    checks = {}
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)

        def copies(dst):
            return {
                v: snapshot(path, dst / v)
                for v, path in [(OLD, args.baseline), (NEW, args.candidate)]
            }

        hashes = copies(root)
        for key, version, n, rep in _tasks(args):
            env = dict(
                os.environ,
                PYTHONHASHSEED="0",
                PYTHONPATH=str(root / version),
                OMP_NUM_THREADS="2",
                OPENBLAS_NUM_THREADS="1",
            )
            cmd = [sys.executable, __file__, "_worker", key, version, str(n)]
            row, signature = json.loads(subprocess.check_output(cmd, text=True, env=env))
            pair = {"stream8": "stream2", "full_queue": "mask"}.get(key, key)
            ref = checks.setdefault(pair, signature)
            row.update(repeat=rep, max_abs_error=_compare(signature, ref))
            print(key, version, rep, row["seconds"], row["peak_mib"], flush=True)
            trials.append(row)
        assert hashes == copies(root / "end")
    summary = []
    for group in dict.fromkeys((r["key"], r["version"]) for r in trials):
        parts = [r for r in trials if (r["key"], r["version"]) == group]
        a = parts[0]
        summary.append(
            dict(
                case=group[0],
                version=group[1],
                rows=a["n"],
                width=a["width"],
                repeats=len(parts),
                seconds=median([p["seconds"] for p in parts]),
                peak_mib=median([p["peak_mib"] for p in parts]),
                max_abs_error=max(p["max_abs_error"] for p in parts),
            )
        )
    result = dict(
        source_sha256=hashes,
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        python=platform.python_version(),
        platform=platform.system(),
        machine=platform.machine(),
        numpy=np.__version__,
        pandas=pd.__version__,
        seed=SEED,
        summary=summary,
        runs=trials,
        exposure="Synthetic engineering measurements. One serial worker, data generation included for streams.",
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with args.table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        _child()
    else:
        main()
