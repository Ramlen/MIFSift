"""Replay fixed public-model decisions under artificial, informative label delay.

This is a post-hoc check of missing-outcome arithmetic, not fresh model validation.
Fits, features and thresholds use the existing public protocol. Costs follow APS
on that task. On the other three tasks they are explicitly illustrative.

    PYTHONPATH=src python benchmarks/shadow_01011.py --data local-uci \
        --output shadow.json --table shadow.csv
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from auto_0103 import snapshot
from cohorts_01011 import ARCHIVES, PLAN, PROTOCOL, digest, public
from discovery_0100 import rss
from evaluation_01011 import NEW, evaluate
from threadpoolctl import threadpool_limits

import mifsift as ms

SEED = 115021
DAYS = (2, 5, 10, 15, 22, 30)
EPOCH = pd.Timestamp("2026-01-01", tz="UTC")


def _mask(case, task, arm):
    row, scores = evaluate(case, task, arm, NEW)
    assert not row["fallback"]
    threshold = np.inf if row["threshold"] is None else row["threshold"]
    return scores >= threshold


def _compare(task, i, root):
    case = public(task, root)
    y = case.y[case.audit :]
    a, b = [_mask(case, task, k) for k in ("all", "light")]
    # The label generator can see truth. Neither model, the threshold selection
    # nor the queue decision has access to future outcomes or maturity times.
    rng = np.random.default_rng([SEED, i])
    delay = np.where(
        a,
        rng.integers(1, 5, len(y)),
        np.where(y, rng.integers(8, 30, len(y)), rng.integers(2, 13, len(y))),
    )
    arrival = EPOCH + pd.to_timedelta(delay, unit="D")
    if task == "aps":
        costs = dict(fn_cost=500.0, fp_cost=10.0, review_cost=0.0)
    else:
        costs = dict(fn_cost=50.0, fp_cost=1.0, review_cost=0.5)
    final = ms.compare_alerts(y, a, b, **costs).set_index("metric")
    previous = None
    for day in DAYS:
        ready = arrival < EPOCH + pd.Timedelta(days=day)
        table = ms.compare_alerts(
            y, a, b, available_at=arrival, cutoff=EPOCH + pd.Timedelta(days=day), **costs
        ).set_index("metric")
        assert table.known.eq(ready.sum()).all()
        observed = (
            ms.compare_alerts(y[ready], a[ready], b[ready], **costs).set_index("metric")
            if ready.any()
            else None
        )
        for metric, r in table.iterrows():
            truth = final.at[metric, "delta_lower"]
            delta = observed.at[metric, "delta_lower"] if observed is not None else np.nan
            assert r.delta_lower - 1e-10 <= truth <= r.delta_upper + 1e-10
            if previous is not None:
                assert r.delta_lower + 1e-10 >= previous.at[metric, "delta_lower"]
                assert r.delta_upper - 1e-10 <= previous.at[metric, "delta_upper"]
            # Subtracting two separate ranges can include impossible joint assignments.
            separate = r.candidate_upper - r.candidate_lower + r.baseline_upper - r.baseline_lower
            assert r.delta_upper - r.delta_lower <= separate + 1e-10
            # The known-only total is scaled to the original row count solely for
            # comparison with the full-cohort estimate. There is no MAR assumption.
            if metric == "total_cost" and ready.any():
                delta *= len(y) / ready.sum()
            yield dict(
                dataset=task,
                day=day,
                metric=metric,
                **r.to_dict(),
                separate_width=separate,
                known_only=float(delta) if np.isfinite(delta) else None,
                complete=truth,
            )
        previous = table
    assert previous["pending"].eq(0).all()


def _scale():
    """One million decisions. Only the audit call is timed."""
    rng = np.random.default_rng(SEED)
    n = 1_000_000
    time = EPOCH + pd.to_timedelta(rng.integers(1, 31, n), unit="D")
    a, b = rng.random((2, n)) < 0.02
    y = rng.integers(100, size=n) == 0
    loss = rng.lognormal(4, 1, n)
    start = perf_counter()
    report = ms.compare_alerts(
        y,
        a,
        b,
        available_at=time,
        cutoff=EPOCH + pd.Timedelta(days=20),
        fn_cost=loss,
        review_cost=1,
    )
    elapsed = perf_counter() - start
    assert report.pending.min() > 0 and report.delta_lower.le(report.delta_upper).all()
    return dict(rows=n, seconds=elapsed, peak_process_mib=rss(), pending=int(report.pending.iat[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    assert ms.__version__ == NEW
    with tempfile.TemporaryDirectory() as work, threadpool_limits(limits=2):
        root = Path(work)
        src = Path(ms.__file__).resolve().parents[1]
        before = snapshot(src, root / "before")
        scale = _scale()
        for i, task in enumerate(PLAN["public_cases"]):
            assert digest(args.data / f"{task}.zip") == ARCHIVES[task]
            rows.extend(_compare(task, i, args.data))
            print(task, len(rows), flush=True)
        assert before == snapshot(src, root / "after")
    pd.DataFrame(rows).to_csv(args.table, index=False)
    report = dict(
        version=NEW,
        source_sha256=before,
        seed=SEED,
        scale=scale,
        exposure="Reused public test rows with simulated outcome delays only",
        baseline="all",
        candidate="light",
        protocol_sha256=digest(PROTOCOL),
        runner_sha256=digest(Path(__file__)),
        evaluation_sha256=digest(Path(__file__).with_name("evaluation_01011.py")),
        results=rows,
    )
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
