"""Small, reproducible budget comparison. Run with PYTHONPATH=src from the repo root."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import expit
from threadpoolctl import threadpool_limits

import mifsift
from mifsift.cost_search import CostModel

SEEDS = (19, 29, 39)
N = 12_000
CUTS = (7200, 9600)
PROFILE = ("left", "right")
COSTS = {
    "premium": 5.0,
    "proxy": 0.5,
    "left": 0.75,
    "right": 0.75,
    **{f"noise{i}": 0.5 for i in range(4)},
}
POLICIES = {
    "separate": dict(
        resources={"left": "first", "right": "second"},
        resource_costs={"first": 2.5, "second": 2.5},
        max_cost=5,
    ),
    "shared": dict(
        resources=dict.fromkeys(PROFILE, "common"),
        resource_costs={"common": 2.5},
        max_cost=5,
    ),
    "relaxed": dict(
        resources=dict.fromkeys(PROFILE, "common"),
        resource_costs={"common": 2.5},
        max_cost=12,
    ),
}
SETTINGS = dict(
    method=["mi", "raw_ap"],
    final_model="boost",
    final_metric="ap",
    top_k=3,
    shortlist_size=len(COSTS),
    device="cpu",
    cv=2,
    chronological=True,
    time_windows=1,
    random_state=42,
    on_failure="reject",
)
MODEL = dict(iterations=24, depth=3, min_leaf=20, threads=2)
BUDGET = 16


def make_data(seed):
    rng = np.random.default_rng(seed)
    old, premium, left, right, error = rng.normal(size=(5, N))
    x = pd.DataFrame(
        dict(old=old, premium=premium, proxy=0.5 * premium + error, left=left, right=right)
    )
    for i in range(4):
        x[f"noise{i}"] = rng.normal(size=N)
    p = expit(-4.4 + 0.7 * old + 1.8 * premium + left + right)
    return x, rng.binomial(1, p)


def run(x, y, strategy, **prices):
    t0 = perf_counter()
    result = mifsift.recommend(
        x,
        y,
        conditional=["old"],
        strategy=strategy,
        split=np.split(np.arange(N), CUTS),
        config=mifsift.Config(**MODEL),
        **SETTINGS,
        **prices,
    )
    duration = perf_counter() - t0
    report = result.audit.iloc[0]
    return dict(
        strategy=strategy,
        selected=result.selected_features,
        base_ap=float(report.baseline),
        ap=float(report.score),
        delta_ap=float(report.gain),
        confirmed=bool(report.confirmed),
        subsets=int(report.n_subsets_evaluated),
        search_evaluations=None if not prices else int(report.search_evaluations),
        cost=None if not prices else float(report.cost),
        seconds=duration,
    )


def benchmark(seed):
    x, y = make_data(seed)
    unconstrained = run(x, y, "search")
    rows = []
    for name, policy in POLICIES.items():
        prices = CostModel(COSTS.keys(), conditional=["old"], costs=COSTS, **policy)
        for strategy in ("search", "stochastic", "pareto"):
            if strategy == "search":
                row = dict(unconstrained)
                row["cost"] = prices.cost(row["selected"])
            else:
                row = run(x, y, strategy, search_budget=BUDGET, costs=COSTS, **policy)
                assert row["cost"] == prices.cost(row["selected"])
                assert prices.feasible(row["selected"])
                assert row["search_evaluations"] <= BUDGET
            assert row["base_ap"] == unconstrained["base_ap"]
            rows.append(
                dict(
                    seed=seed,
                    policy=name,
                    feasible=prices.feasible(row["selected"]),
                    audit_positives=int(y[CUTS[-1] :].sum()),
                    **row,
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [row for seed in SEEDS for row in benchmark(seed)]
    summary = []
    for name in POLICIES:
        for strategy in ("search", "stochastic", "pareto"):
            group = [r for r in rows if r["strategy"] == strategy and r["policy"] == name]
            result = dict(
                policy=name,
                strategy=strategy,
                feasible=sum(r["feasible"] for r in group),
                **{
                    k: mean(r[k] for r in group)
                    for k in ("base_ap", "ap", "delta_ap", "cost", "seconds", "subsets")
                },
            )
            summary.append(result)
            print(result)
    args.output.write_text(
        json.dumps(
            dict(
                versions=dict(
                    python=platform.python_version(),
                    numpy=np.__version__,
                    scipy=scipy.__version__,
                    pandas=pd.__version__,
                    sklearn=sklearn.__version__,
                    mifsift=mifsift.__version__,
                ),
                seeds=SEEDS,
                n=N,
                split=CUTS,
                costs=COSTS,
                policies=POLICIES,
                settings=SETTINGS,
                model=MODEL,
                search_budget=BUDGET,
                rows=rows,
                summary=summary,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
