"""Fresh, fixed two-segment experiment for operating point selection.

From the repo root, with the package installed:
    python benchmarks/tradeoff_01010.py --output benchmarks/tradeoff_01010.json
"""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import mifsift as ms

DESIGN = {
    "seed_start": 931544,
    "repeats": 24,
    "train": 24000,
    "calibration": 8000,
    "audit": 12000,
    "mix": [0.023, 0.020, 0.957],
    "rate": [0.4, 0.18, 0.001],
    "miss": [10, 500, 10],
    "prices": dict(fp_cost=1, review_cost=0.1),
    "limits": dict(max_fpr=0.02, min_recall=0.10),
    "model": dict(max_iter=40, max_leaf_nodes=5, early_stopping=False, random_state=21),
}


def sample(seed):
    d = DESIGN
    rng = np.random.default_rng(seed)
    n = d["train"] + d["calibration"] + d["audit"]
    g = rng.choice(3, n, p=d["mix"])
    x = pd.DataFrame(dict(frequent=(g == 0).astype(int), expensive=(g == 1).astype(int)))
    y = (rng.random(n) < np.take(d["rate"], g)).astype(int)
    return x, y, np.take(d["miss"], g)


def compare(seed):
    d = DESIGN
    x, y, loss = sample(seed)
    a = d["train"]
    b = a + d["calibration"]
    result = {}
    for objective in ("ap", "recall", "cost"):
        train = x.iloc[:a]
        policy = None
        if objective != "ap":
            policy = ms.OperatingPolicy(
                **d["limits"], **d["prices"], objective=objective, fn_cost="loss"
            )
            train = train.assign(loss=loss[:a])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
            op = ms.auto_select(train, y[:a], effort="light", generation="off", policy=policy)
        cols = op.selected_features_
        if cols:
            model = HistGradientBoostingClassifier(**d["model"]).fit(x[cols].iloc[:a], y[:a])
            score = model.predict_proba(x[cols].iloc[a:])[:, 1]
        else:
            score = np.full(len(y) - a, y[:a].mean())
        # Same external cost objective in each arm. Only selection changes.
        cutoff = ms.optimize_cutoff(
            y[a:b],
            score[: b - a],
            objective="cost",
            **d["limits"],
            **d["prices"],
            fn_cost=loss[a:b],
        ).iloc[0]
        audit = ms.decision_cost(
            y[b:], score[b - a :], cutoff.threshold, **d["prices"], fn_cost=loss[b:]
        ).iloc[0]
        result[objective] = dict(
            features=cols,
            confirmed=op.audit_.confirmed.item(),
            calibration=cutoff.status,
            feasible=bool(
                audit.fpr <= d["limits"]["max_fpr"] and audit.recall >= d["limits"]["min_recall"]
            ),
            **{k: float(audit[k]) for k in ("fpr", "recall", "monetary_recall", "mean_cost")},
        )
    return result


def summarize(rows):
    by_arm = {}
    metrics = ["fpr", "recall", "monetary_recall", "mean_cost", "feasible", "confirmed"]
    for arm in ("ap", "recall", "cost"):
        by_arm[arm] = {k: float(np.mean([r[arm][k] for r in rows])) for k in metrics}
    diff = np.array([r["cost"]["mean_cost"] - r["ap"]["mean_cost"] for r in rows])
    draws = np.random.default_rng(1168).choice(diff, (10000, len(diff))).mean(axis=1)
    return dict(
        means=by_arm,
        paired_cost_minus_ap=float(diff.mean()),
        percentile95=np.quantile(draws, [0.025, 0.975]).tolist(),
        cheaper=int((diff < 0).sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    path = parser.parse_args().output
    with threadpool_limits(1):
        rows = [compare(DESIGN["seed_start"] + i) for i in range(DESIGN["repeats"])]
    report = dict(
        design=DESIGN,
        objective="cost on separate calibration in all arms",
        exposure="New simulated cohorts after development. Designed tradeoff, no model tuning on these outcomes.",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        versions=dict(
            mifsift=ms.__version__,
            sklearn=sklearn.__version__,
            numpy=np.__version__,
            pandas=pd.__version__,
        ),
        summary=summarize(rows),
        runs=rows,
    )
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["summary"])


if __name__ == "__main__":
    main()
