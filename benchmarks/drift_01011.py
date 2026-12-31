"""Independent calibration and future blocks under four counterfactual drifts.

    PYTHONPATH=src python benchmarks/drift_01011.py --baseline old/src \
        --output drift.json --table drift.csv

Identical raw inputs, loss schedules and external models across selectors.
All prices are illustrative. No alert limit is assumed to imply an FPR limit.
A provisional set is evaluated in shadow mode and explicitly tagged as such.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import warnings
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from auto_0103 import snapshot
from cohorts_01011 import PLAN, PROTOCOL, digest
from discovery_0100 import rss
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

DRIFT = PLAN["drift_protocol"]
OLD, NEW = PLAN["baseline"], PLAN["edition"]
FIT, CAL, BLOCK = [DRIFT[k] for k in ("fit", "cal", "block")]
START = FIT + CAL
LIMITS = dict(max_fpr=DRIFT["max_fpr"], max_alert_rate=DRIFT["max_alert_rate"])
RATES = dict(fp_cost=4.0, review_cost=2.0)
PRICE_CAP = 0.12
COSTS = {
    "remote": 0.8,
    "amount": 0.01,
    "device": 0.02,
    "channel": 0.01,
    **{f"x{i}": 0.01 for i in range(12)},
}
BRANCHES = {"previous": OLD, "default": NEW, "priced": NEW, "periods": NEW}
METRICS = ["ap", "fpr", "recall", "monetary_recall", "alert_rate", "cost_per_1000"]
SCHEDULE = np.arange(1, DRIFT["blocks"] + 1) / DRIFT["blocks"]


def _population(seed, scenario):
    """Generate X|Y. Common random numbers align scenarios, never used for training."""
    n = DRIFT["n"]
    rng = np.random.default_rng(seed)
    t = np.r_[np.zeros(START), np.repeat(SCHEDULE, BLOCK)]
    rate = 0.012 * (1 + 2.5 * t) if scenario == "prior_shift" else np.full(n, 0.012)
    y = (rng.random(n) < rate).astype(int)
    z = rng.standard_normal((n, 16))
    amount = np.exp(4.5 + 0.7 * rng.standard_normal(n))
    weak = 1 - 0.6 * t if scenario == "weaker_signal" else np.ones(n)
    offset = t if scenario == "score_shift" else np.zeros(n)
    effect = y * weak
    # More exposure in the device subpopulation. The charge itself is never a feature.
    impactful = (amount > 100).astype(float)
    inputs = pd.DataFrame(
        dict(
            remote=z[:, 0] + 2.0 * effect + 1.30 * offset,
            amount=z[:, 1] + 1.8 * effect + 0.65 * offset,
            device=z[:, 2] + effect * (0.65 + 1.7 * impactful) + 0.4 * offset,
            channel=z[:, 3] + 0.85 * effect + 0.35 * offset,
            **{f"x{i}": z[:, i + 4] for i in range(12)},
        )
    )
    return inputs, y, amount


def _price(names):
    return round(
        sum(COSTS[k] for k in names) + (0.04 if set(names) & {"device", "channel"} else 0.0), 8
    )


def _selection(seed, branch):
    import mifsift as ms

    assert ms.__version__ == BRANCHES[branch]
    x, y, a = _population(seed, "stationary")
    data = x.iloc[:FIT].copy()
    policy = None
    if branch in ("priced", "periods"):
        data["loss"] = a[:FIT]
        policy = ms.OperatingPolicy(
            **LIMITS,
            **RATES,
            objective="cost",
            fn_cost="loss",
            feature_costs=COSTS,
            feature_resources={"device": "shared", "channel": "shared"},
            resource_costs={"shared": 0.04},
            max_feature_cost=PRICE_CAP,
            validation_periods=3 if branch == "periods" else 1,
            min_pass_fraction=2 / 3 if branch == "periods" else 1.0,
            protect_ap=False,
        )
    with warnings.catch_warnings(record=True), threadpool_limits(limits=2):
        start = perf_counter()
        op = ms.auto_select(
            data, y[:FIT], schema={"mode": "table"}, effort="light", generation="off", policy=policy
        )
        dt = perf_counter() - start
        peak = rss()
        names = op.selected_features_
    price = _price(names)
    assert "loss" not in names and set(names) <= set(COSTS)
    if policy is not None:
        assert price == op.feature_cost_ and price <= PRICE_CAP
    return dict(
        seed=seed,
        branch=branch,
        version=ms.__version__,
        fields=names,
        feature_cost=price,
        internal=op.audit_.decision.item(),
        reason=op.audit_.reason.item(),
        fit_time=dt,
        peak_mib=peak,
    )


def _train(data, meta):
    import mifsift as ms

    x, y, a = data
    cols = meta["fields"]
    cal = slice(FIT, START)
    if cols:
        model = HistGradientBoostingClassifier(
            max_iter=70,
            max_leaf_nodes=9,
            learning_rate=0.1,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42,
        )
        model.fit(x[cols].iloc[:FIT], y[:FIT])

        def predict(df):
            return model.predict_proba(df[cols])[:, 1]
    else:

        def predict(df):
            return np.full(len(df), y[:FIT].mean())

    scores = predict(x.iloc[cal])
    row = ms.optimize_cutoff(
        y[cal],
        scores,
        **LIMITS,
        **RATES,
        objective="cost",
        fn_cost=a[cal],
        feature_cost=meta["feature_cost"],
    ).iloc[0]
    assert row.feasible
    meta.update(
        threshold=float(row.threshold) if np.isfinite(row.threshold) else None,
        calibration_fpr=float(row.fpr),
        calibration_alert_rate=float(row.alert_rate),
    )
    return predict, row.threshold


def _record(meta, scenario, predict, threshold, cohort):
    import mifsift as ms

    x, y, amount = cohort
    cols = meta["fields"]
    full = predict(x.iloc[START:])
    for block in range(DRIFT["blocks"]):
        take = slice(START + block * BLOCK, START + (block + 1) * BLOCK)
        scores = full[block * BLOCK : (block + 1) * BLOCK]
        labels, loss = y[take], amount[take]
        ap = average_precision_score(labels, scores)
        mask = ms.allocate_alerts(
            scores, threshold=threshold, max_alert_rate=LIMITS["max_alert_rate"], return_mask=True
        ).to_numpy()
        original = scores >= threshold
        assert np.all(~mask | original) and mask.mean() <= LIMITS["max_alert_rate"]
        for strategy, selected in [("fixed", original), ("capped", mask)]:
            # Price identical decisions from a binary mask, with the same exposure and prices.
            row = ms.decision_cost(
                labels, selected, 0.5, **RATES, fn_cost=loss, feature_cost=meta["feature_cost"]
            ).iloc[0]
            assert row.status == "ok"
            yield dict(
                seed=meta["seed"],
                branch=meta["branch"],
                scenario=scenario,
                block=block + 1,
                strategy=strategy,
                n=BLOCK,
                positive=int(labels.sum()),
                n_features=len(cols),
                ap=float(ap),
                fpr=float(row.fpr),
                recall=float(row.recall),
                monetary_recall=float(row.monetary_recall),
                alerts=int(row.alerts),
                cost_per_1000=float(row.mean_cost * 1000),
                alert_rate=float(row.alert_rate),
                fpr_breach=bool(row.fpr > LIMITS["max_fpr"]),
                overflow=bool(row.alert_rate > LIMITS["max_alert_rate"]),
            )


def _paired(table):
    # Independent seeds are resampling units. Never treat rows within a path as replicates.
    rng = np.random.default_rng(PLAN["seed"])
    k = len(DRIFT["seeds"])
    draw = rng.integers(k, size=(9999, k))
    output = []
    for scenario in DRIFT["scenarios"]:
        end = table[(table.block == DRIFT["blocks"]) & (table.scenario == scenario)]

        def matrix(branch, strategy, end=end):
            subset = end[(end.branch == branch) & (end.strategy == strategy)].sort_values("seed")
            assert subset.seed.tolist() == sorted(DRIFT["seeds"])
            return subset[METRICS].to_numpy()

        for branch, other, strategy, control in [
            ("default", "previous", "fixed", "fixed"),
            ("periods", "default", "fixed", "fixed"),
            ("periods", "priced", "fixed", "fixed"),
            ("periods", "periods", "capped", "fixed"),
        ]:
            change = matrix(branch, strategy) - matrix(other, control)
            lo, hi = np.quantile(change[draw].mean(axis=1), [0.025, 0.975], axis=0)
            output.append(
                dict(
                    scenario=scenario,
                    block=DRIFT["blocks"],
                    candidate=[branch, strategy],
                    reference=[other, control],
                    delta=dict(zip(METRICS, change.mean(axis=0))),
                    low=dict(zip(METRICS, lo)),
                    high=dict(zip(METRICS, hi)),
                )
            )
    return output


def main():
    import mifsift as ms

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    assert ms.__version__ == NEW
    sources = {OLD: args.baseline, NEW: Path(ms.__file__).resolve().parents[1]}
    records = []
    selection = []
    with tempfile.TemporaryDirectory() as work, threadpool_limits(limits=2):
        root = Path(work)

        def copies(path):
            return {key: snapshot(src, path / key) for key, src in sources.items()}

        hashes = copies(root)
        for i, seed in enumerate(DRIFT["seeds"]):
            cohorts = {scenario: _population(seed, scenario) for scenario in DRIFT["scenarios"]}
            for scenario in cohorts:
                for block, base in zip(cohorts[scenario], cohorts["stationary"]):
                    np.testing.assert_array_equal(block[:START], base[:START])
            for branch in list(BRANCHES)[:: (-1 if i % 2 else 1)]:
                env = dict(
                    os.environ,
                    PYTHONPATH=str(root / BRANCHES[branch]),
                    PYTHONHASHSEED="0",
                    OPENBLAS_NUM_THREADS="1",
                    OMP_NUM_THREADS="2",
                )
                cmd = [sys.executable, __file__, "_worker", str(seed), branch]
                item = json.loads(subprocess.check_output(cmd, text=True, env=env))
                model, threshold = _train(cohorts["stationary"], item)
                selection.append(item)
                for scenario, cases in cohorts.items():
                    records.extend(_record(item, scenario, model, threshold, cases))
                print(
                    seed,
                    branch,
                    len(item["fields"]),
                    item["feature_cost"],
                    item["internal"],
                    flush=True,
                )
        assert hashes == copies(root / "end")
    frame = pd.DataFrame(records)
    assert (
        len(frame) == len(list(product(DRIFT["seeds"], BRANCHES, DRIFT["scenarios"], SCHEDULE))) * 2
    )
    summary = (
        frame.groupby(["scenario", "branch", "block", "strategy"])[
            [*METRICS, "fpr_breach", "overflow", "n_features"]
        ]
        .mean()
        .reset_index()
    )
    result = dict(
        source_sha256=hashes,
        protocol_sha256=digest(PROTOCOL),
        runner_sha256=digest(Path(__file__)),
        protocol=DRIFT,
        prices=COSTS,
        exposure="Synthetic prospective drift scenarios. All four branches evaluated even if unconfirmed.",
        selections=selection,
        summary=summary.to_dict("records"),
        paired=_paired(frame),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with args.table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        print(json.dumps(_selection(int(sys.argv[2]), sys.argv[3]), allow_nan=False))
    else:
        main()
