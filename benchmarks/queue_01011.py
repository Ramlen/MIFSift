"""Paired, locked conditional FPR tests and a deliberate failure of the premise.

    PYTHONPATH=src python benchmarks/queue_01011.py --output queue.json --table queue.csv

One selection, downstream fit and calibration per independent seed. No label
or empirical future prevalence is supplied to allocate_alerts.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from auto_0103 import snapshot
from cohorts_01011 import digest
from drift_01011 import BLOCK, DRIFT, METRICS, RATES, START, _population, _selection, _train
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import mifsift as ms

SPEC = Path(__file__).with_name("protocol_queue_01011.json")
PLAN = json.loads(SPEC.read_text())
RULES = PLAN["rules"]
SCENARIOS = RULES["scenarios"]


def _beyond(seed):
    """Preserve the prefix. Generate a new, deliberately reversed future."""
    x, y, loss = _population(seed, "stationary")
    rng = np.random.default_rng([seed, 8127])
    future = len(x) - START
    y[START:] = rng.random(future) < 0.30
    impact = (loss[START:] > 100).astype(float)
    cols = ["remote", "amount", "device", "channel"]
    effects = np.column_stack(
        [np.full(future, 2.0), np.full(future, 1.8), 0.65 + 1.7 * impact, np.full(future, 0.85)]
    )
    x.loc[START:, cols] = (
        rng.normal(size=effects.shape) + [1.30, 0.65, 0.4, 0.35] - effects * y[START:, None]
    )
    return x, y, loss


def records(seed):
    meta = _selection(seed, "default")
    data = _population(seed, "stationary")
    predict, threshold = _train(data, meta)
    for scenario in SCENARIOS:
        x, y, loss = _beyond(seed) if scenario == "beyond_ceiling" else _population(seed, scenario)
        for frame, ref in zip((x, y, loss), data):
            np.testing.assert_array_equal(frame[:START], ref[:START])
        scores = predict(x.iloc[START:])
        for j in range(DRIFT["blocks"]):
            s = scores[j * BLOCK : (j + 1) * BLOCK]
            opts = dict(max_alert_rate=RULES["queue_rate"], threshold=threshold)
            queue = ms.allocate_alerts(s, return_mask=True, **opts).to_numpy()
            guard = ms.allocate_alerts(
                s, max_fpr=RULES["max_fpr"], max_prevalence=RULES["max_prevalence"], **opts
            )
            masks = dict(fixed=s >= threshold, queue=queue, guard=guard.alert.to_numpy())
            assert np.all(~masks["guard"] | queue) and np.all(~queue | masks["fixed"])
            # Only now inspect outcomes. The ceiling is never adjusted if exceeded.
            block = slice(START + j * BLOCK, START + (j + 1) * BLOCK)
            labels = y[block]
            ap = average_precision_score(labels, s)
            holds = labels.mean() <= RULES["max_prevalence"]
            for mode, picked in masks.items():
                out = ms.decision_cost(
                    labels,
                    picked,
                    0.5,
                    **RATES,
                    fn_cost=loss[block],
                    feature_cost=meta["feature_cost"],
                ).iloc[0]
                assert out.status == "ok"
                bound = guard.fpr_bound.iat[0] if mode == "guard" else np.nan
                if mode == "guard" and holds:
                    assert out.fpr <= bound <= RULES["max_fpr"]
                yield dict(
                    seed=seed,
                    scenario=scenario,
                    block=j + 1,
                    mode=mode,
                    n=BLOCK,
                    positive=int(labels.sum()),
                    ap=ap,
                    ceiling_holds=bool(holds),
                    threshold=meta["threshold"],
                    tp=int(out.tp),
                    fp=int(out.fp),
                    fpr=out.fpr,
                    fpr_bound=bound,
                    recall=out.recall,
                    monetary_recall=out.monetary_recall,
                    cost_per_1000=out.mean_cost * 1000,
                    alert_rate=out.alert_rate,
                    fpr_breach=bool(out.fpr > RULES["max_fpr"]),
                )


def _summary(table):
    measures = list(METRICS)
    grouped = table.groupby(["scenario", "block", "mode"], sort=True)
    stats = grouped[measures + ["fpr_breach", "ceiling_holds"]].mean().reset_index()
    rng = np.random.default_rng(42)
    seeds = PLAN["seeds"]
    draws = rng.integers(len(seeds), size=(9999, len(seeds)))
    paired = []
    for scenario in SCENARIOS:
        last = table[(table.scenario == scenario) & (table.block == DRIFT["blocks"])]
        modes = {
            k: rows.set_index("seed").loc[seeds, measures].to_numpy()
            for k, rows in last.groupby("mode")
        }
        changes = modes["guard"] - modes["queue"]
        lo, hi = np.quantile(changes[draws].mean(axis=1), [0.025, 0.975], axis=0)
        paired.append(
            dict(
                scenario=scenario,
                block=DRIFT["blocks"],
                contrast="guard - queue",
                delta=dict(zip(measures, changes.mean(axis=0))),
                low=dict(zip(measures, lo)),
                high=dict(zip(measures, hi)),
            )
        )
    return dict(summary=stats.to_dict("records"), paired=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert ms.__version__ == PLAN["edition"]
    src = Path(ms.__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as work, threadpool_limits(limits=2):
        before = snapshot(src, Path(work) / "before")
        table = pd.DataFrame(r for seed in PLAN["seeds"] for r in records(seed))
        assert before == snapshot(src, Path(work) / "after")
    table.to_csv(args.table, index=False)
    report = dict(
        **_summary(table),
        source_sha256=before,
        protocol_sha256=digest(SPEC),
        generator_sha256=digest(Path(__file__).with_name("drift_01011.py")),
        runner_sha256=digest(Path(__file__)),
        rows=len(table),
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        table.groupby(["scenario", "mode"])[["ceiling_holds", "fpr", "fpr_breach", "recall"]].mean()
    )


if __name__ == "__main__":
    main()
