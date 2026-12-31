"""Replay a delayed transaction stream, including a restart inside a timestamp.

    PYTHONPATH=src python benchmarks/serving_01011.py --output serving.json --table serving.csv

The protocol fixes the cohorts and model before observation. This example does
not save input rows, model predictions, history snapshots or entity identifiers.
"""

import argparse
import json
import tempfile
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from auto_0103 import snapshot
from cohorts_01011 import digest
from discovery_0100 import rss
from discovery_data import simulate
from evaluation_01011 import _bootstrap_ap
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import mifsift as ms

SPEC = Path(__file__).with_name("protocol_serving_01011.json")
PLAN = json.loads(SPEC.read_text(encoding="utf-8"))
ORIGIN = pd.Timestamp("2018-04-01", tz="UTC")
DAY = 86400


def _at(day):
    return ORIGIN + pd.Timedelta(days=day)


def _stream(arrays, cohort):
    ticks, client, _, cost, target, _ = arrays
    take = client % 10 == cohort
    rng = np.random.default_rng([PLAN["delay_seed"], cohort])
    delays = rng.choice(PLAN["amount_delays_hours"], size=take.sum(), p=PLAN["probabilities"])
    at = ORIGIN + pd.to_timedelta(ticks[take], unit="s")
    data = pd.DataFrame(
        dict(
            at=at,
            customer=client[take],
            amount=cost[take],
            published=at + pd.to_timedelta(delays, unit="h"),
        )
    )
    return data, target[take], ticks[take] // DAY


def _replay(events, fit, audit, folder):
    """Only time, identity, amounts and publication times enter the history."""
    builder = ms.DecayFeatures(
        "customer", "at", "amount", available_at="published", **PLAN["profiles"]
    )
    start = perf_counter()
    left = builder.fit_transform(events.iloc[:fit])
    future = events.iloc[fit:]
    frozen = builder.transform(future)
    elapsed = perf_counter() - start
    # Deliberately pause between two equal decision timestamps in the last period.
    ties = np.flatnonzero(events["at"].duplicated().to_numpy())
    split = int(ties[ties >= audit + (len(events) - audit) // 2][0])
    path = folder / "history.jsonl"
    blocks = []
    for lo, hi in [(fit, split), (split, len(events))]:
        for pos in range(lo, hi, 4093):
            block = events.iloc[pos : min(hi, pos + 4093)]
            blocks.append(builder.partial_fit_transform(block))
        if hi == split:
            stats = dict(builder.state_summary_)
            start = perf_counter()
            builder.save_checkpoint(path, position=split)
            builder = clone(builder).load_checkpoint(path, position=split)
            restart = perf_counter() - start
            assert stats == builder.state_summary_ and stats["pending"] > 0
    restored = pd.concat(blocks)
    pd.testing.assert_frame_equal(restored, frozen, check_exact=True)
    return (
        left,
        frozen,
        restored,
        dict(
            split=split,
            rows=len(events),
            profile_seconds=elapsed,
            restart_seconds=restart,
            bytes=path.stat().st_size,
            projection_rows=len(future),
            **stats,
        ),
    )


def _columns(events):
    # No target, label publication date, untranslated IDs or future amounts.
    return pd.DataFrame(
        dict(
            amount=events.amount.where(events.published <= events["at"]),
            hour=events["at"].dt.hour.astype(float),
            weekend=events["at"].dt.dayofweek.ge(5).astype(float),
        )
    )


def _select(frame, events, y, known):
    fit = frame.assign(at=events["at"], released=known)
    split = ms.as_of_split(
        fit,
        "at",
        label_available_at="released",
        cutoffs=[_at(PLAN[k]) for k in ("screen_end", "tune_end")],
        audit_end=_at(PLAN["fit_end"]),
    )
    # Mask all labels not legally visible by the end of their own stage.
    labels = np.full(len(frame), np.nan)
    used = np.concatenate(split.parts)
    labels[used] = y[used]
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always", ms.UnconfirmedSelectionWarning)
        selection = ms.auto_select(
            fit,
            labels,
            effort="light",
            generation="off",
            schema={"mode": "table", "features": list(frame)},
            split=split,
        )
    plan = ms.FeaturePlan(selection.export_plan().to_json())
    assert set(plan.required_features_) <= set(frame)
    return selection, plan, split.report.used.tolist()


def _measure(y, score, threshold, days, amount):
    fixed = score >= threshold
    guarded = ms.allocate_alerts(
        score,
        threshold=threshold,
        max_alert_rate=0.02,
        groups=days,
        tie_breaker=np.arange(len(days)),
        return_mask=True,
    ).to_numpy()
    assert not (guarded & ~fixed).any()
    n = np.bincount(days)
    neg = np.bincount(days[y == 0], minlength=len(n))
    out = {}
    for name, mask in [("fixed", fixed), ("queue", guarded)]:
        alerts = np.bincount(days[mask], minlength=len(n))
        false = np.bincount(days[mask & (y == 0)], minlength=len(n))
        counts = ms.decision_cost(y, mask.astype(float), 0.5, fn_cost=amount).iloc[0]
        if name == "queue":
            assert (alerts <= n * 0.02).all()
        out.update(
            {
                name + "_" + k: float(counts[k])
                for k in ["fpr", "recall", "monetary_recall", "alert_rate"]
            }
        )
        out[name + "_alerts"] = int(mask.sum())
        out[name + "_fpr_days"] = int((false > 0.01 * neg).sum())
        out[name + "_over_days"] = int((alerts > 0.02 * n).sum())
    return out


def _intervals(y, days, predicted):
    # Use the same calendar weeks for both members of each resampled pair.
    weeks = (days - PLAN["calibration_end"]) // 7
    assert np.array_equal(np.unique(weeks), np.arange(8))
    ranked = {arm: _bootstrap_ap(y, p) for arm, p in predicted.items()}
    draws = np.random.default_rng(PLAN["delay_seed"]).integers(8, size=(1999, 8))
    variants = ("all", "light")
    diffs = []
    for draw in draws:
        w = np.bincount(draw, minlength=8)[weeks]
        if 0 < w @ y < w.sum():
            diffs.append([ranked[v + "_history"](w) - ranked[v + "_raw"](w) for v in variants])
    lower, upper = np.quantile(diffs, [0.025, 0.975], axis=0)
    return {
        k: dict(lower=lower[i], upper=upper[i], draws=len(diffs)) for i, k in enumerate(variants)
    }


def run(arrays, cohort, folder):
    events, y, days = _stream(arrays, cohort)
    a, b = days.searchsorted([PLAN["fit_end"], PLAN["calibration_end"]])
    known = events["at"] + pd.Timedelta(days=PLAN["label_delay_days"])
    first = np.flatnonzero(known.iloc[:a] < _at(PLAN["fit_end"]))
    cal = np.flatnonzero(known.iloc[a:b] < _at(PLAN["calibration_end"]))
    early, late, stream, checks = _replay(events, a, b, folder)
    raw = _columns(events)
    assert list(raw) == PLAN["predictors"]
    future = raw.iloc[a:]
    results, predicted = [], {}
    for arm in PLAN["arms"]:
        history = arm.endswith("_history")
        X = pd.concat([raw.iloc[:a], early], axis=1) if history else raw.iloc[:a]
        next_x = pd.concat([future, late], axis=1) if history else future
        online_x = pd.concat([future, stream], axis=1) if history else future
        start = perf_counter()
        stage_counts = []
        decision = "all"
        if arm.startswith("light"):
            selector, plan, stage_counts = _select(X, events.iloc[:a], y[:a], known.iloc[:a])
            decision = selector.audit_.decision.iloc[0]
            train = selector.transform(X)
            test = selector.transform(next_x)
            restored = pd.concat(
                plan.transform_batches(online_x[plan.required_features_], batch_size=701)
            )
        else:
            train, test, restored = X, next_x, online_x
        pd.testing.assert_frame_equal(test, restored, check_exact=True)
        model = HistGradientBoostingClassifier(**PLAN["model"]).fit(train.iloc[first], y[first])
        score = model.predict_proba(test)[:, 1]
        new_score = np.concatenate(
            [
                model.predict_proba(restored.iloc[i : i + 701])[:, 1]
                for i in range(0, len(restored), 701)
            ]
        )
        np.testing.assert_array_equal(new_score, score)
        limit = ms.optimize_cutoff(y[a + cal], score[cal], max_fpr=0.01, max_alert_rate=0.02).iloc[
            0
        ]
        assert limit.feasible
        pred = new_score[b - a :]
        predicted[arm] = pred
        metrics = _measure(y[b:], pred, limit.threshold, days[b:], events.amount.to_numpy()[b:])
        results.append(
            dict(
                cohort=cohort,
                arm=arm,
                fields=len(train.columns),
                names=list(train),
                decision=decision,
                eligible=stage_counts,
                training=int(a),
                fit=len(first),
                calibration=int(b - a),
                mature=len(cal),
                audit=len(pred),
                positive=int(y[b:].sum()),
                ap=average_precision_score(y[b:], pred),
                threshold=limit.threshold if np.isfinite(limit.threshold) else None,
                exact_replay=True,
                seconds_including_replay=perf_counter() - start,
                **metrics,
            )
        )
    intervals = _intervals(y[b:], days[b:], predicted)
    return results, dict(cohort=cohort, intervals=intervals, **checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, restarts = [], []
    assert ms.__version__ == PLAN["edition"]
    with tempfile.TemporaryDirectory() as work, threadpool_limits(limits=2):
        root = Path(work)
        src = Path(ms.__file__).resolve().parents[1]
        before = snapshot(src, root / "before")
        arrays = simulate()
        for cohort in PLAN["cohorts"]:
            with tempfile.TemporaryDirectory(dir=root) as folder:
                result, checks = run(arrays, cohort, Path(folder))
            rows.extend(result)
            restarts.append(checks)
            print(
                cohort, [(r["arm"], r["decision"], round(r["ap"], 5)) for r in result], flush=True
            )
        assert before == snapshot(src, root / "after")
    pd.DataFrame(
        [
            {**r, "names": json.dumps(r["names"]), "eligible": json.dumps(r["eligible"])}
            for r in rows
        ]
    ).to_csv(args.table, index=False)
    report = dict(
        source_sha256=before,
        protocol_sha256=digest(SPEC),
        runner_sha256=digest(Path(__file__)),
        generator_sha256=digest(Path(__file__).with_name("discovery_data.py")),
        version=ms.__version__,
        sklearn=sklearn.__version__,
        pandas=pd.__version__,
        numpy=np.__version__,
        peak_process_mib=rss(),
        restarts=restarts,
        results=rows,
    )
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
