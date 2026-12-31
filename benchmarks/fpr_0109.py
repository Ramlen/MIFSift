"""Replay fixed 0.10.8 and rolling 0.10.9 thresholds on identical future scores.

python benchmarks/fpr_0109.py --bike bike.zip --data data --output fpr.json
"""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import public_data
import scipy
import sklearn
from discovery_data import electricity
from fpr_0108 import BIKE_SHA, CONFIDENCE, MODEL, clean, rules
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import mifsift as ms
from mifsift.adaptive import adaptive_cutoff

PRIOR = json.loads(Path(__file__).with_name("fpr_0108.json").read_text())
SHIFTS = [0, 0.15, 0.35, 0.6, 0.6, 0.6, 0, 0, 0]
REPEATS = 120
SEED = 109871


def replay(y, s, at, seen, cuts, window, limit):
    report = adaptive_cutoff(
        y,
        s,
        limit,
        time=at,
        available_at=seen,
        cutoffs=cuts,
        window=window,
        confidence_level=CONFIDENCE,
        audit_at=seen.max() + pd.Timedelta(seconds=1),
    )
    assert report.status.eq("ok").all() and not report.excluded.any()
    return report


def totals(f):
    r = {name: int(f[name].sum()) for name in ("positives", "negatives", "tp", "fp")}
    return dict(
        **r,
        recall=r["tp"] / r["positives"],
        fpr=r["fp"] / r["negatives"],
        over=int(f.over_limit.sum()),
    )


def compare(x, y, at, plan, limit, key):
    train, cal, test = plan
    model = HistGradientBoostingClassifier(**MODEL).fit(x[train], y[train])
    cal_neg = cal[y[cal] == 0]
    empirical, guarded = rules(model.predict_proba(x[cal_neg])[:, 1], limit)
    previous = PRIOR[key]
    assert guarded["threshold"] == previous["guarded"]["threshold"]
    assert empirical["threshold"] == previous["empirical"]["threshold"]
    # The same calendar quarters of the future period as the prior study.
    # pd.cut is right closed, here each update is left closed.
    periods, edges = pd.cut(pd.DatetimeIndex(at)[test], 4, labels=False, retbins=True)
    cuts = pd.to_datetime(
        [plan.report.cutoff_ns.iloc[1], *[d.value + 1 for d in edges[1:-1]]], unit="ns"
    )
    scores = model.predict_proba(x[test])[:, 1]
    result = dict(limit=limit, split=previous["split"], window=len(cal_neg))
    for label, rule in (("empirical", empirical), ("guarded", guarded)):
        obs = ms.audit_cutoff(y[test], scores, rule["threshold"], blocks=periods, limit=limit)
        for i, block in enumerate(previous["blocks"]):
            for name in ("tp", "fp"):
                assert (
                    obs.loc[i, name] == block[("reference_" if label == "empirical" else "") + name]
                )
        result[label] = dict(
            total=totals(obs),
            blocks=obs[["fp", "tp", "fpr", "recall", "threshold"]].to_dict("records"),
        )
    # Include the calibration period's late labels once they actually mature.
    ix = np.flatnonzero(plan.clock >= plan.report.cutoff_ns.iloc[0])
    clock, seen = (pd.to_datetime(v[ix], unit="ns") for v in (plan.clock, plan.released))
    pred = model.predict_proba(x[ix])[:, 1]
    np.testing.assert_array_equal(pred[-len(test) :], scores)
    for label, window in (("rolling", len(cal_neg)), ("default_window", 10000)):
        frame = replay(y[ix], pred, clock, seen, cuts, window, limit)
        if label == "rolling":
            assert frame.threshold.iloc[0] == guarded["threshold"]
        np.testing.assert_array_equal(obs.negatives, frame.negatives)
        np.testing.assert_array_equal(obs.positives, frame.positives)
        result[label] = dict(
            total=totals(frame),
            blocks=frame.drop(columns=["updated_at"])
            .assign(cutoff=frame.cutoff.astype(str))
            .to_dict("records"),
        )
    return result


def bike(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != BIKE_SHA:
        raise ValueError("Unexpected Bike Sharing file")
    with zipfile.ZipFile(path) as a:
        (key,) = [k for k in a.namelist() if k.endswith("hour.csv")]
        data = pd.read_csv(a.open(key))
    data["at"] = pd.to_datetime(data.dteday) + pd.to_timedelta(data.hr, unit="h")
    data = data.sort_values("at", kind="stable").reset_index(drop=True)
    data["seen"] = data["at"] + pd.Timedelta(hours=2)
    data["network"] = 0
    plan = ms.as_of_split(data, "at", label_available_at="seen")
    y = (data.cnt > data.cnt.iloc[plan[0]].quantile(0.8)).to_numpy(int)
    x = data[
        "season yr mnth hr holiday weekday workingday weathersit temp atemp hum windspeed".split()
    ]
    history = ms.TemporalFeatures(
        "network", "at", event_type="weathersit", types=(1, 2, 3), windows=(3, 24), short=3600.0
    ).fit_transform(data)
    return compare(np.column_stack([x, history]), y, data["at"], plan, 0.01, "bike")


def credit(path):
    data, y, seconds = public_data.load_data(path, "creditcard")
    x = data.drop(columns=["Amount", "V1", "V2"]).to_numpy(float)
    at = pd.to_datetime(seconds, unit="s")
    timing = pd.DataFrame(dict(at=at, seen=at + pd.Timedelta(minutes=15)))
    plan = ms.as_of_split(
        timing,
        "at",
        label_available_at="seen",
        cutoffs=pd.to_datetime([24 * 3600, 36 * 3600], unit="s"),
    )
    assert len(plan[2]) == 92576
    return compare(x, y, at, plan, 0.001, "creditcard")


def power(path):
    case = electricity(path)
    at = case.inputs["at"]
    timing = pd.DataFrame(dict(at=at, seen=at + pd.Timedelta(hours=2)))
    plan = ms.as_of_split(
        timing, "at", label_available_at="seen", cutoffs=[at.iloc[500 * 48], at.iloc[case.end]]
    )
    assert len(plan[2]) == 11712
    value = case.inputs.value
    x = np.column_stack([case.base, value, value.shift(1), value.shift(48), value.shift(336)])
    return compare(x, case.y, at, plan, 0.01, "electricity")


def simulation():
    # Fixed independent negatives per period. Outcomes become available after
    # one hour (80%) or 25 hours (20%). All events in a period share one clock.
    rng = np.random.default_rng(SEED)
    n = 10000
    limit = 0.001
    cuts = pd.date_range("2026-01-01", periods=len(SHIFTS) + 1, freq="D")
    at = cuts.repeat(n)
    seen = at + pd.to_timedelta(
        np.tile(np.where(np.arange(n) % 5 == 0, 25, 1), len(cuts)), unit="h"
    )
    y = np.zeros(len(at), int)
    shifts = np.asarray(SHIFTS)
    thresholds = []
    for _ in range(REPEATS):
        scores = (rng.standard_normal((len(cuts), n)) + np.r_[0, shifts][:, None]).ravel()
        # Last N negatives are expanded to include the oldest timestamp's ties.
        # A time window of 1 day instead uses the previous block alone.
        out = replay(y, scores, at, seen, cuts[1:], "1D", limit)
        thresholds.append(out.threshold.to_numpy())
    rolling = np.asarray(thresholds)
    frozen = np.broadcast_to(rolling[:, [0]], rolling.shape)
    f0, f1 = (norm.sf(t - shifts) for t in (frozen, rolling))
    r0, r1 = (norm.sf(t - 3) for t in (frozen, rolling))

    def summarize(a, b):
        # Paired Monte Carlo uncertainty for the mean, one independent path
        # per observation. Do not treat periods as independent replicates.
        change = b - a
        err = 1.96 * change.std(ddof=1) / np.sqrt(len(change))
        d = change.mean()
        return dict(fixed=a.mean(), rolling=b.mean(), delta=d, mc95=[d - err, d + err])

    return dict(
        seed=SEED,
        repeats=REPEATS,
        limit=limit,
        rows_per_day=n,
        mature_negatives=8000,
        window="1D",
        description="N(shift,1) negatives, N(3,1) positives. Daily updates. Fixed first guarded cutoff versus rolling guarded. Exact population rates conditional on each realized threshold.",
        periods=[
            dict(
                shift=shift, fpr=summarize(f0[:, i], f1[:, i]), recall=summarize(r0[:, i], r1[:, i])
            )
            for i, shift in enumerate(SHIFTS)
        ],
        overall=dict(
            fpr=summarize(f0.mean(axis=1), f1.mean(axis=1)),
            recall=summarize(r0.mean(axis=1), r1.mean(axis=1)),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "bike", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(1):
        results = dict(
            exposure="Previously exposed 0.10.8 periods. Frozen model, limits and four audit blocks. One rolling count window matched to initial calibration size, plus default 10,000. No tuning on audit outcomes. New Gaussian paths.",
            sha256=PRIOR["sha256"],
            versions=dict(
                numpy=np.__version__,
                pandas=pd.__version__,
                scipy=scipy.__version__,
                sklearn=sklearn.__version__,
            ),
            model=MODEL,
            confidence=CONFIDENCE,
            bike=bike(args.bike),
            creditcard=credit(args.data),
            electricity=power(args.data),
            simulation=simulation(),
        )
    args.output.write_text(json.dumps(clean(results), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
