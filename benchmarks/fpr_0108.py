"""Evaluate prespecified FPR rules on the exposed 0.10.7 data and independent simulations.

    python benchmarks/fpr_0108.py --bike bike.zip --data data --output fpr.json

The data directory holds OpenML creditcard.arff and electricity.arff. Only
aggregate measurements leave this script. No refit or cutoff update on audit.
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
from compare_versions import FILES
from discovery_data import electricity
from scipy.stats import binom, binomtest, norm
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import mifsift as ms

SEED = 871031
MODEL = dict(
    max_iter=55, early_stopping=False, random_state=SEED, l2_regularization=1.0, max_depth=4
)
CONFIDENCE = 0.95
SHIFTS = [0, 0.15, 0.35, 0.60, 0]
REPEATS = 500
RANDOM_STATE = 928081
BIKE_SHA = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"


def legacy(negative, limit):
    # Numerical reference from the empirical rule of MIFSift 0.10.7.
    n = len(negative)
    k = int(np.searchsorted(np.arange(n + 1) / n, limit, side="right") - 1)
    return float(np.nextafter(np.partition(negative, n - k - 1)[n - k - 1], np.inf))


def rules(negative, limit):
    empirical = ms.calibrate_cutoff(negative, limit, return_report=True).iloc[0].to_dict()
    assert legacy(negative, limit) == empirical["threshold"]
    guarded = (
        ms.calibrate_cutoff(negative, limit, confidence_level=CONFIDENCE, return_report=True)
        .iloc[0]
        .to_dict()
    )
    assert guarded["status"] == "ok"
    return empirical, guarded


def audit(y, s, labels, limit, original, guarded, independent=False):
    a = ms.audit_cutoff(
        y,
        s,
        guarded["threshold"],
        blocks=labels,
        limit=limit,
        reference_score=s,
        reference_threshold=original["threshold"],
        independent=independent,
    )
    a["reference_fp"] = np.rint(a.reference_fpr * a.negatives).astype(int)
    a["reference_tp"] = np.rint(a.reference_recall * a.positives).astype(int)
    return a.to_dict("records")


def compare(x, y, at, plan, limit):
    train, cal, test = plan
    model = HistGradientBoostingClassifier(**MODEL).fit(x[train], y[train])
    cal_neg = cal[y[cal] == 0]
    negative = model.predict_proba(x[cal_neg])[:, 1]
    empirical, guarded = rules(negative, limit)
    score = model.predict_proba(x[test])[:, 1]
    # Four chronological intervals of equal duration. Never split equal timestamps.
    periods = pd.cut(pd.DatetimeIndex(at)[test], 4, labels=False)
    return dict(
        split=plan.report[["stage", "rows", "used", "immature"]].to_dict("records"),
        empirical=empirical,
        guarded=guarded,
        future=audit(y[test], score, None, limit, empirical, guarded)[0],
        blocks=audit(y[test], score, periods, limit, empirical, guarded),
    )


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
    return compare(np.column_stack([x, history]), y, data["at"], plan, 0.01)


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
    return compare(x, y, at, plan, 0.001)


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
    return compare(x, case.y, at, plan, 0.01)


def rate(events):
    count = int(events.sum())
    ci = binomtest(count, len(events)).proportion_ci()
    return dict(count=count, rate=count / len(events), low=ci.low, high=ci.high)


def simulation():
    # Use the same calibration sample and future score distributions for both rules.
    rng = np.random.default_rng(RANDOM_STATE)
    n = 10000
    limit = 0.001
    cutoffs = []
    for rep in range(REPEATS):
        s = rng.normal(size=n)
        if rep == 0:
            empirical, guarded = rules(s, limit)
        cutoffs.append(
            [legacy(s, limit), ms.calibrate_cutoff(s, limit, confidence_level=CONFIDENCE)]
        )
    cut = np.array(cutoffs)
    assert np.all(cut[:, 1] >= cut[:, 0])
    rows = []
    for shift in SHIFTS:
        f = norm.sf(cut - shift)
        recall = norm.sf(cut - 3)
        # Exact risk under Gaussian location shift. The fixed cutoff is too
        # low iff at most k calibration negatives exceed the new quantile.
        tail = norm.sf(norm.isf(limit) + shift)
        theoretical = [
            float(binom.cdf(rule["allowed_fp"], n, tail)) for rule in (empirical, guarded)
        ]
        rows.append(
            dict(
                shift=shift,
                exact_risk=theoretical,
                fpr=f.mean(axis=0).tolist(),
                recall=recall.mean(axis=0).tolist(),
                empirical_risk=rate(f[:, 0] > limit),
                guarded_risk=rate(f[:, 1] > limit),
                prevented=rate((f[:, 0] > limit) & (f[:, 1] <= limit)),
            )
        )
    # Separate independent data from the first replicate. The final block
    # returns to baseline, without recalibrating after the intervening drift.
    y = np.tile(np.r_[np.zeros(n), np.ones(200)], len(SHIFTS))
    blocks = np.repeat(np.arange(len(SHIFTS)), n + 200)
    score = np.concatenate([np.r_[rng.normal(d, 1, n), rng.normal(3, 1, 200)] for d in SHIFTS])
    return dict(
        seed=RANDOM_STATE,
        repeats=REPEATS,
        negative_count=n,
        limit=limit,
        shifts=SHIFTS,
        order=["empirical", "guarded"],
        population=rows,
        first_calibration=[empirical, guarded],
        first_audit=audit(y, score, blocks, limit, empirical, guarded, True),
    )


def clean(data):
    if isinstance(data, dict):
        return {k: clean(v) for k, v in data.items()}
    if isinstance(data, list):
        return [clean(v) for v in data]
    if data is pd.NA or isinstance(data, float) and not np.isfinite(data):
        return None
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "bike", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(1):
        results = dict(
            exposure="Previously exposed 0.10.7 test periods. The hypotheses, frozen model, schedule and limits are fixed for this replay. Synthetic runs are exploratory.",
            sha256=dict(
                creditcard=public_data.FILES["creditcard"][2],
                electricity=FILES["electricity"][2],
                bike=BIKE_SHA,
            ),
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
