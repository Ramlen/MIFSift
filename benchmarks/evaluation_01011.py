"""Run one predeclared suite in serial fresh processes.

    python benchmarks/evaluation_01011.py --suite public --data local-uci \
        --baseline old/src --output public.json --table public.csv
    python benchmarks/evaluation_01011.py --suite synthetic --baseline old/src \
        --output synthetic.json --table synthetic.csv

Only the parent sees predictions of multiple candidates. Workers run selection on
fit, freeze a cutoff on calibration where present and score the later audit. No
row, label, model, input hash per person or prediction is written to the report.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import tempfile
import warnings
from itertools import product
from pathlib import Path
from time import perf_counter

import catboost
import numpy as np
import pandas as pd
import scipy
import sklearn
from auto_0103 import snapshot
from cohorts_01011 import ARCHIVES, PLAN, PROTOCOL, digest, public, synthetic
from discovery_0100 import rss
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

BASE, NEW = PLAN["baseline"], PLAN["edition"]
PUBLIC = PLAN["public_protocol"]
SYNTH = PLAN["synthetic_protocol"]
EFFORTS = PUBLIC["automatic"]
FILTERS = ("mi", "anova", "xi", "oof_bins", "balanced_js")
DRAWS = 1999


def _threshold(y, score, *, cost=False):
    """Complete ties, including the no-alert point, with predeclared tie breaking."""
    order = np.argsort(-score, kind="stable")
    seq = score[order]
    end = np.r_[np.flatnonzero(seq[:-1] != seq[1:]), len(y) - 1]
    tp = np.r_[0, np.cumsum(y[order])[end]]
    fp = np.r_[0, end + 1] - tp
    cuts = np.r_[np.inf, seq[end]]
    if cost:
        objective = 10 * fp + 500 * (y.sum() - tp)
        keep = objective == objective.min()
    else:
        feasible = fp * 100 <= len(y) - y.sum()
        keep = feasible & (tp == tp[feasible].max())
    eligible = np.flatnonzero(keep)
    return cuts[eligible[np.argmin(fp[eligible])]]


def _measure(y, score, threshold):
    alarm = score >= threshold
    tp = int(y[alarm].sum())
    fp = int(alarm.sum()) - tp
    p = int(y.sum())
    n = len(y) - p
    return dict(
        threshold=float(threshold) if np.isfinite(threshold) else None,
        tp=tp,
        fp=fp,
        fn=p - tp,
        tn=n - fp,
        recall=tp / p if p else None,
        fpr=fp / n if n else None,
        alert_rate=float(alarm.mean()),
    )


def _past_folds(clock):
    """Keep complete calendar groups together in the manual out-of-fold controls."""
    from sklearn.model_selection import TimeSeriesSplit

    times, first = np.unique(clock, return_index=True)
    if not np.all(np.diff(first) > 0) or not np.all(clock[1:] >= clock[:-1]):
        raise ValueError("Expected sorted calendar")
    bounds = np.r_[first, len(clock)]
    return [
        (np.arange(bounds[valid[0]]), np.arange(bounds[valid[0]], bounds[valid[-1] + 1]))
        for _, valid in TimeSeriesSplit(n_splits=3).split(times)
    ]


def _elapsed(case, ms, group, method):
    """Measure production path through both transforms before fitting the external model."""
    df = case.frame
    n = case.fit
    train, query = df.iloc[:n], df.iloc[n:]
    options = {"mode": "table"}
    if group == "occupancy":
        train = train.assign(at=case.periods[:n])
        query = query.assign(at=case.periods[n:])
        options["time"] = "at"
    outcome = case.y[:n]
    effort = method.removeprefix("decay_")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always", ms.UnconfirmedSelectionWarning)
        start = perf_counter()
        if method.startswith("decay_"):
            builder = ms.DecayFeatures(
                "room",
                "at",
                list(df),
                half_lives=["15min", "120min"],
                statistics=["mean", "delta", "std"],
            )
            train = pd.concat([train, builder.fit_transform(train.assign(room=0))], axis=1)
            query = pd.concat([query, builder.transform(query.assign(room=0))], axis=1)
        if effort in EFFORTS:
            op = ms.auto_select(train, outcome, effort=effort, schema=options)
            early = op.transform(train)
            future = op.transform(query)
        else:
            op = None
            chosen = list(df)
            if method != "all":
                opts = {}
                if method in ("oof_bins", "ensemble") and group in ("occupancy", "shoppers"):
                    opts["cv"] = _past_folds(case.periods[:n])
                methods = FILTERS if method == "ensemble" else method
                report = ms.select(
                    train,
                    outcome,
                    features=list(df),
                    method=methods,
                    top_k=10,
                    device="cpu",
                    **opts,
                )
                valid = report[report.selected]
                if method == "ensemble":
                    valid = valid.sort_values("combined_rank", kind="stable")
                chosen = valid.feature.drop_duplicates().iloc[:10].tolist()
            early = train[chosen]
            future = query[chosen]
        elapsed = perf_counter() - start
        peak = rss()
    if peak is None:
        raise RuntimeError("Need resource.getrusage to measure peak process RSS")
    assert early.index.equals(train.index) and future.index.equals(query.index)
    assert early.columns.equals(future.columns)
    row = dict(
        seconds=round(elapsed, 6),
        peak_mib=peak,
        fields=len(early.columns),
        names=list(early),
        decision=None,
        warned=False,
        plan=None,
        quoted_warnings=0,
    )
    if op is not None:
        required = set(op.required_features_)
        row.update(
            decision=op.audit_.decision.iloc[0],
            warned=any(issubclass(w.category, ms.UnconfirmedSelectionWarning) for w in seen),
        )
        if hasattr(op, "export_plan"):
            checks = op.validate_input(query)
            row["quoted_warnings"] = int((checks.status != "ok").sum())
            # Scalar plans must replay exactly. The clock itself is never an operand.
            supported = all(
                g.family.startswith("tabular_") or g.family in ("hybrid", "beam_mdl")
                for g in op._generators_
            ) and bool(row["fields"])
            if supported:
                recipe = op.export_plan()
                check = ms.FeaturePlan(recipe.to_json()).transform(query.iloc[:200])
                pd.testing.assert_frame_equal(check, future.iloc[:200], check_exact=True)
                row["plan"] = "verified"
            else:
                row["plan"] = "requires_estimator" if row["fields"] else "empty"
    else:
        required = set(early.columns)
    if group in SYNTH["mechanisms"]:
        row.update(
            recovered=len(required.intersection(case.signals)),
            n_signal=len(case.signals),
            weak=len(required.intersection(case.weak)),
            noise=len(required - set(case.signals) - set(case.weak)),
            inputs=len(required),
        )
    return early, future, row


def _predict(early, y, future):
    args = dict(PUBLIC["model"])
    args.pop("name")
    if early.empty or not any(early[c].nunique(dropna=False) > 1 for c in early):
        return np.full(len(future), float(y.mean())), True
    cats = []
    a, b = early.copy(deep=False), future.copy(deep=False)
    for c in early:
        if not pd.api.types.is_numeric_dtype(a[c]):
            cats.append(c)
            for x in (a, b):
                x[c] = x[c].astype("string").fillna("__NA__").astype(object)
    model = catboost.CatBoostClassifier(**args, verbose=False, allow_writing_files=False)
    model.fit(a, y, cat_features=cats)
    return model.predict_proba(b, thread_count=args["thread_count"])[:, 1], False


def evaluate(case, group, method, version):
    import mifsift as ms

    if ms.__version__ != version:
        raise RuntimeError((ms.__version__, version, ms.__file__))
    n, m = case.fit, case.audit
    early, future, row = _elapsed(case, ms, group, method)
    scores, fallback = _predict(early, case.y[:n], future)
    pred = scores[m - n :]
    truth = case.y[m:]
    if not np.isfinite(pred).all() or len(np.unique(truth)) != 2:
        raise ValueError(f"Invalid evaluation block: {group}")
    row.update(
        dataset=group,
        method=method,
        version=version,
        fit=n,
        calibration=m - n,
        audit=len(truth),
        positives=int(truth.sum()),
        prior=float(truth.mean()),
        fallback=fallback,
        ap=float(average_precision_score(truth, pred)),
        roc_auc=float(roc_auc_score(truth, pred)),
    )
    if m > n:
        cal, score = case.y[n:m], scores[: m - n]
        if len(np.unique(cal)) != 2:
            raise ValueError(f"Invalid calibration block: {group}")
        cutoff = _threshold(cal, score)
        row.update(_measure(truth, pred, cutoff))
        if group == "aps":
            costs = _measure(truth, pred, _threshold(cal, score, cost=True))
            row.update(
                aps_cost=10 * costs["fp"] + 500 * costs["fn"],
                aps_fp=costs["fp"],
                aps_fn=costs["fn"],
            )
    return row, pred


def child():
    group, seed, version, method, data, path = sys.argv[2:]
    case = public(group, Path(data)) if group in ARCHIVES else synthetic(group, int(seed))
    with threadpool_limits(limits=2):
        row, pred = evaluate(case, group, method, version)
    np.save(path, pred, allow_pickle=False)
    print(json.dumps(row, allow_nan=False))


def _worker(root, data, group, seed, version, method):
    tmp = root / "current.npy"
    cmd = [
        sys.executable,
        __file__,
        "_worker",
        group,
        str(seed),
        version,
        method,
        str(data),
        str(tmp),
    ]
    env = dict(
        os.environ,
        PYTHONPATH=str(root / version),
        PYTHONHASHSEED="0",
        LOKY_MAX_CPU_COUNT="2",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
    )
    out = subprocess.check_output(cmd, text=True, env=env)
    result = json.loads(out)
    pred = np.load(tmp, allow_pickle=False)
    tmp.unlink()
    return result, pred


def _bootstrap_ap(y, scores):
    """Reuse the score order but recalculate both class margins for each resample."""
    order = np.argsort(-scores, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    labels = y[order]

    def ap(weights):
        counts = weights[order]
        pos = np.add.reduceat(counts * labels, starts)
        tp = np.cumsum(pos)
        sizes = np.cumsum(np.add.reduceat(counts, starts))
        return float((pos @ (tp / np.maximum(sizes, 1))) / tp[-1])

    return ap


def intervals(case, group, predictions):
    """Descriptive uncertainty conditional on frozen models, not on model training."""
    y = case.y[case.audit :]
    n = len(y)
    if group == "occupancy":
        # Approximate three-hour blocks of recorded sensor readings, retaining ties.
        groups = np.unique(case.periods[case.audit :], return_inverse=True)[1] // 180
        k = groups[-1] + 1

        def draw(rng):
            return np.bincount(rng.integers(k, size=k), minlength=k)[groups]
    elif group == "shoppers":
        month = case.periods[case.audit :]
        strata = [np.flatnonzero(month == b) for b in np.unique(month)]

        def draw(rng):
            idx = np.concatenate([rng.choice(s, size=len(s)) for s in strata])
            return np.bincount(idx, minlength=n)
    else:

        def draw(rng):
            return np.bincount(rng.integers(n, size=n), minlength=n)

    versions = [(BASE, effort) for effort in EFFORTS]
    pairs = [((NEW, key), (BASE, key)) for _, key in versions]
    if group == "occupancy":
        pairs.extend([((NEW, "decay_" + e), (NEW, e)) for e in EFFORTS])
    pairs.append(((NEW, "medium"), (NEW, "all")))
    cache = {k: _bootstrap_ap(y, predictions[k]) for k in {v for pair in pairs for v in pair}}
    rng = np.random.default_rng(PLAN["seed"])
    samples = []
    for _ in range(DRAWS):
        weights = draw(rng)
        pos = y @ weights
        if not 0 < pos < weights.sum():
            continue
        scores = {key: f(weights) for key, f in cache.items()}
        samples.append([scores[a] - scores[b] for a, b in pairs])
    if not samples:
        raise RuntimeError("No bootstrap resample with both classes")
    bounds = np.quantile(samples, [0.025, 0.975], axis=0)
    return [
        dict(
            dataset=group,
            candidate=a,
            reference=b,
            delta=average_precision_score(y, predictions[a])
            - average_precision_score(y, predictions[b]),
            low=float(lo),
            high=float(hi),
            valid=len(samples),
        )
        for (a, b), (lo, hi) in zip(pairs, bounds.T, strict=True)
    ]


def _tasks(group, synthetic_run, index):
    for j, key in enumerate(EFFORTS):
        for rep in range(1 if synthetic_run else PUBLIC["repeats"]):
            pair = (BASE, NEW)
            for version in pair[::-1] if (index + j + rep) % 2 else pair:
                yield version, key, rep
    if not synthetic_run:
        for rep in range(PUBLIC["repeats"]):
            for key in PUBLIC["controls"] + ["ensemble"]:
                yield NEW, key, rep
            if group == "occupancy":
                for effort in EFFORTS:
                    yield NEW, "decay_" + effort, rep


def _metadata(hashes, suite):
    return dict(
        suite=suite,
        manifest=digest(PROTOCOL),
        source_sha256=hashes,
        archives=ARCHIVES if suite == "public" else {},
        exposure=PLAN["exposure"]["new_" + suite],
        python=platform.python_version(),
        platform=platform.system(),
        machine=platform.machine(),
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
        sklearn=sklearn.__version__,
        catboost=catboost.__version__,
        jobs=1,
        omp=2,
        bootstrap_draws=DRAWS if suite == "public" else None,
        runner_sha256=digest(Path(__file__)),
        loaders_sha256=digest(Path(__file__).with_name("cohorts_01011.py")),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["synthetic", "public"], required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=Path("src"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    simulation = args.suite == "synthetic"
    if not simulation and args.data is None:
        parser.error("--data required for public comparisons")
    tasks = (
        product(SYNTH["mechanisms"], SYNTH["seeds"])
        if simulation
        else product(ARCHIVES, [PLAN["seed"]])
    )
    rows = []
    ci = []
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)

        def snapshot_both(dst):
            return {
                key: snapshot(src, dst / key)
                for key, src in [(BASE, args.baseline), (NEW, args.candidate)]
            }

        hashes = snapshot_both(root)
        prior = json.loads(PROTOCOL.with_name("regression_01010.json").read_text())
        if hashes[BASE] != prior["source_sha256"][BASE]:
            raise RuntimeError("Wrong baseline sources")
        for i, (group, seed) in enumerate(tasks):
            predictions = {}
            for version, method, rep in _tasks(group, simulation, i):
                stat, score = _worker(root, args.data, group, seed, version, method)
                if rep:
                    np.testing.assert_array_equal(predictions[version, method], score)
                predictions[version, method] = score
                stat.update(seed=seed, repeat=rep + 1)
                rows.append(stat)
                print(
                    group,
                    seed,
                    version,
                    method,
                    rep + 1,
                    stat["fields"],
                    round(stat["ap"], 6),
                    round(stat["seconds"], 3),
                    flush=True,
                )
            if not simulation:
                ci.extend(intervals(public(group, args.data), group, predictions))
        if hashes != snapshot_both(root / "end"):
            raise RuntimeError("Sources changed during the benchmark")
    result = dict(**_metadata(hashes, args.suite), results=rows, intervals=ci)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with args.table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows([{**row, "names": json.dumps(row["names"])} for row in rows])


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        child()
    else:
        main()
