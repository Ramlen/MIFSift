"""One fixed temporal protocol for rule and pattern discovery. See docs/BENCHMARK_0100.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import warnings
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter

import catboost
import numpy as np
import pandas as pd
import scipy
import sklearn
from catboost import CatBoostClassifier, Pool
from discovery_data import SEEDS, credit, electricity, handbook, tabular, temporal
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

K = 4
WINDOWS = (5, 10, 20)
AGGS = ("mean", "min", "max", "std", "trend", "count")
BUDGET = 256
PATTERN_BUDGET = 192
RULES = ("mi", "quick", "rule_mi", "rule_mdl", "beam", "rit", "mcts", "hybrid")
STREAMS = ("sequence_mi", "patterns", "intervals", "auto")
OLD = ("mi", "quick", "sequence_mi")
SCORES = dict(
    iterations=80,
    depth=4,
    learning_rate=0.1,
    has_time=True,
    task_type="CPU",
    random_seed=42,
    thread_count=2,
    verbose=False,
    allow_writing_files=False,
)


def rss():
    """Peak resident memory so far in this worker, including imported packages and input."""
    try:
        import resource
    except ImportError:
        return None
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (2**20 if sys.platform == "darwin" else 1024), 1)


def fit_score(train, y, other, offset=None):
    pool = Pool(train, label=y, baseline=offset)
    clf = CatBoostClassifier(**SCORES).fit(pool)
    return clf.predict(other, prediction_type="RawFormulaVal", thread_count=2)


def select(ms, method, x, y, z, groups):
    args = dict(top_k=K, device="cpu", random_state=42)
    if method == "mi":
        r = ms.select(x, y, method="mi", **args)
        return None, r.loc[r.selected, "feature"].tolist(), r
    if method == "quick":
        split = None
        if groups is not None:
            # Same 26 h / 31 h cutoffs and five-minute groups as the credit card demo.
            split = np.split(np.arange(len(y)), groups.searchsorted([26 * 12, 31 * 12]))
        quick = ms.quick_select(
            x,
            y,
            baseline=z,
            budget=5,
            return_report=True,
            groups=groups,
            split=split,
            chronological=True,
            **args,
        )
        return None, quick.features_to_add, quick.report

    score = None
    if method in RULES:
        info = method in ("rule_mi", "rule_mdl")
        estimator = ms.RuleSelector(
            method=method.removeprefix("rule_") if info else "bias_scan",
            search="hybrid" if info else method,
            max_depth=3,
            budget=BUDGET,
            **args,
        )
        score = None if info else z
    else:
        stream = dict(entity="entity", time="at", windows=WINDOWS, **args)
        if method == "sequence_mi":
            estimator = ms.SequenceSelector(
                "value",
                method="mi",
                aggregations=AGGS,
                segments=["event"],
                max_segments=5,
                segment_aggregations=["count", "count_share"],
                **stream,
            )
        else:
            estimator = ms.PatternSelector(
                events=None if method == "intervals" else "event",
                values=None if method == "patterns" else "value",
                method=method,
                score="mi",
                budget=PATTERN_BUDGET,
                max_length=3,
                max_gap=None,
                pattern_features=("presence",),
                aggregations=AGGS,
                **stream,
            )
    estimator.fit(x, y, baseline=score)
    return estimator, list(estimator.selected_features_), estimator.report_


def transform(ms, method, frame, y, z, groups):
    n = len(y)
    x, future = frame.iloc[:n], frame.iloc[n:]
    t0 = perf_counter()
    with warnings.catch_warnings(record=True) as alerts:
        warnings.simplefilter("always", ms.UnconfirmedSelectionWarning)
        model, names, report = select(ms, method, x, y, z[:n], groups)
        assert all(issubclass(a.category, ms.UnconfirmedSelectionWarning) for a in alerts), alerts
    t1 = perf_counter()
    ctx = dict(context=x) if method in STREAMS else {}
    if model is not None:
        a, b = model.transform(x), model.transform(future, **ctx)
        assert names == list(a) == list(b)
    else:
        a, b = x[names], future[names]
    t2 = perf_counter()
    peak = rss()
    assert a.index.equals(x.index) and b.index.equals(future.index)
    assert len(names) <= K and len(names) == len(set(names))
    if model is not None:
        short = model.transform(future.iloc[:256], **ctx)
        np.testing.assert_allclose(b.iloc[:256], short, rtol=1e-8, atol=1e-8, equal_nan=True)

    # Column ordering should not confer a different random seed on the same features.
    labels = report.set_index("feature").description.to_dict() if "description" in report else {}
    ordered = sorted(names, key=lambda c: labels.get(c, c))
    a = a[ordered].to_numpy(dtype=float)
    b = b[ordered].to_numpy(dtype=float)
    info = dict(
        version=ms.__version__,
        candidates=int(report.attrs.get("n_evaluated", report.feature.nunique())),
        report_rows=len(report),
        features=[labels.get(c, c) for c in names],
        warnings=[str(item.message) for item in alerts],
    )
    return a, b, info, peak, (t1 - t0, t2 - t1)


def worker(folder, method, repeats):
    """The worker gets no future targets. Only the driver evaluates its predictions."""
    import mifsift as ms

    with np.load(folder / "task.npz", allow_pickle=False) as data:
        y = data["y"]
        z = data["logits"]
        groups = data["groups"] if "groups" in data else None
        frame = pd.DataFrame({k: data[k] for k in data.files if k not in ("groups", "y", "logits")})
    a, b, info, peak, timings = transform(ms, method, frame, y, z, groups)
    measurements = [timings]
    for _ in range(repeats - 1):
        x, xt, replay, _, timings = transform(ms, method, frame, y, z, groups)
        assert replay == info
        np.testing.assert_array_equal(x, a)
        np.testing.assert_array_equal(xt, b)
        measurements.append(timings)

    prediction = z[len(y) :].copy()
    if a.shape[1]:
        prediction += fit_score(a, y, b, z[: len(y)])
    np.savez(folder / "prediction.npz", logits=prediction, values=b)
    info.update(
        peak_mib=peak,
        fit_transform_timings=measurements,
        seconds=median(f + t for f, t in measurements),
        prediction_sha256=hashlib.sha256(prediction.astype("<f8").tobytes()).hexdigest(),
    )
    (folder / "meta.json").write_text(json.dumps(info, allow_nan=False))


def run_worker(folder, method, old, repeats):
    env = os.environ.copy()
    if method in OLD and old:
        env["PYTHONPATH"] = str(old.resolve())
    subprocess.run(
        [sys.executable, __file__, "_worker", str(folder), method, str(repeats)],
        env=env,
        check=True,
    )
    result = json.loads((folder / "meta.json").read_text())
    if method in OLD and old:
        assert result["version"] == "0.9.1"
    with np.load(folder / "prediction.npz", allow_pickle=False) as output:
        return result, output["logits"], output["values"]


def evaluate(case, args):
    a, b = case.early, case.end
    y = case.y
    assert 0 < a < b < len(y)
    assert all(len(np.unique(part)) == 2 for part in np.split(y, [a, b]))
    if case.stream:
        t = case.inputs["at"]
        assert t.is_monotonic_increasing and t[a - 1] < t[a] and t[b - 1] < t[b]
    z = fit_score(case.base[:a], y[:a], case.base[a:])
    base_ap = float(average_precision_score(y[b:], z[b - a :]))
    methods = STREAMS if case.stream else RULES
    if args.legacy_only:
        methods = [m for m in methods if m in OLD]
    result = dict(
        dataset=case.name,
        seed=case.seed,
        periods=[a, b - a, len(y) - b],
        positives=[int(part.sum()) for part in np.split(y, [a, b])],
        base_ap=base_ap,
        methods={},
    )
    with TemporaryDirectory(prefix="discovery-") as tmp:
        folder = Path(tmp)
        payload = dict(logits=z, y=y[a:b])
        if case.groups is not None:
            payload["groups"] = case.groups[a:b]
        for name, col in case.inputs.iloc[a:].items():
            payload[name] = col.to_numpy(dtype=str if name == "event" else None)
        np.savez(folder / "task.npz", **payload)
        for method in methods:
            row, prediction, values = run_worker(folder, method, args.old_src, args.repeats)
            ap = float(average_precision_score(y[b:], prediction))
            row.update(ap=ap, delta_ap=ap - base_ap)
            if case.signal is not None:
                # A diagnostic for recovery of the latent mechanism. Never used for selection.
                signal = case.signal[b:]
                matches = []
                for v in values.T:
                    auc = roc_auc_score(signal, np.nan_to_num(v))
                    matches.append(float(max(auc, 1 - auc)))
                row["signal_auc"] = max(matches, default=None)
            result["methods"][method] = row
            print(
                case.name,
                case.seed,
                method,
                len(row["features"]),
                f"{row['seconds']:.3f}s",
                flush=True,
            )
    return result


def summarize(rows):
    results = {}
    for trial in rows:
        results.setdefault(trial["dataset"], []).append(trial)
    out = {}
    for name, group in results.items():
        means = {}
        for method in group[0]["methods"]:
            records = [r["methods"][method] for r in group]
            peaks = [r["peak_mib"] for r in records if r["peak_mib"] is not None]
            means[method] = dict(
                ap=mean(r["ap"] for r in records),
                delta_ap=mean(r["delta_ap"] for r in records),
                seconds=median(r["seconds"] for r in records),
                peak_mib=max(peaks, default=None),
                candidates=mean(r["candidates"] for r in records),
                k=mean(len(r["features"]) for r in records),
            )
        out[name] = dict(base_ap=mean(t["base_ap"] for t in group), methods=means)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".benchmark-data"))
    parser.add_argument("--credit", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--old-src", type=Path, help="Local checkout of MIFSift 0.9.1/src")
    parser.add_argument("--legacy-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least one")
    book, source = handbook()
    cases = [
        credit(args.credit or args.data, args.download),
        book,
        electricity(args.data, args.download),
    ]
    for seed in SEEDS:
        cases.extend([tabular(seed), tabular(seed, True)])
        cases.extend(temporal(seed, mode) for mode in ("ordered", "shifted", "null_stream"))
    trials = [evaluate(case, args) for case in cases]
    report = dict(
        packages=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            pandas=pd.__version__,
            sklearn=sklearn.__version__,
            catboost=catboost.__version__,
        ),
        simulator=source,
        repeats=args.repeats,
        catboost=SCORES,
        k=K,
        windows=WINDOWS,
        rule_budget=BUDGET,
        pattern_budget=PATTERN_BUDGET,
        trials=trials,
        summary=summarize(trials),
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        if sys.argv[1:2] == ["_worker"]:
            worker(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
        else:
            main()
