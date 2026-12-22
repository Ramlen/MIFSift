"""Paired automatic selection benchmarks with explicit generation accounting.

Run from the root of the source tree, with CatBoost installed.

    python benchmarks/auto_0106.py --baseline .baseline --candidate src --data .benchmark-data --download --output results --jobs 4

Both packages are frozen before benchmarking. Each pair uses a shared CSV and
runs sequentially in two fresh processes. Separate tasks can run in parallel.
The independent test labels are visible only to the external evaluator.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import tempfile
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import catboost
import numpy as np
import pandas as pd
import scipy
import sklearn
from auto_0103 import EFFORTS, snapshot
from auto_0104 import datasets as previous
from auto_0104 import prepare_csv, worker
from discovery_0100 import SCORES, rss
from generation_0104 import SEEDS, TRAIN, sample
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

VERSIONS = ("0.10.5", "0.10.6")
SERIES = (
    "auto_0106",
    "redundancy_0106",
    "redundancy_0106_independent",
    "redundancy_0106_new",
    "generation_0106",
)
CONTROLS = ("product", "parity", "univariate")


def datasets(group, data, download):
    if group == "generation_0106":
        for seed in SEEDS:
            for case in CONTROLS:
                x, y = sample(case, seed)
                yield case, seed, x, y, TRAIN
    else:
        yield from previous(group.replace("0106", "0104"), data, download)


# Inputs deliberately generated as irrelevant. Empty sets mean no independent
# distractors were planted. A missing entry means the noise support is unknown.
_DISTRACTORS = {
    "conjunction": set("defgh") | {f"noise{i}" for i in range(4)},
    "ordered": {"value"},
    "shifted": {"event"},
    "matching": {"fee"},
    "paths": set(),
    "null_stream": {"event", "value"},
    "product": {"c", "d"},
    "univariate": {"b", "c", "d"},
    "parity": set(),
    **{k: {f"noise{i}" for i in range(10)} for k in ("duplicates", "crossing", "vif_categories")},
}


def _inputs(selector):
    """Trace feature recipes, including both value and condition of an event window."""
    families = selector.report_.set_index("feature").source
    result = {}
    for name in selector.selected_features_:
        family = families[name]
        if family == "input":
            result[name] = [name]
            continue
        key = name.removeprefix(family + "__")
        row = selector.generation_[family].set_index("feature").loc[key]
        fields = set()
        for col in ("sources", "source", "sequence", "segment_by"):
            value = row.get(col)
            if isinstance(value, str):
                fields.add(value)
            elif isinstance(value, (tuple, list)):
                fields.update(value)
        result[name] = sorted(fields)
    return result


def noise_diagnostics(selector, case, frame):
    """Count outputs separately from unique raw variables used to construct them."""
    if case not in _DISTRACTORS:
        return {}
    risks = _DISTRACTORS[case]
    assert risks <= set(frame)
    origins = _inputs(selector)
    assert list(origins) == selector.selected_features_
    touched = set()
    raw = generated = mixed = 0
    for name, columns in origins.items():
        parents = set(columns)
        assert parents and parents <= set(frame)
        touched.update(parents & risks)
        if name in risks:
            raw += 1
        elif parents <= risks:
            generated += 1
        elif parents & risks:
            mixed += 1
    return dict(
        sources=origins,
        noise_raw=raw,
        noise_generated=generated,
        noise_mixed=mixed,
        noise_inputs=sorted(touched),
    )


def evaluate(path, n, effort, version):
    """Use historical timing boundaries. Read diagnostics only after the peak RSS sample."""
    import mifsift as ms

    if ms.__version__ != version:
        raise RuntimeError(f"Expected {version}, imported {ms.__version__} from {ms.__file__}")
    data = pd.read_csv(path, float_precision="round_trip")
    if "at" in data:
        data["at"] = pd.to_datetime(data["at"])
    y = data.pop("target").to_numpy(dtype=np.int8)
    early, future = data.iloc[:n], data.iloc[n:]
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always", ms.UnconfirmedSelectionWarning)
        start = perf_counter()
        selector = ms.auto_select(early, y[:n], effort=effort)
        train = selector.transform(early)
        test = selector.transform(future)
        seconds = perf_counter() - start
        peak = rss()
        pd.testing.assert_frame_equal(test.iloc[:128], selector.transform(future.iloc[:128]))
    if peak is None:
        raise RuntimeError("The benchmark requires process peak RSS via resource.getrusage")
    assert train.index.equals(early.index) and test.index.equals(future.index)
    assert train.columns.equals(test.columns)
    if len(train.columns):
        cats = [c for c in train if not pd.api.types.is_numeric_dtype(train[c])]
        model = catboost.CatBoostClassifier(**SCORES).fit(train, y[:n], cat_features=cats)
        pred = model.predict_proba(test, thread_count=2)[:, 1]
    else:
        pred = np.full(len(test), y[:n].mean())
    result = dict(
        ap=float(average_precision_score(y[n:], pred)),
        seconds=round(seconds, 5),
        peak_mib=peak,
        features=list(train),
        provisional=any(issubclass(w.category, ms.UnconfirmedSelectionWarning) for w in seen),
        decision=selector.audit_.iloc[0].decision,
        used_rows=selector.sample_["used_rows"],
    )
    selected = selector.report_.loc[selector.report_.selected, "source"]
    result.update(
        generators=len(selector.generation_),
        families=list(selector.generation_),
        generated=int((selected != "input").sum()),
    )
    case = Path(path).stem.rsplit("-", 1)[0]
    result.update(noise_diagnostics(selector, case, data))
    plan = getattr(selector, "generation_plan_", None)
    if plan is not None:
        skipped = plan.action.eq("skip")
        result.update(
            scheduled=len(plan),
            skipped=int(skipped.sum()),
            skip_reasons=dict(Counter(plan.loc[skipped, "reason"])),
            skipped_families=plan.loc[skipped, "family"].tolist(),
        )
    return result


def compare(root, path, index, row, repeats):
    """Run each matched pair in order. Schedule only different datasets concurrently."""
    for j, effort in enumerate(EFFORTS):
        pair = row["methods"][effort] = {version: [] for version in VERSIONS}
        for rep in range(repeats):
            for version in VERSIONS[::-1] if (index + j + rep) % 2 else VERSIONS:
                result = worker(root, version, path, row["train"], effort, __file__)
                pair[version].append(result)
                print(
                    row["dataset"],
                    row["seed"],
                    effort,
                    rep + 1,
                    version,
                    round(result["ap"], 6),
                    len(result["features"]),
                    result["seconds"],
                    result["peak_mib"],
                    flush=True,
                )
    return row


def summarize(rows):
    report = {}
    for effort in EFFORTS:
        pairs = [row["methods"][effort] for row in rows]
        stats = report[effort] = {}
        for version in VERSIONS:
            groups = [pair[version] for pair in pairs]
            stats[version] = dict(
                ap=mean(mean(r["ap"] for r in g) for g in groups),
                features=mean(mean(len(r["features"]) for r in g) for g in groups),
                seconds=median(median(r["seconds"] for r in g) for g in groups),
                peak_mib=median(median(r["peak_mib"] for r in g) for g in groups),
            )
        delta = [
            mean(r["ap"] for r in pair[VERSIONS[1]]) - mean(r["ap"] for r in pair[VERSIONS[0]])
            for pair in pairs
        ]
        stats["wins"] = sum(x > 1e-12 for x in delta)
        stats["losses"] = sum(x < -1e-12 for x in delta)
        stats["ties"] = len(pairs) - stats["wins"] - stats["losses"]
    return report


def run():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=Path("src"))
    parser.add_argument("--data", type=Path, default=Path(".benchmark-data"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--series", nargs="+", choices=SERIES, default=SERIES)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    args.output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        sources = {
            v: snapshot(source, root / v)
            for v, source in zip(VERSIONS, (args.baseline, args.candidate))
        }
        sys.path.insert(0, str(root / VERSIONS[0]))
        metadata = dict(
            python=platform.python_version(),
            platform=platform.system(),
            architecture=platform.machine(),
            catboost=catboost.__version__,
            pandas=pd.__version__,
            sklearn=sklearn.__version__,
            numpy=np.__version__,
            scipy=scipy.__version__,
            model=SCORES,
            source_sha256=sources,
            jobs=args.jobs,
        )
        for group in args.series:
            repeats = 2 if group == "auto_0106" else 1
            cases = []
            for name, seed, x, y, n in datasets(group, args.data, args.download):
                path = root / f"{name}-{seed}.csv"
                digest = prepare_csv(path, x, y)
                row = dict(
                    dataset=name,
                    seed=seed,
                    train=n,
                    test=len(y) - n,
                    columns=x.shape[1],
                    positives=int(y[n:].sum()),
                    csv_sha256=digest,
                    methods={},
                )
                cases.append((path, row))
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                tasks = {
                    pool.submit(compare, root, path, i, row, repeats): i
                    for i, (path, row) in enumerate(cases)
                }
                complete = {}
                for future in as_completed(tasks):
                    complete[tasks[future]] = future.result()
                    trials = [complete[k] for k in sorted(complete)]
                    summary = summarize(trials)
                    if group == "generation_0106":
                        summary = {
                            k: summarize([r for r in trials if r["dataset"] == k])
                            for k in CONTROLS
                            if any(r["dataset"] == k for r in trials)
                        }
                    report = dict(**metadata, repeats=repeats, trials=trials, summary=summary)
                    (args.output / f"{group}.json").write_text(
                        json.dumps(report, indent=2, allow_nan=False) + "\n"
                    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        if sys.argv[1:2] == ["_worker"]:
            print(json.dumps(evaluate(sys.argv[2], int(sys.argv[3]), *sys.argv[4:])))
        else:
            run()
