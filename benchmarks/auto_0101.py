"""Compare selectors against the same independent, chronologically later period."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from time import perf_counter

import catboost
import numpy as np
import pandas as pd
import sklearn
from compare_versions import load_data
from discovery_0100 import SCORES, rss
from discovery_data import credit, electricity, handbook, tabular, temporal
from graphs_0101 import CUT, stream
from segments_091 import CLIENTS, TRAIN
from segments_091 import stream as channels
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import mifsift as ms

MODES = ("classic", "mrmr", "quick", "light", "medium", "heavy")


def datasets(folder, download):
    for case in [credit(folder, download), electricity(folder, download), handbook()[0]]:
        yield case.name, 0, case.inputs, case.y, case.end
    for name in ("bank", "ozone"):
        x, target, _ = load_data(folder, name, download)
        yield name, 0, x, target, len(x) * 4 // 5
    for seed in (19, 29):
        for case in [
            tabular(seed),
            temporal(seed, "ordered"),
            temporal(seed, "shifted"),
            temporal(seed, "null_stream"),
        ]:
            yield case.name, seed, case.inputs, case.y, case.end
        graph = stream("paths", seed).drop(columns="known")
        y = graph.pop("fraud")
        yield "paths", seed, graph, y.to_numpy(), CUT
        journal, labels, _ = channels(seed)
        x = journal.rename(columns={"client": "entity", "channel": "event", "amount": "value"})
        yield "matching", seed, x, labels["matching"], CLIENTS * TRAIN


def reference(train, y, future, mode):
    """Previous public selectors, with numeric windows for logs and no future fitting."""
    keys = (
        ["entity", "at"]
        if "entity" in train
        else ["customer", "device", "at"]
        if "customer" in train
        else []
    )
    a = train.drop(columns=keys)
    b = future.drop(columns=keys)
    if keys:
        source = "value" if "entity" in train else "amount"
        op = ms.SequenceSelector(
            [source],
            entity=keys[0],
            time="at",
            windows=[1, 5, 10, 20],
            aggregations=["last", "mean", "max", "std", "trend"],
            top_k=6,
            method="mi",
            device="cpu",
        ).fit(train, y)
        a = pd.concat([a, op.transform(train)], axis=1)
        b = pd.concat([b, op.transform(future, context=train)], axis=1)
    if mode == "quick":
        names = ms.quick_select(a, y, top_k=6, device="cpu")
    elif mode == "classic":
        report = ms.select(a, y, method=["mi", "anova"], top_k=4, device="cpu")
        names = report[report.selected].feature.drop_duplicates().tolist()
    else:
        report = ms.select(a, y, method="mrmr", top_k=6, device="cpu")
        names = report[report.selected].feature.tolist()
    return a[names], b[names], {}


def evaluate(frame, y, n, mode):
    early, future = frame.iloc[:n], frame.iloc[n:]
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always", ms.UnconfirmedSelectionWarning)
        start = perf_counter()
        if mode in MODES[:3]:
            a, b, extra = reference(early, y[:n], future, mode)
        else:
            op = ms.auto_select(early, y[:n], effort=mode)
            a = op.transform(early)
            b = op.transform(future)
            win = op.trials_.loc[op.trials_.winner]
            extra = dict(
                trials=len(op.trials_),
                stage=None if win.empty else win.iloc[0].stage,
                decision=op.audit_.iloc[0].decision,
                sample=op.sample_,
            )
        seconds = perf_counter() - start
        peak = rss()
        if mode not in MODES[:3]:
            pd.testing.assert_frame_equal(b.iloc[:128], op.transform(future.iloc[:128]))
    assert (
        a.index.equals(early.index) and b.index.equals(future.index) and a.columns.equals(b.columns)
    )
    categories = [c for c in a if not pd.api.types.is_numeric_dtype(a[c])]
    if len(a.columns):
        model = catboost.CatBoostClassifier(**SCORES).fit(a, y[:n], cat_features=categories)
        pred = model.predict_proba(b, thread_count=2)[:, 1]
    else:
        pred = np.full(len(b), y[:n].mean())
    return dict(
        ap=float(average_precision_score(y[n:], pred)),
        seconds=round(seconds, 5),
        peak_mib=peak,
        features=list(a),
        provisional=any(issubclass(w.category, ms.UnconfirmedSelectionWarning) for w in seen),
        **extra,
    )


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".benchmark-data"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = dict(
        python=platform.python_version(),
        mifsift=ms.__version__,
        catboost=catboost.__version__,
        pandas=pd.__version__,
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        model=SCORES,
        trials=[],
    )
    with tempfile.TemporaryDirectory() as folder:
        f = Path(folder) / "sample.csv"
        for name, seed, x, y, n in datasets(args.data, args.download):
            x.assign(target=y).to_csv(f, index=False)
            row = dict(
                dataset=name,
                seed=seed,
                train=n,
                test=len(y) - n,
                positives=int(y[n:].sum()),
                methods={},
            )
            for mode in MODES:
                # One process per run makes peak RSS comparable.
                result = subprocess.check_output(
                    [sys.executable, __file__, "_worker", str(f), str(n), mode], text=True
                )
                r = row["methods"][mode] = json.loads(result)
                print(name, seed, mode, round(r["ap"], 5), r["seconds"], r["peak_mib"], flush=True)
            results["trials"].append(row)
            args.output.write_text(
                json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        if sys.argv[1:2] == ["_worker"]:
            data = pd.read_csv(sys.argv[2], float_precision="round_trip")
            if "at" in data:
                data["at"] = pd.to_datetime(data["at"])
            target = data.pop("target").to_numpy(dtype=np.int8)
            print(
                json.dumps(evaluate(data, target, int(sys.argv[3]), sys.argv[4]), allow_nan=False)
            )
        else:
            run()
