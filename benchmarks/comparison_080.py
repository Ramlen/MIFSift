"""Evaluate the frozen default, independent classic rankings and an opt-in tournament."""

import argparse
import json
import warnings
import zipfile
from pathlib import Path
from statistics import median
from time import perf_counter

import compare_versions as bench
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

import mifsift as ms

SOURCES = {
    "spam": (
        "spambase.zip",
        "https://archive.ics.uci.edu/static/public/94/spambase.zip",
        "813ac1df8effac70463c09c9c4b11e8803eefcab54771af66150852bcdcd1636",
    )
}
SOURCES.update(
    {
        "qsar": (
            "qsar254.zip",
            "https://archive.ics.uci.edu/static/public/254/qsar+biodegradation.zip",
            "b5f7cf1b05564d94d65265a9a4aeae5fffcd15b8d3bcafe4225a8827d7ae08ac",
        ),
        "htru2": (
            "htru2.zip",
            "https://archive.ics.uci.edu/static/public/372/htru2.zip",
            "ba442c076dd22a8952700f26e38499fc1806037dcf7bea0e125e6bfba393f379",
        ),
        "ionosphere": (
            "ionosphere.zip",
            "https://archive.ics.uci.edu/static/public/52/ionosphere.zip",
            "4d218ece62756c99659011a13052d06464f13cb2b3d0410ce2aef16de1403860",
        ),
        "magic": (
            "magic.zip",
            "https://archive.ics.uci.edu/static/public/159/magic+gamma+telescope.zip",
            "252e0a78333c108d0ea54537b61154aa781e95a15675e65ddf9b76993617191d",
        ),
    }
)
DATASETS = (*bench.DATASETS, "spam", "wdbc", "ionosphere", "magic", "htru2", "qsar")
BASE = (*bench.CLASSIC, "quick_070", "all")
NEW = ("quick_080", "ks", "recommend", "tuned")
POLICY = ("mi", "mrmr", "jmi", "anova", "sklearn_mi", "extra_trees", "ks")


def folds(name, folder, download):
    if name in bench.DATASETS:
        x, y, clock = bench.load_data(folder, name, download)
        cuts = bench.original.boundaries(clock, [0.4, 0.6, 0.8, 1.0])
        for a, b in zip(cuts, cuts[1:]):
            yield x.iloc[:a], y[:a], x.iloc[a:b], y[a:b], clock[:a], None
        return
    if name in SOURCES:
        filename, n, width, event = {
            "htru2": ("HTRU_2.csv", 17898, 8, 1),
            "qsar": ("biodeg.csv", 1055, 41, "RB"),
            "spam": ("spambase.data", 4601, 57, 1),
            "ionosphere": ("ionosphere.data", 351, 34, "b"),
            "magic": ("magic04.data", 19020, 10, "h"),
        }[name]
        path = bench.original.source(folder, name, download, files=SOURCES)
        with zipfile.ZipFile(path) as raw:
            frame = pd.read_csv(raw.open(filename), header=None, sep=";" if name == "qsar" else ",")
        assert frame.shape == (n, width + 1)
        y = (frame.pop(width) == event).to_numpy(dtype=int)
        x = frame.add_prefix("f")
    else:
        x, y = load_breast_cancer(as_frame=True, return_X_y=True)
        y = 1 - y.to_numpy()
    # Protect identical vectors, including those with conflicting labels.
    groups = pd.factorize(pd.util.hash_pandas_object(x, index=False))[0]
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    for tr, va in outer.split(x, y, groups):
        assert not np.intersect1d(groups[tr], groups[va]).size
        yield x.iloc[tr].reset_index(drop=True), y[tr], x.iloc[va], y[va], None, groups[tr]


def choose(x, y, clock, groups, name):
    if name == "all" or name in bench.CLASSIC:
        return bench.run_method(x, y, clock, name)
    opt = dict(top_k=5, random_state=42, device="cpu")
    if name == "ks":
        table = ms.select(x, y, method="ks", **opt)
        return table.loc[table.selected, "feature"].tolist(), {}
    if clock is not None:
        a, b = bench.original.boundaries(clock, [0.6, 0.8])
        opt["split"] = tuple(np.split(np.arange(len(y)), [a, b]))
    else:
        opt.update(chronological=False, groups=groups)
    if name.startswith("quick"):
        r = ms.quick_select(x, y, return_report=True, **opt)
    elif name == "recommend":
        if clock is not None:
            opt.update(
                groups=np.r_[0, np.cumsum(clock[1:] != clock[:-1])],
                cv=bench.cv_parts(clock[:a], y[:a]),
            )
        r = ms.recommend(x, y, **opt)
    elif clock is not None:
        r = ms.recommend(
            x,
            y,
            method=POLICY,
            strategy="tournament",
            elimination=True,
            groups=np.r_[0, np.cumsum(clock[1:] != clock[:-1])],
            cv=bench.cv_parts(clock[:a], y[:a]),
            final_model="catboost",
            **opt,
        )
    else:
        # Without a time axis use disjoint groups and subset search.
        r = ms.recommend(x, y, method=POLICY, strategy="search", final_model="catboost", **opt)
    audit = r.audit.iloc[0]
    return r.features_to_add, dict(
        winner=audit.winner,
        decision=audit.decision,
        fallback=bool(audit.fallback),
        audit_gain=float(audit.gain),
        proposal=r.selected_features,
        screen_n=int(audit.n_screen),
    )


def measure(names, methods, folder, download, repeat):
    for name in names:
        for i, (x, y, xt, yt, clock, groups) in enumerate(folds(name, folder, download), 1):
            for m in methods:
                times = []
                prev = None
                for j in range(repeat):
                    start = perf_counter()
                    cols, details = choose(x, y, clock, groups, m)
                    times.append(perf_counter() - start if m != "all" else 0.0)
                    if j:
                        assert (cols, details) == prev
                    prev = cols, details
                assert len(cols) == len(set(cols)) and (m == "all" or len(cols) <= 5)
                pred = bench.original.predict(x, y, xt, cols)
                ap = float(average_precision_score(yt, pred))
                print(
                    name,
                    i,
                    m,
                    round(ap, 5),
                    round(median(times), 3),
                    cols if m != "all" else "",
                    flush=True,
                )
                yield dict(
                    dataset=name,
                    fold=i,
                    method=m,
                    version=ms.__version__,
                    train_n=len(y),
                    test_n=len(yt),
                    positives=int(yt.sum()),
                    features=cols,
                    k=len(cols),
                    ap=ap,
                    auc=float(roc_auc_score(yt, pred)),
                    seconds=median(times),
                    runtimes=times,
                    **details,
                )


def merge(files):
    keys = [
        (ds, i, m)
        for ds in DATASETS
        for i in range(1, 4 if ds in bench.DATASETS else 6)
        for m in (*BASE, *NEW)
    ]
    items = [r for p in files for r in json.loads(p.read_text())]
    rows = {(r["dataset"], r["fold"], r["method"]): r for r in items}
    assert len(rows) == len(items) and set(rows) == set(keys)
    for ds, i, m in keys:
        v = rows[ds, i, m]
        assert v["version"] in (("0.7.0",) if m in BASE else ("0.8.0", "0.8.1"))
        assert all(v[k] == rows[ds, i, "all"][k] for k in ("train_n", "test_n", "positives"))
        yield v


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path(".benchmark-data"))
    p.add_argument("--download", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    p.add_argument("--merge", nargs="+", type=Path)
    p.add_argument("--methods", nargs="+")
    a = p.parse_args()
    defaults = {"0.7.0": BASE, "0.8.0": NEW, "0.8.1": NEW}[ms.__version__]
    if a.repeat < 1 or a.methods and not set(a.methods).issubset(defaults):
        p.error("Check method names and version")
    with threadpool_limits(limits=2), warnings.catch_warnings():
        warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
        rows = (
            merge(a.merge)
            if a.merge
            else measure(a.datasets, a.methods or defaults, a.data, a.download, a.repeat)
        )
        a.output.write_text(json.dumps(list(rows), indent=2, allow_nan=False) + "\n")
