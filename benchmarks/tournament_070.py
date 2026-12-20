"""Measure selection only. Run once per installed version then merge the two files."""

import argparse
import json
import warnings
from pathlib import Path
from statistics import median
from time import perf_counter

import compare_versions as bench
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

import mifsift as ms

VERSIONS = {
    "0.6.0": ("prior", *bench.CLASSIC, "quick_060", "tournament_060", "all"),
    "0.7.0": ("quick_070", "tournament_070", "elimination_070"),
}
ORDER = (
    "prior",
    *bench.CLASSIC,
    "quick_060",
    "quick_070",
    "tournament_060",
    "tournament_070",
    "elimination_070",
    "all",
)


def choose(x, y, clock, name):
    if name in ("prior", "all", *bench.CLASSIC):
        return bench.run_method(x, y, clock, name)
    a, b = bench.original.boundaries(clock, [0.6, 0.8])
    opts = dict(
        device="cpu",
        top_k=bench.K,
        random_state=bench.SEED,
        split=tuple(np.split(np.arange(len(y)), [a, b])),
    )
    if name.startswith("quick_"):
        result = ms.quick_select(x, y, return_report=True, **opts)
    else:
        if name == "elimination_070":
            opts["elimination"] = True
        result = ms.recommend(
            x,
            y,
            strategy="tournament",
            final_model="catboost",
            groups=np.r_[0, np.cumsum(clock[1:] != clock[:-1])],
            cv=bench.cv_parts(clock[:a], y[:a]),
            **opts,
        )
    audit = result.audit.iloc[0]
    return result.features_to_add, dict(
        proposed=result.selected_features,
        winner=audit.winner,
        fallback=bool(audit.fallback),
        audit_status=audit.get("quick_reason", audit.status),
        audit_gain=float(audit.gain),
        windows=int(audit.time_windows),
        n_eliminated=int(audit.get("n_eliminated", 0)),
        n_subsets=int(audit.n_subsets_evaluated),
    )


def measure(folder, download, methods, repeat):
    for ds in bench.DATASETS:
        x, y, clock = bench.load_data(folder, ds, download)
        cuts = bench.original.boundaries(clock, [0.4, 0.6, 0.8, 1.0])
        for fold, (i, j) in enumerate(zip(cuts, cuts[1:]), 1):
            train = x.iloc[:i]
            for name in methods:
                seconds = []
                previous = reference = None
                for rep in range(repeat):
                    start = perf_counter()
                    cols, detail = choose(train, y[:i], clock[:i], name)
                    seconds.append(perf_counter() - start if name not in ("prior", "all") else 0)
                    if rep:
                        assert cols == previous and detail == reference
                    previous, reference = cols, detail
                assert len(cols) <= bench.K or name == "all"
                assert len(set(cols)) == len(cols)
                pred = bench.original.predict(train, y[:i], x.iloc[i:j], cols)
                row = dict(
                    dataset=ds,
                    fold=fold,
                    method=name,
                    train_n=i,
                    test_n=j - i,
                    positives=int(y[i:j].sum()),
                    k=len(cols),
                    features=cols,
                    ap=float(average_precision_score(y[i:j], pred)),
                    auc=float(roc_auc_score(y[i:j], pred)),
                    seconds=median(seconds),
                    runtimes=seconds,
                    version=ms.__version__,
                    **detail,
                )
                print(
                    ds,
                    fold,
                    name,
                    round(row["ap"], 6),
                    round(row["seconds"], 3),
                    detail.get("winner"),
                    flush=True,
                )
                yield row


def merge(paths):
    rows = [r for p in paths for r in json.loads(p.read_text())]
    keyed = {(r["dataset"], r["fold"], r["method"]): r for r in rows}
    expected = [(ds, f, m) for ds in bench.DATASETS for f in (1, 2, 3) for m in ORDER]
    if set(expected) != set(keyed) or len(expected) != len(rows):
        raise ValueError("Missing or repeated benchmark cell")
    for key in expected:
        row = keyed[key]
        ref = keyed[key[0], key[1], "prior"]
        assert row["method"] in VERSIONS[row["version"]]
        assert all(row[k] == ref[k] for k in ("train_n", "test_n", "positives"))
        yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path(".benchmark-data"))
    p.add_argument("--download", action="store_true")
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--methods", nargs="+")
    p.add_argument("--merge", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    opt = p.parse_args()
    defaults = VERSIONS[ms.__version__]
    if opt.repeat < 1 or (opt.methods and not set(opt.methods).issubset(defaults)):
        p.error("Check the installed version, method list and repeat count")
    with threadpool_limits(limits=2), warnings.catch_warnings():
        warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
        data = (
            merge(opt.merge)
            if opt.merge
            else measure(opt.data, opt.download, opt.methods or defaults, opt.repeat)
        )
        opt.output.write_text(json.dumps(list(data), indent=2, allow_nan=False) + "\n")
