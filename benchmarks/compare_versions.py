"""Run in separate processes with mifsift 0.5.0 or 0.6.0 on the import path."""

import argparse
import io
import json
import warnings
import zipfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import public_data as original
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

import mifsift as ms

FILES = {
    "electricity": (
        "electricity.arff",
        "https://openml.org/data/v1/download/2419/electricity.arff",
        "2d86fbc74c69a5c04bcde0119bce280dd6d8efa0115987edc75b77ccf024d7f2",
    ),
    "ozone": (
        "ozone.zip",
        "https://archive.ics.uci.edu/static/public/172/ozone+level+detection.zip",
        "b0ff07fc723325743441dac8239ed1de6c9e1410afc40cb50cc273bd4b359325",
    ),
}
DATASETS = ("creditcard", "bank", "electricity", "ozone")
CLASSIC = ("anova", "sklearn_mi", "extra_trees")
ORDER = (
    "prior",
    *CLASSIC,
    "mi",
    "jmi",
    "mrmr_050",
    "mrmr",
    "quick_050",
    "quick",
    "recommend_050",
    "recommend",
    "auto",
    "custom",
    "tournament",
    "all",
)
OLD = ("prior", *CLASSIC, "mrmr_050", "quick_050", "recommend_050", "all")
NEW = ("mi", "jmi", "mrmr", "quick", "recommend", "auto", "custom", "tournament")
K, SEED = original.K, original.SEED


def load_data(folder, name, download=False):
    if name not in FILES:
        return original.load_data(folder, name, download)
    path = original.source(folder, name, download, files=FILES)
    if name == "electricity":
        market = ["nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]
        df = pd.read_csv(path, comment="@", names=["date", "day", "period", *market, "label"])
        # The supplied numeric date wraps around. File order has 48 slots per day.
        periods = df.period.to_numpy().reshape(-1, 48)
        assert np.all(periods == periods[0]) and np.all(np.diff(periods[0]) > 0)
        block = np.arange(len(df)) // 48
        y = df.label.eq("UP").to_numpy(np.int8)
        x = df[["day", "period"]].copy()
        x["day"] = x.day.astype(str)
        for col in market:
            x[col + "_lag1"] = df[col].shift(1)
        assert len(y) == 45312 and y.sum() == 19237
        return x.iloc[1:].reset_index(drop=True), y[1:], block[1:]
    with zipfile.ZipFile(path) as raw:
        names = [
            s.split(":")[0] for s in raw.read("eighthr.names").decode().splitlines() if ":" in s
        ][1:]
        df = pd.read_csv(
            io.BytesIO(raw.read("eighthr.data")), names=names + ["label"], na_values=["?"]
        )
    block = pd.to_datetime(df.pop("Date"), format="%m/%d/%Y")
    y = df.pop("label").to_numpy(np.int8)
    assert block.is_monotonic_increasing and block.is_unique
    assert df.shape == (2534, 72) and y.sum() == 160 and df.isna().sum().sum() == 14937
    return df, y, block.to_numpy()


def cv_parts(block, y):
    edges = original.boundaries(block, [0.25, 0.5, 0.75, 1.0])
    # Merge a classless validation period with its successor on discovery only.
    start = edges[0]
    folds = []
    for end in edges[1:]:
        if not 0 < y[:start].sum() < start:
            start = end
            continue
        if 0 < y[start:end].sum() < end - start:
            folds.append((np.arange(start), np.arange(start, end)))
            start = end
    if not folds:
        raise ValueError("No valid discovery split")
    return folds


def run_method(x, y, clock, method):
    if method in ("prior", "all"):
        return ([] if method == "prior" else list(x)), {}
    if method in CLASSIC:
        # Only the classical baselines require explicit imputation on Ozone.
        if x.isna().any().any():
            x = x.fillna(x.median(numeric_only=True)).fillna(0)
        return original.standard(x, y, method), {}
    algo = method.removesuffix("_050")
    if algo in ("mrmr", "mi", "jmi", "lib_anova", "lib_sklearn_mi", "lib_extra_trees"):
        table = ms.select(
            x, y, method=algo.removeprefix("lib_"), top_k=K, device="cpu", random_state=SEED
        )
        return table.loc[table.selected, "feature"].tolist(), {}
    a, b = original.boundaries(clock, [0.6, 0.8])
    args = dict(
        top_k=K, device="cpu", random_state=SEED, split=tuple(np.split(np.arange(len(y)), [a, b]))
    )
    if algo == "quick":
        result = ms.quick_select(x, y, return_report=True, **args)
    else:
        if algo == "tournament":
            # Rolling refits must not learn from the first rows of the same time block.
            groups = np.r_[0, np.cumsum(clock[1:] != clock[:-1])]
            args.update(strategy="tournament", final_model="catboost", groups=groups)
        elif algo == "custom":
            args.update(
                method=("mi", "sklearn_mi", "anova", "jmi", "raw_ap", "newton"),
                final_model="catboost",
                shortlist_size=8,
                config=ms.Config(iterations=40, depth=5, learning_rate=0.1),
            )
        elif algo == "recommend":
            args.update(final_model="boost")
        elif algo != "auto":
            raise ValueError(f"Unknown selector: {algo}")
        result = ms.recommend(x, y, cv=cv_parts(clock[:a], y[:a]), **args)
    r = result.audit.iloc[0]
    return result.features_to_add, dict(
        proposed=result.selected_features,
        audit_gain=float(r.gain),
        audit_status=r.get("quick_reason", r.status),
        fallback=bool(r.get("fallback", False)),
        winner=r.get("winner", None),
        windows=int(r.get("time_windows", 1)),
    )


def run(folder, name, methods, download):
    x, y, clock = load_data(folder, name, download)
    cuts = original.boundaries(clock, [0.4, 0.6, 0.8, 1.0])
    for fold, (i, j) in enumerate(zip(cuts, cuts[1:]), 1):
        assert clock[i - 1] != clock[i]
        for method in methods:
            start = perf_counter()
            context = warnings.catch_warnings()
            with context:
                if hasattr(ms, "UnconfirmedSelectionWarning"):
                    warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
                selected, extra = run_method(x.iloc[:i], y[:i], clock[:i], method)
            elapsed = 0.0 if method in ("prior", "all") else perf_counter() - start
            assert len(set(selected)) == len(selected) and set(selected) <= set(x)
            assert len(selected) <= K or method == "all"
            pred = original.predict(x.iloc[:i], y[:i], x.iloc[i:j], selected)
            row = dict(
                dataset=name,
                fold=fold,
                method=method,
                train_n=i,
                test_n=j - i,
                positives=int(y[i:j].sum()),
                k=len(selected),
                ap=float(average_precision_score(y[i:j], pred)),
                auc=float(roc_auc_score(y[i:j], pred)),
                seconds=elapsed,
                features=selected,
                version=ms.__version__,
                **extra,
            )
            print(
                name,
                fold,
                method,
                round(row["ap"], 5),
                round(elapsed, 3),
                selected,
                extra,
                flush=True,
            )
            yield row


def merge(paths):
    rows = [row for path in paths for row in json.loads(path.read_text())]
    keyed = {(r["dataset"], r["fold"], r["method"]): r for r in rows}
    if len(keyed) != len(rows):
        raise ValueError("Duplicate observations")
    required = (*ORDER, *("lib_" + m for m in CLASSIC))
    expected = {(ds, f, m) for ds in DATASETS for f in (1, 2, 3) for m in required}
    if set(keyed) != expected:
        raise ValueError(f"Unexpected or missing observations: {set(keyed) ^ expected}")
    for r in rows:
        wanted = "0.5.0" if r["method"] in OLD else "0.6.0"
        if r["version"] != wanted:
            raise ValueError(f"{r['method']} requires mifsift {wanted}")
    for ds in DATASETS:
        for fold in (1, 2, 3):
            block = [keyed[ds, fold, m] for m in ORDER]
            assert len({(r["train_n"], r["test_n"], r["positives"]) for r in block}) == 1
            for m in CLASSIC:
                base, lib = keyed[ds, fold, m], keyed[ds, fold, "lib_" + m]
                assert base["features"] == lib["features"], (
                    ds,
                    fold,
                    m,
                    base["features"],
                    lib["features"],
                )
                assert abs(base["ap"] - lib["ap"]) < 1e-10
                base["library_seconds"] = lib["seconds"]
            yield from block


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".benchmark-data"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--merge", type=Path, nargs="+")
    parser.add_argument("--methods", nargs="+")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.merge:
            records = list(merge(args.merge))
        else:
            methods = (
                args.methods
                or {
                    "0.5.0": OLD,
                    "0.6.0": NEW + ("lib_anova", "lib_sklearn_mi", "lib_extra_trees"),
                }[ms.__version__]
            )
            records = [
                r for name in args.datasets for r in run(args.data, name, methods, args.download)
            ]
        args.output.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
