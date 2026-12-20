"""Chronological outer evaluation on two public classification datasets.

Run with the catboost extra. See docs/BENCHMARK.md for sources and interpretation.
No downloaded data is packaged or uploaded.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from mifsift import quick_select, recommend, select

FILES = {
    "creditcard": (
        "creditcard.arff",
        "https://openml.org/data/v1/download/1673544/creditcard.arff",
        "fdaf12730dc1fc426f318b71349f24f5c5fd00aa1152940be7e7509ae3d89d2a",
    ),
    "bank": (
        "bank.zip",
        "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
        "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4",
    ),
}
METHODS = (
    "prior",
    "anova",
    "sklearn_mi",
    "extra_trees",
    "mi",
    "mrmr",
    "jmi",
    "quick",
    "recommend",
    "all",
)
K, SEED = 5, 42


def source(folder, name, download, *, files=FILES):
    file, url, expected = files[name]
    path = folder / file
    if not path.exists() and download:
        folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=180) as src, tmp.open("wb") as stream:
            shutil.copyfileobj(src, stream)
    else:
        tmp = path
    digest = hashlib.sha256()
    with tmp.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected input file: {tmp}. Check the source before proceeding.")
    if tmp != path:
        tmp.replace(path)
    return path


def load_data(folder, name, download=False):
    path = source(folder, name, download)
    if name == "creditcard":
        names = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]
        df = pd.read_csv(path, comment="@", names=names, quotechar="'")
        df = df.sort_values("Time", kind="stable", ignore_index=True)
        y = df.pop("Class").to_numpy(dtype=np.int8)
        block = df.pop("Time").to_numpy()
        assert (len(df), len(df.columns), y.sum()) == (284807, 29, 492)
    else:
        with zipfile.ZipFile(path) as outer:
            with zipfile.ZipFile(io.BytesIO(outer.read("bank-additional.zip"))) as inner:
                with inner.open("bank-additional/bank-additional-full.csv") as f:
                    df = pd.read_csv(f, sep=";")
        y = df.pop("y").eq("yes").to_numpy(dtype=np.int8)
        df = df.drop(columns="duration")
        # No day-of-month or year is supplied. Keep the published order intact.
        block = (df.month + "/" + df.day_of_week).to_numpy()
        assert (len(df), len(df.columns), y.sum()) == (41188, 19, 4640)
    assert not df.isna().any().any()
    return df, y, block


def boundaries(block, fractions):
    """Move a nominal cutoff forward to the end of its run of tied timestamps."""
    ends = np.r_[np.flatnonzero(block[1:] != block[:-1]) + 1, len(block)]
    cuts = ends[np.searchsorted(ends, [int(len(block) * q) for q in fractions])]
    if not np.all(np.diff(np.r_[0, cuts]) > 0):
        raise ValueError("Non-monotone period boundaries")
    return [int(i) for i in cuts]


def encoded(x):
    parts, owners = [], []
    for i, c in enumerate(x):
        a = (
            x[[c]].to_numpy(dtype=float)
            if pd.api.types.is_numeric_dtype(x[c])
            else pd.get_dummies(x[c], dtype=float).to_numpy()
        )
        parts.append(a)
        owners.extend([i] * a.shape[1])
    return np.column_stack(parts), np.asarray(owners)


def standard(x, y, method):
    if method == "sklearn_mi":
        cat = ~x.dtypes.map(pd.api.types.is_numeric_dtype).to_numpy()
        raw = np.column_stack(
            [pd.factorize(x[c])[0] if cat[i] else x[c].to_numpy() for i, c in enumerate(x)]
        )
        scores = mutual_info_classif(raw, y, discrete_features=cat, random_state=SEED)
    else:
        raw, owners = encoded(x)
        scores = np.zeros(x.shape[1])
        if method == "anova":
            valid = np.ptp(raw, axis=0) > 0
            values = f_classif(raw[:, valid], y)[0]
            np.maximum.at(scores, owners[valid], values)
        else:
            model = ExtraTreesClassifier(
                n_estimators=64,
                min_samples_leaf=5,
                random_state=SEED,
                n_jobs=2,
                class_weight="balanced",
            )
            model.fit(raw, y)
            np.add.at(scores, owners, model.feature_importances_)
    return x.columns[np.argsort(-scores, kind="stable")[:K]].tolist()


def choose(x, y, clock, method):
    if method in ("anova", "extra_trees", "sklearn_mi"):
        return standard(x, y, method)
    if method in ("mi", "mrmr", "jmi"):
        table = select(x, y, method=method, top_k=K, device="cpu")
        return table.loc[table.selected, "feature"].tolist()
    return proposal(x, y, clock, method).features_to_add


def proposal(x, y, clock, method):
    a, b = boundaries(clock, [0.6, 0.8])
    split = tuple(np.split(np.arange(len(y)), [a, b]))
    args = dict(top_k=K, device="cpu", split=split, random_state=SEED)
    if method == "quick":
        return quick_select(x, y, return_report=True, **args)
    assert method == "recommend"
    # All internal model checks are confined to the discovery part.
    edges = boundaries(clock[:a], [0.25, 0.50, 0.75, 1.0])
    cv = [(np.arange(i), np.arange(i, j)) for i, j in zip(edges, edges[1:])]
    return recommend(x, y, final_model="boost", cv=cv, **args)


def predict(x, y, xt, features):
    if not features:
        return np.full(len(xt), y.mean())
    cols = [c for c in x if c in features]
    cats = [c for c in cols if not pd.api.types.is_numeric_dtype(x[c])]
    model = CatBoostClassifier(
        iterations=120,
        depth=5,
        learning_rate=0.08,
        loss_function="Logloss",
        has_time=True,
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
        thread_count=2,
        task_type="CPU",
    )
    model.fit(x[cols], y, cat_features=cats)
    return model.predict_proba(xt[cols], thread_count=2)[:, 1]


def experiment(folder, name, download):
    x, y, clock = load_data(folder, name, download)
    cuts = boundaries(clock, [0.4, 0.6, 0.8, 1.0])
    rows = []
    print(name, cuts, flush=True)
    for fold, (start, end) in enumerate(zip(cuts, cuts[1:]), 1):
        train, yt = x.iloc[:start], y[:start]
        test, target = x.iloc[start:end], y[start:end]
        assert clock[start - 1] != clock[start]
        for method in METHODS:
            if method in ("prior", "all"):
                features, elapsed = ([] if method == "prior" else list(train)), 0.0
            else:
                t = perf_counter()
                features = choose(train, yt, clock[:start], method)
                elapsed = perf_counter() - t
                assert len(features) <= K
            assert len(set(features)) == len(features) and set(features) <= set(train)
            pred = predict(train, yt, test, features)
            row = dict(
                dataset=name,
                fold=fold,
                method=method,
                train_n=len(train),
                test_n=len(test),
                positives=int(target.sum()),
                k=len(features),
                ap=float(average_precision_score(target, pred)),
                auc=float(roc_auc_score(target, pred)),
                seconds=elapsed,
                features=features,
            )
            print(
                f"{fold} {method:<11} AP {row['ap']:.5f} AUC {row['auc']:.5f} {elapsed:.3f}s",
                features,
                flush=True,
            )
            rows.append(row)
    return rows


def decisions(folder, name, rows):
    """Repeat the two adaptive selectors outside the timed run to compare like with like."""
    x, y, clock = load_data(folder, name)
    records = []
    for row in rows:
        method = row["method"]
        if row["dataset"] != name or method not in ("quick", "recommend"):
            continue
        i = row["train_n"]
        j = i + row["test_n"]
        result = proposal(x.iloc[:i], y[:i], clock[:i], method)
        audit = result.audit.iloc[0]
        record = dict(
            dataset=name,
            fold=row["fold"],
            method=method,
            status=audit.get("quick_reason", audit["status"]),
            internal_gain=float(audit["gain"]),
        )
        scores = {}
        for label in ("selected_features", "features_to_add"):
            features = getattr(result, label)
            key = tuple(features)
            if key not in scores:
                pred = predict(x.iloc[:i], y[:i], x.iloc[i:j], features)
                scores[key] = float(average_precision_score(y[i:j], pred))
            record[label] = features
            record[label + "_ap"] = scores[key]
        main = "features_to_add"
        if row["features"] != record[main] or abs(row["ap"] - record[main + "_ap"]) > 1e-10:
            raise RuntimeError(f"Could not reproduce {name} {method}, fold {row['fold']}")
        records.append(record)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Fetch missing source files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, help="Also compare proposals and accepted sets")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        results = [r for key in FILES for r in experiment(args.data, key, args.download)]
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        pd.DataFrame(results)
        .groupby(["dataset", "method"], sort=False)
        .agg(ap=("ap", "mean"), auc=("auc", "mean"), k=("k", "mean"), seconds=("seconds", "median"))
    )
    if args.decisions:
        with threadpool_limits(limits=2):
            detail = [r for key in FILES for r in decisions(args.data, key, results)]
        args.decisions.write_text(
            json.dumps(detail, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
