"""Full-width outer evaluation and an optional, separate top-32 diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import zipfile
from itertools import islice
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import catboost
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from comparison_080 import folds
from public_data import predict, source
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

import mifsift as ms

FILES = {
    "ads": (
        "ads.zip",
        "https://archive.ics.uci.edu/static/public/51/internet+advertisements.zip",
        "ec24f1b9285079146dad6af5edb1f9c1bde3811576cc53368e60708d2165e47c",
    ),
    "madelon": (
        "madelon.zip",
        "https://archive.ics.uci.edu/static/public/171/madelon.zip",
        "eb99a0153ebe7d9f4e74551b4b10c54a958b2990b156ce7d76b4e8d71a6f6e82",
    ),
}
FOLDS = {"spam": 3, "ozone": 3, "madelon": 1, "ads": 1}
METHODS = (
    "mi",
    "mrmr",
    "anova",
    "extra_trees",
    "permutation",
    "minerva",
    "loco",
    "masked_mine",
    "all",
)
OUTPUTS = (*METHODS[:-1], "loco_ap", "all")
SEED, K = 42, 10
PARAMS = dict(
    neural_steps=100,
    gate_steps=100,
    hidden=32,
    neural_batch_size=512,
    mask_batch_size=8,
    threads=2,
    repeats=3,
)


def groups(x):
    return pd.factorize(pd.util.hash_pandas_object(x, index=False))[0]


def split(x, y, ids, seed):
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr, va = next(outer.split(x, y, ids))
    assert not np.intersect1d(ids[tr], ids[va]).size
    return tr, va


def wide(folder, name, download):
    with zipfile.ZipFile(source(folder, name, download, files=FILES)) as raw:
        if name == "ads":
            x = pd.read_csv(raw.open("ad.data"), header=None, skipinitialspace=True, na_values="?")
            labels = x.pop(1558)
            assert set(labels) == {"ad.", "nonad."}
            y = labels.eq("ad.").to_numpy(dtype=np.int8)
            x = x.add_prefix("f")
            assert x.shape == (3279, 1558) and int(y.sum()) == 459
            assert x.isna().sum().sum() == 2729 and x.duplicated().sum() == 859
            ids = groups(x)
            tr, va = split(x, y, ids, SEED)
            return x.iloc[tr].reset_index(drop=True), y[tr], x.iloc[va], y[va], None, ids[tr]

        def madelon(part):
            with raw.open(f"MADELON/madelon_{part}.data") as f:
                frame = pd.read_csv(f, header=None, sep=r"\s+").add_prefix("f")
            prefix = "MADELON/" if part == "train" else ""
            labels = np.loadtxt(raw.open(f"{prefix}madelon_{part}.labels"))
            assert set(labels) == {-1, 1}
            return frame, (labels == 1).astype(np.int8)

        x, y = madelon("train")
        xt, yt = madelon("valid")
        assert x.shape == (2000, 500) and x.to_numpy().sum() == 488083511 and y.sum() == 1000
        assert xt.shape == (600, 500) and xt.to_numpy().sum() == 146395833 and yt.sum() == 300
        ids = groups(pd.concat([x, xt], ignore_index=True))
        assert not np.intersect1d(ids[: len(y)], ids[len(y) :]).size
        return x, y, xt, yt, None, ids[: len(y)]


def cases(folder, names, download):
    for name in names:
        if name in FILES:
            yield name, 1, wide(folder, name, download)
        else:
            for i, batch in enumerate(islice(folds(name, folder, download), FOLDS[name]), 1):
                yield name, i, batch


def inner_split(x, y, clock, ids):
    if clock is not None:
        cut = int(0.8 * len(y))
        assert clock[cut - 1] < clock[cut]
        return np.arange(cut), np.arange(cut, len(y))
    return split(x, y, ids, SEED + 1)


def fingerprint(x, y, xt, yt, tr, va):
    """Ensure merged blocks used the very same rows, labels, columns and split order."""
    digest = hashlib.sha256()
    for frame, target in ((x, y), (xt, yt)):
        digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
        digest.update(np.asarray(target, dtype=np.int8).tobytes())
    for idx in (tr, va):
        digest.update(np.asarray(idx, dtype="<i8").tobytes())
    return digest.hexdigest()


def measure(name, fold, batch, methods, *, screened=False):
    x, y, xt, yt, clock, ids = batch
    tr, va = inner_split(x, y, clock, ids)
    assert len(np.unique(y[tr])) == len(np.unique(y[va])) == len(np.unique(yt)) == 2
    raw_width = x.shape[1]
    signature = fingerprint(x, y, xt, yt, tr, va)
    params = ms.Config(
        loco_model="tree" if raw_width >= 500 and not screened else "boost", **PARAMS
    )
    rows, screen = {}, None
    screen_seconds = 0.0

    def record(label, cols, seconds, **details):
        assert len(cols) == len(set(cols)) and set(cols) <= set(x)
        assert label == "all" or len(cols) <= K
        pred = predict(x, y, xt, cols)
        ap = float(average_precision_score(yt, pred))
        rows[label] = dict(
            ap=ap,
            seconds=seconds,
            k=len(cols),
            features=cols if label != "all" else None,
            **details,
        )
        print(name, fold, label, len(cols), f"AP={ap:.5f}", f"{seconds:.3f}s", flush=True)

    if screened:
        # Keep the entire outer test and internal validation out of the first fit.
        start = perf_counter()
        forest = ms.select(
            x.iloc[tr].reset_index(drop=True),
            y[tr],
            method="extra_trees",
            top_k=32,
            config=params,
            random_state=SEED,
            device="cpu",
        )
        screen = forest.loc[forest.selected, "feature"].tolist()
        assert len(screen) == 32
        cols = [c for c in x if c in screen]
        x = x[cols]
        screen_seconds = perf_counter() - start
        record("extra_trees", screen[:K], screen_seconds)

    for method in methods:
        if method == "all":
            record("all", list(x), 0.0)
            continue
        start = perf_counter()
        report = ms.select(
            x,
            y,
            method=method,
            top_k=K,
            config=params,
            cv=[(tr, va)],
            groups=ids,
            random_state=SEED,
            device="cpu",
            metric="ap" if method == "permutation" else "logloss",
        )
        elapsed = perf_counter() - start
        assert len(report) == x.shape[1] and set(report.feature) == set(x)
        details = dict(metric=report.metric.iloc[0])
        if method == "masked_mine":
            seen = report.single_mask_steps
            expected = max(
                1, params.neural_steps * min(len(report), params.mask_batch_size) // len(report)
            )
            assert seen.eq(expected).all()
            details.update(
                masked_joint_nats=float(report.masked_joint_nats.iloc[0]),
                single_mask_steps_min=int(seen.min()),
                single_mask_steps_max=int(seen.max()),
                unseen_singles=int((seen == 0).sum()),
                selected_unseen_singles=int(((seen == 0) & report.selected).sum()),
            )
        if method == "loco":
            details.update(
                loco_model=params.loco_model,
                batch_delta_logloss=float(report.batch_delta_logloss.iloc[0]),
            )
        record(
            method,
            report.loc[report.selected, "feature"].tolist(),
            screen_seconds + elapsed,
            **details,
        )
        if method == "loco" and not screened:
            # Use the same refits. With one inner split, positivity, score and
            # min_positive_folds=1 reduce to a single threshold. Preserve stable ties.
            ordered = report.set_index("feature").loc[list(x)]
            ok = ~ordered.constant & (ordered.delta_ap > 1e-12)
            alt = ordered.loc[ok, "delta_ap"].sort_values(ascending=False, kind="stable")
            record(
                "loco_ap",
                alt.index[:K].tolist(),
                elapsed,
                metric="delta_ap",
                loco_model=params.loco_model,
                batch_delta_ap=float(report.batch_delta_ap.iloc[0]),
            )
    return dict(
        dataset=name,
        fold=fold,
        width=x.shape[1],
        train_n=len(y),
        test_n=len(yt),
        train_positives=int(y.sum()),
        test_positives=int(yt.sum()),
        inner_train_n=len(tr),
        inner_valid_n=len(va),
        inner_valid_positives=int(y[va].sum()),
        fingerprint=signature,
        methods=rows,
        **(
            dict(raw_width=raw_width, screen=screen, screen_seconds=screen_seconds)
            if screened
            else {}
        ),
    )


def warm_up():
    # Load the optional runtime and initialize its optimizer outside timed calls.
    x = np.random.default_rng(SEED).normal(size=(80, 3))
    ms.select(
        x,
        np.arange(80) % 2,
        method="minerva",
        device="cpu",
        cv=2,
        config=ms.Config(neural_steps=1, gate_steps=1, neural_batch_size=16),
    )


def run(args):
    return [measure(*case, args.methods) for case in cases(args.data, args.datasets, args.download)]


def merge(paths, meta):
    rows = {}
    for path in paths:
        payload = json.loads(path.read_text())
        assert payload["meta"] == meta
        for row in payload["trials"]:
            key = row["dataset"], row["fold"]
            methods = row.pop("methods")
            if key not in rows:
                rows[key] = dict(**row, methods={})
            target = rows[key]
            assert all(target[k] == v for k, v in row.items())
            assert not set(methods).intersection(target["methods"])
            target["methods"].update(methods)
    expected = [(name, i) for name, count in FOLDS.items() for i in range(1, count + 1)]
    assert set(rows) == set(expected)
    return [rows[k] for k in expected]


def summarize(rows):
    summary = {}
    for method in OUTPUTS:
        results = {}
        for ds, count in FOLDS.items():
            block = [t["methods"][method] for t in rows if t["dataset"] == ds]
            assert len(block) == count
            results[ds] = dict(
                ap=mean(r["ap"] for r in block),
                k=mean(r["k"] for r in block),
                median_seconds=median(r["seconds"] for r in block),
            )
        summary[method] = dict(
            macro_ap=mean(r["ap"] for r in results.values()),
            macro_k=mean(r["k"] for r in results.values()),
            by_task=results,
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path(".benchmark-data"))
    p.add_argument("--download", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", choices=FOLDS, default=list(FOLDS))
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--merge", nargs="+", type=Path)
    p.add_argument("--diagnose", action="store_true", help="Add a separate top-32 experiment")
    args = p.parse_args()
    if args.diagnose and not args.merge and not set(FILES).issubset(args.datasets):
        p.error("--diagnose requires the two wide datasets")
    if len(set(args.methods)) != len(args.methods) or len(set(args.datasets)) != len(args.datasets):
        p.error("Avoid repeating datasets or methods")
    meta = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pandas=pd.__version__,
        sklearn=sklearn.__version__,
        catboost=catboost.__version__,
        torch=str(torch.__version__),
        mifsift=ms.__version__,
        top_k=K,
        seed=SEED,
        config=PARAMS,
    )
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if args.diagnose or (
            not args.merge and set(args.methods).intersection(("minerva", "masked_mine"))
        ):
            warm_up()
        rows = merge(args.merge, meta) if args.merge else run(args)
        payload = dict(meta=meta, trials=rows)
        if args.diagnose:
            signatures = {r["dataset"]: r["fingerprint"] for r in rows}
            payload["diagnostics"] = []
            for name in ("madelon", "ads"):
                trial = measure(
                    name,
                    1,
                    wide(args.data, name, args.download),
                    ["loco", "masked_mine"],
                    screened=True,
                )
                assert trial["fingerprint"] == signatures[name]
                payload["diagnostics"].append(trial)
    if len(rows) == sum(FOLDS.values()) and all(set(t["methods"]) == set(OUTPUTS) for t in rows):
        payload["summary"] = summarize(rows)
    elif args.merge:
        p.error("Incomplete method grid")
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
