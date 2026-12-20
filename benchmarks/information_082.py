"""Small fixed candidate sets, outer evaluation and replay against frozen MIFSift 0.8.1."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import catboost
import numpy as np
import pandas as pd
import scipy
import sklearn
from comparison_080 import folds
from public_data import predict
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import mifsift as ms

PUBLIC = ("creditcard", "bank", "electricity", "htru2", "wdbc")
SYNTHETIC = ("xor3", "rare_xor3", "copies", "mixed_entropy", "null")
LEGACY = ("mi", "pair_mi", "mrmr", "jmi", "sklearn_mi")
JOINT = ("unique_mi", "shapley_mi")
NORMS = ("target", "feature", "geometric", "arithmetic", "min", "max", "none")
WIDTH, K, BINS, REPEAT = 6, 3, 3, 2
TRAIN, TEST, SEEDS = 20_000, 20_000, 10


def synthetic(name, seed):
    """Random positions, independent rows. Each truth group needs one representative."""
    rng = np.random.default_rng([seed, SYNTHETIC.index(name), 82])
    order = rng.permutation(WIDTH)
    a, b, c, copy, *_ = order
    n = TRAIN + TEST
    x = rng.integers(2, size=(n, WIDTH), dtype=np.int8)
    groups = [[a], [b], [c]]
    if name in ("xor3", "rare_xor3"):
        parity = x[:, a] ^ x[:, b] ^ x[:, c]
        low, high = (0.08, 0.92) if name == "xor3" else (0.0005, 0.0195)
        p = np.where(parity, high, low)
    elif name == "copies":
        x[:, copy] = x[:, a]
        groups[0].append(copy)
        p = 0.005 + 0.35 * x[:, a] + 0.07 * (x[:, b] + x[:, c])
    elif name == "mixed_entropy":
        # Four useful signals with different frequencies, only three slots.
        x[:, order] = rng.random((n, WIDTH)) < [0.5, 0.1, 0.02, 0.005, 0.5, 0.5]
        p = 0.001 + x[:, order[:4]] @ [0.025, 0.08, 0.15, 0.35]
        groups.append([copy])
    else:
        assert name == "null"
        p, groups = 0.01, []
    y = (rng.random(n) < p).astype(np.int8)
    x = pd.DataFrame(x).add_prefix("x")
    truth = [[x.columns[j] for j in g] for g in groups]
    return x.iloc[:TRAIN], y[:TRAIN], x.iloc[TRAIN:], y[TRAIN:], truth


def cases(folder):
    for name in PUBLIC:
        for i, (x, y, xt, yt, _, _) in enumerate(folds(name, folder, False), 1):
            # Lock columns in source order independently of train and test labels.
            yield name, i, x.iloc[:, :WIDTH], y, xt.iloc[:, :WIDTH], yt, None
    for name in SYNTHETIC:
        for seed in range(SEEDS):
            yield name, seed, *synthetic(name, seed)


def measure(x, y, method, norm, binary):
    options = dict(bins=BINS)
    if norm is not None:
        options["mi_normalization"] = norm
    config = ms.Config(**options)
    assert config.bias_correction
    times = []
    previous = None
    for _ in range(REPEAT):
        start = perf_counter()
        table = ms.select(
            x,
            y,
            method=method,
            top_k=K,
            config=config,
            categorical=list(x) if binary else None,
            random_state=42,
            device="cpu",
        )
        times.append(perf_counter() - start)
        assert sorted(table.feature) == sorted(x) and table.selected.sum() <= K
        row = dict(
            features=table.loc[table.selected, "feature"].tolist(),
            rank=table.feature.tolist(),
            scores=table.score.tolist(),
        )
        if method in JOINT:
            row.update(
                joint_mi=float(table.joint_mi.iloc[0]),
                joint_score=float(table.joint_score.iloc[0]),
                joint_states=int(table.joint_states.iloc[0]),
                singleton_fraction=float(table.singleton_fraction.iloc[0]),
                raw=table[method].tolist(),
            )
            if method == "shapley_mi":
                assert table.shapley_exact.all()
                assert abs(sum(row["raw"]) - row["joint_mi"]) < 1e-10
                assert abs(sum(row["scores"]) - row["joint_score"]) < 1e-10
        if previous is not None:
            assert row == previous, (method, norm, "nonreproducible selection")
        previous = row
    return dict(**previous, seconds=median(times), runtimes=times)


def trial(name, i, x, y, xt, yt, truth, frozen):
    ap_by_subset = {}
    methods = {}
    plans = [(m, None) for m in LEGACY]
    if not frozen:
        plans += [(m, "target") for m in JOINT] + [("mi", n) for n in NORMS]
    for method, norm in plans:
        row = measure(x, y, method, norm, truth is not None)
        if method == "mi" and norm == "target":
            for key in ("features", "rank", "scores"):
                assert row[key] == methods["mi"][key], "Explicit target differs from default"
            continue
        key = f"mi_{norm}" if method == "mi" and norm else method
        methods[key] = row
    methods["all"] = dict(features=list(x))
    for row in methods.values():
        # CatBoost receives original inputs in original order. Never train on test labels.
        cols = tuple(c for c in x if c in row["features"])
        if cols not in ap_by_subset:
            pred = predict(x, y, xt, cols)
            ap_by_subset[cols] = float(average_precision_score(yt, pred))
        row["ap"] = ap_by_subset[cols]
        if truth is not None:
            row["covered"] = sum(bool(set(g).intersection(cols)) for g in truth)
    print(name, i, "complete", flush=True)
    return dict(
        dataset=name,
        fold_or_seed=i,
        candidates=list(x),
        truth=truth,
        train_n=len(y),
        test_n=len(yt),
        train_positives=int(y.sum()),
        test_positives=int(yt.sum()),
        methods=methods,
    )


def run(folder, frozen):
    return dict(
        packages=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            pandas=pd.__version__,
            sklearn=sklearn.__version__,
            catboost=catboost.__version__,
            mifsift=ms.__version__,
        ),
        settings=dict(
            width=WIDTH, top_k=K, bins=BINS, repeat=REPEAT, seed=42, bias_correction=True
        ),
        trials=[trial(*case, frozen) for case in cases(folder)],
    )


def check(old, new):
    assert old["packages"] == dict(new["packages"], mifsift="0.8.1")
    assert old["settings"] == new["settings"]
    diffs, ap_diffs, timings = [], [], {m: [] for m in LEGACY}
    for ref, now in zip(old["trials"], new["trials"], strict=True):
        assert all(now[k] == v for k, v in ref.items() if k != "methods")
        for m in LEGACY:
            a, b = ref["methods"][m], now["methods"][m]
            assert a["features"] == b["features"] and a["rank"] == b["rank"], (m, ref["dataset"])
            diffs.append(max(abs(v - w) for v, w in zip(a["scores"], b["scores"], strict=True)))
            ap_diffs.append(abs(a["ap"] - b["ap"]))
            if now["dataset"] in PUBLIC:
                timings[m].append(a["seconds"])
    assert max(diffs) < 1e-12 and max(ap_diffs) < 1e-12
    return dict(
        version=old["packages"]["mifsift"],
        matching_selections_and_rankings=len(diffs),
        max_abs_score_error=max(diffs),
        max_abs_ap_error=max(ap_diffs),
        public_median_seconds={m: median(times) for m, times in timings.items()},
    )


def summarize(trials):
    """Equal task weights on public data. Count signal groups, not columns, on simulations."""
    public = [r for r in trials if r["dataset"] in PUBLIC]
    summary = {}
    for method in trials[0]["methods"]:
        data = {}
        for ds in PUBLIC + SYNTHETIC:
            cases = [r for r in trials if r["dataset"] == ds]
            rows = [r["methods"][method] for r in cases]
            entry = dict(
                ap=mean(r["ap"] for r in rows),
                mean_k=mean(len(r["features"]) for r in rows),
                different_sets_from_mi=sum(
                    set(r["features"]) != set(case["methods"]["mi"]["features"])
                    for case, r in zip(cases, rows, strict=True)
                ),
            )
            if ds in SYNTHETIC:
                entry["nonempty"] = sum(bool(r["features"]) for r in rows)
                if ds != "null":
                    entry["mean_covered"] = mean(r["covered"] for r in rows)
                    entry["all_signals"] = sum(
                        r["covered"] == len(case["truth"])
                        for case, r in zip(cases, rows, strict=True)
                    )
            if method != "all":
                entry["median_seconds"] = median(r["seconds"] for r in rows)
            data[ds] = entry
        data["public"] = dict(
            ap=mean(data[ds]["ap"] for ds in PUBLIC),
            mean_k=mean(len(r["methods"][method]["features"]) for r in public),
            different_sets_from_mi=sum(data[ds]["different_sets_from_mi"] for ds in PUBLIC),
        )
        if method != "all":
            data["public"]["median_seconds"] = median(
                r["methods"][method]["seconds"] for r in public
            )
        summary[method] = data
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".benchmark-data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Frozen 0.8.1 run, required for 0.8.2")
    args = parser.parse_args()
    frozen = ms.__version__ == "0.8.1"
    if not ((frozen and not args.reference) or (ms.__version__ == "0.8.2" and args.reference)):
        parser.error("First run on 0.8.1, then on 0.8.2 with --reference")
    with threadpool_limits(limits=2):
        report = run(args.data, frozen)
    if args.reference:
        report["replay"] = check(json.loads(args.reference.read_text()), report)
        report["summary"] = summarize(report["trials"])
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
