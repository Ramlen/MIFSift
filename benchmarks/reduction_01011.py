"""Fresh reduction tasks and an explicitly exploratory APS follow-up.

    python benchmarks/reduction_01011.py --data local-uci --download
    python benchmarks/reduction_01011.py --data local-uci --baseline old/src \
        --output reduction.json --table reduction.csv

Musk's legacy .Z payload requires gzip -dc. Its checksum is checked before decoding.
No training rows, predictions, group identifiers or fitted models are published.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
import warnings
from itertools import product
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import catboost
import numpy as np
import pandas as pd
from auto_0103 import snapshot
from cohorts_01011 import Cohort, digest, public
from discovery_0100 import rss
from evaluation_01011 import (
    BASE,
    DRAWS,
    NEW,
    PUBLIC,
    _bootstrap_ap,
    _elapsed,
    _metadata,
    _predict,
)
from scipy.io import arff
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

SPEC = Path(__file__).with_name("protocol_reduction_01011.json")
PLAN = json.loads(SPEC.read_text())
LOCK = {
    "miniboone": "af4573ca81797ca1c5bfc623f0fdf26ed07e626e2717c322224f96e8795f8752",
    "musk": "8bdddb011a201e211974ae584c96b779fac2108516cbfbb511e5fc21437331f4",
    "phishing": "514f582cb44cba17251baf1d59f64cddff16efa2b644d091ce8d2a1e8d492940",
}
SEEDS = [111091, 111103, 111119, 111121, 111143, 111149, 111167, 111187]
ARTIFICIAL = {"sparse": 4, "diffuse": 64, "null": 0}
RFE = "reduction_path"


def _file(folder, name):
    return folder / ("mini.zip" if name == "miniboone" else name + ".zip")


def download(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for name, spec in PLAN["sources"].items():
        dst = _file(folder, name)
        if not dst.exists():
            url = f"https://archive.ics.uci.edu/static/public/{spec['uci']}/{spec['archive']}.zip"
            with urllib.request.urlopen(url, timeout=120) as src:
                data = src.read(128 << 20)
            if hashlib.sha256(data).hexdigest() != LOCK[name]:
                raise ValueError(f"UCI archive changed for {name}")
            with dst.open("xb") as stream:
                stream.write(data)
        if digest(dst) != LOCK[name]:
            raise ValueError(f"Unexpected archive for {name}")


def _groups(X, y, units, rng):
    code, unique = pd.factorize(units)
    assert (code >= 0).all()
    inverse = rng.permutation(len(unique))
    key = inverse[code]
    order = np.argsort(key, kind="stable")
    ids = key[order]
    boundaries = np.searchsorted(ids, [i * len(unique) // 100 for i in [48, 64, 80]])
    split = tuple(np.split(np.arange(boundaries[-1]), boundaries[:2]))
    pos = int(boundaries[-1])
    frame = pd.DataFrame(X[order], columns=[f"x{i}" for i in range(X.shape[1])])
    case = Cohort(frame, np.asarray(y, dtype=int)[order], pos, pos)
    for i in boundaries:
        assert ids[i - 1] < ids[i]
    return case, split, ids[pos:] - ids[pos]


def _data(name, seed, folder):
    rng = np.random.default_rng(seed)
    if name in ARTIFICIAL:
        k = ARTIFICIAL[name]
        x = rng.normal(size=(10000, 128))
        y = x[:, :k].sum(axis=1) > 0 if k else rng.random(len(x)) < 0.5
        y = y ^ (rng.random(len(x)) < 0.1)
        frame = pd.DataFrame(x, columns=[f"x{i}" for i in range(128)])
        return (
            Cohort(frame, y.astype(int), 8000, 8000),
            tuple(np.split(np.arange(8000), [4800, 6400])),
            None,
        )
    if name == "aps":
        # Exploratory. Leave the original 12k calibration and official test outside selection.
        case = public("aps", folder)
        return (
            case,
            tuple(np.split(np.arange(case.fit), [case.fit * 3 // 5, case.fit * 4 // 5])),
            None,
        )
    path = _file(folder, name)
    if digest(path) != LOCK[name]:
        raise ValueError("Wrong archive")
    with ZipFile(path) as a:
        if name == "miniboone":
            with a.open("MiniBooNE_PID.txt") as f:
                pos, neg = map(int, f.readline().split())
                x = np.loadtxt(f)
            assert x.shape == (pos + neg, 50)
            y = np.arange(pos + neg) < pos
            return _groups(x, y, np.arange(len(y)), rng)
        if name == "musk":
            raw = subprocess.run(
                ["gzip", "-dc"], input=a.read("clean2.data.Z"), check=True, stdout=subprocess.PIPE
            ).stdout
            data = pd.read_csv(io.BytesIO(raw), header=None)
            x = data.iloc[:, 2:-1].to_numpy(dtype=float)
            assert x.shape == (6598, 166)
            return _groups(x, data.iloc[:, -1], data[0], rng)
        raw = a.read("Training Dataset.arff").decode("ascii")
        data = pd.DataFrame(arff.loadarff(io.StringIO(raw))[0]).astype(int)
        x = data.drop(columns="Result").to_numpy()
        assert x.shape == (11055, 30)
        groups = np.unique(x, axis=0, return_inverse=True)[1].reshape(-1)
        return _groups(x, data.Result == -1, groups, rng)


def _classifier():
    args = dict(PUBLIC["model"])
    args.pop("name")
    return catboost.CatBoostClassifier(**args, verbose=False, allow_writing_files=False)


def _case(ms, name, seed, method, folder):
    case, split, groups = _data(name, seed, folder)
    n = case.fit
    path = []
    if method == RFE:
        early = case.frame.iloc[:n]
        query = case.frame.iloc[n:]
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always", ms.UnconfirmedSelectionWarning)
            start = perf_counter()
            selector = ms.reduction_path(
                early, case.y[:n], estimator=_classifier(), split=split, max_ap_loss=0.005
            )
            early = selector.transform(early)
            future = selector.transform(query)
            seconds = perf_counter() - start
            peak = rss()
        assert peak is not None
        row = dict(
            seconds=round(seconds, 6),
            peak_mib=peak,
            fields=len(early.columns),
            names=list(early),
            decision=selector.audit_.decision.item(),
            warned=any(issubclass(w.category, ms.UnconfirmedSelectionWarning) for w in seen),
            plan="verified",
            quoted_warnings=int((selector.validate_input(query).status != "ok").sum()),
        )
        pd.testing.assert_frame_equal(
            selector.export_plan().transform(query.iloc[:200]), future.iloc[:200], check_exact=True
        )
        path = selector.report_.drop(columns="features").to_dict("records")
        row.update(n_fits=selector.n_fits_, internal_delta=selector.audit_.delta.item())
    else:
        early, future, row = _elapsed(case, ms, name, method)
    score, fallback = _predict(early, case.y[:n], future.iloc[case.audit - n :])
    y = case.y[case.audit :]
    row.update(
        dataset=name,
        seed=seed,
        method=method,
        version=ms.__version__,
        fit=n,
        split=list(map(len, split)),
        audit=len(y),
        positives=int(y.sum()),
        units=len(y) if groups is None else int(groups.max()) + 1,
        original=case.frame.shape[1],
        fallback=fallback,
        ap=average_precision_score(y, score),
        roc_auc=roc_auc_score(y, score),
        path=path,
    )
    return row, score


def worker():
    import mifsift as ms

    name, seed, method, folder, output = sys.argv[2:]
    with threadpool_limits(limits=2):
        report, score = _case(ms, name, int(seed), method, Path(folder))
    np.save(output, score, allow_pickle=False)
    print(json.dumps(report, allow_nan=False))


def _run(root, name, seed, method, version, folder):
    out = root / "pred.npy"
    cmd = [sys.executable, __file__, "worker", name, str(seed), method, str(folder), str(out)]
    env = dict(
        os.environ,
        PYTHONPATH=str(root / version),
        PYTHONHASHSEED="0",
        LOKY_MAX_CPU_COUNT="2",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
    )
    row = json.loads(subprocess.check_output(cmd, text=True, env=env))
    if row["version"] != version:
        raise RuntimeError("Wrong MIFSift import")
    score = np.load(out, allow_pickle=False)
    out.unlink()
    return row, score


def _intervals(name, seed, folder, preds):
    case, _, groups = _data(name, seed, folder)
    y = case.y[case.audit :]
    k = int(groups.max()) + 1
    counts = np.bincount(groups)
    pos = np.bincount(groups, weights=y)
    funcs = [_bootstrap_ap(y, scores) for scores in preds.values()]
    samples = []
    rng = np.random.default_rng(seed)
    # Avoid BLAS startup costs on small vectors in _bootstrap_ap.
    with threadpool_limits(limits=1):
        for _ in range(DRAWS):
            weights = np.bincount(rng.integers(k, size=k), minlength=k)
            if 0 < pos @ weights < counts @ weights:
                w = weights[groups]
                samples.append([f(w) for f in funcs])
    a = np.asarray(samples)
    base = a[:, list(preds).index(("all", NEW))]
    for i, (method, version) in enumerate(preds):
        lo, hi = np.quantile(a[:, i] - base, [0.025, 0.975])
        yield dict(
            dataset=name,
            method=method,
            version=version,
            draws=len(a),
            lower=float(lo),
            upper=float(hi),
        )


def _arms(name):
    if name == "aps":
        return [(RFE, NEW)]
    arms = [("all", NEW), ("anova", NEW), ("medium", NEW), (RFE, NEW)]
    if name in LOCK:
        arms[2:2] = [("mi", NEW), ("mrmr", NEW), ("medium", BASE), ("heavy", BASE), ("heavy", NEW)]
    return arms


def run(args):
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)

        def copies(path):
            return {
                v: snapshot(src, path / v)
                for v, src in [(NEW, args.candidate), (BASE, args.baseline)]
            }

        hashes = copies(root)
        rows = []
        intervals = []
        tasks = [(c, PLAN["seed"]) for c in LOCK] + list(product(ARTIFICIAL, SEEDS))
        if args.aps:
            tasks.append(("aps", PLAN["seed"]))
        for i, (name, seed) in enumerate(tasks):
            preds = {}
            arms = _arms(name)
            for method, version in arms if i % 2 == 0 else arms[::-1]:
                r, score = _run(root, name, seed, method, version, args.data)
                rows.append(r)
                preds[method, version] = score
                print(
                    name,
                    seed,
                    method,
                    version,
                    r["fields"],
                    round(r["ap"], 5),
                    r["seconds"],
                    r["decision"],
                    flush=True,
                )
            if name in LOCK:
                intervals.extend(_intervals(name, seed, args.data, preds))
        if hashes != copies(root / "end"):
            raise ValueError("Sources changed during measurement")
    meta = _metadata(hashes, "public")
    meta.update(
        suite="reduction",
        manifest=digest(SPEC),
        exposure=PLAN["exposure"],
        archives=LOCK,
        runner_sha256=digest(Path(__file__)),
        evaluation_sha256=digest(Path(__file__).with_name("evaluation_01011.py")),
    )
    result = dict(**meta, results=rows, intervals=intervals)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with args.table.open("w", newline="", encoding="utf-8") as file:
        simple = [
            {k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items() if k != "path"}
            for r in rows
        ]
        writer = csv.DictWriter(file, list(dict.fromkeys(k for r in simple for k in r)))
        writer.writeheader()
        writer.writerows(simple)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--data", type=Path, required=True)
        parser.add_argument("--download", action="store_true")
        parser.add_argument("--candidate", type=Path, default=Path("src"))
        parser.add_argument("--baseline", type=Path)
        parser.add_argument("--output", type=Path)
        parser.add_argument("--table", type=Path)
        parser.add_argument("--aps", action="store_true")
        args = parser.parse_args()
        if args.download:
            download(args.data)
        if args.output:
            if not args.baseline or not args.table:
                parser.error("--output requires --baseline and --table")
            run(args)
