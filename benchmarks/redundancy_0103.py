"""Fixed synthetic stress cases for redundancy control.

    python benchmarks/redundancy_0103.py --baseline .baseline --candidate src --output result.json

Append --seeds 49 59 69 to run the independent check.
Use the same isolated imports and external CatBoost as auto_0103. Each training set
is followed by 3,000 untouched IID rows. The naive rule filters the exact 0.10.2
output by training-only absolute Pearson correlation in returned column order.
Its measured seconds include that baseline run. All three seeds are retained.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import catboost
import numpy as np
import pandas as pd
import sklearn
from auto_0103 import EFFORTS, VERSIONS, snapshot
from discovery_0100 import SCORES, rss
from scipy.special import expit
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

CASES = ("duplicates", "crossing", "vif_categories")
SEEDS = (19, 29, 39)
TRAIN, TOTAL = 9000, 12000
NAIVE = "0.10.2+pearson"


def sample(case, seed):
    rng = np.random.default_rng(seed)
    x, z, w = rng.normal(size=(3, TOTAL))
    if case == "duplicates":
        # Identical columns and an invertible recoding carry no extra information.
        data = dict(x=x, copy1=x, copy2=x, inverted=-x, z=z, w=w)
        logit = -5 + 2.2 * x + 1.5 * z + 0.9 * w
    elif case == "crossing":
        # Marginal correlation ~0.97. A rare event requires *both* inequalities.
        other = x + 0.25 * z
        data = dict(x=x, other=other, w=w)
        logit = -4.8 + 7 * ((x < 0) & (other > 0)) + 0.7 * w
    else:
        # Exact multicollinearity, no pairwise Pearson match among x, z, blend.
        # Repeated labels and their numeric indicator stress nominal/mixed pairs.
        group = rng.integers(0, 6, size=TOTAL)
        blend = (x + z) / np.sqrt(2)
        data = dict(
            x=x,
            z=z,
            blend=blend,
            class_name=np.array(list("abcdef"))[group],
            alias=np.array(list("zyxwvu"))[group],
            flag=(group == 0).astype(int),
        )
        logit = -5 + 1.6 * blend + 2.5 * (group == 0) + 1.1 * (x - z > 1.3)
    data.update({f"noise{i}": rng.normal(size=TOTAL) for i in range(10)})
    return pd.DataFrame(data), rng.binomial(1, expit(logit)).astype(np.int8)


def naive(train):
    corr = train.corr(numeric_only=True).abs()
    keep = []
    for c in train:
        if c in corr and any(k in corr and corr.loc[k, c] >= 0.95 for k in keep):
            continue
        keep.append(c)
    return keep


def evaluate(case, seed, effort, version):
    import mifsift as ms

    if ms.__version__ != version:
        raise RuntimeError(f"Expected {version}, imported {ms.__version__} from {ms.__file__}")
    frame, y = sample(case, seed)
    early, future = frame.iloc[:TRAIN], frame.iloc[TRAIN:]
    start = perf_counter()
    selector = ms.auto_select(early, y[:TRAIN], effort=effort)
    train, test = selector.transform(early), selector.transform(future)
    seconds, peak = perf_counter() - start, rss()
    outputs = {version: (train, test, seconds, peak)}
    if version == VERSIONS[0]:
        start = perf_counter()
        keep = naive(train)
        reduced = train[keep], test[keep]
        outputs[NAIVE] = (*reduced, seconds + perf_counter() - start, rss())

    result = {}
    for method, (a, b, seconds, peak) in outputs.items():
        cats = [c for c in a if not pd.api.types.is_numeric_dtype(a[c])]
        model = catboost.CatBoostClassifier(**SCORES).fit(a, y[:TRAIN], cat_features=cats)
        pred = model.predict_proba(b, thread_count=2)[:, 1]
        proposed = selector.redundancy_.feature.tolist() if method == VERSIONS[1] else list(train)
        dropped = [c for c in proposed if c not in a]
        result[method] = dict(
            ap=float(average_precision_score(y[TRAIN:], pred)),
            seconds=round(seconds, 5),
            peak_mib=peak,
            selected=list(a),
            dropped=dropped,
            positives=int(y[TRAIN:].sum()),
        )
        if method == VERSIONS[1]:
            result[method]["reasons"] = dict(zip(proposed, selector.redundancy_.reason))
            result[method]["methods"] = dict(zip(proposed, selector.redundancy_.methods))
    return result


def summarize(rows):
    for case in CASES:
        for effort in EFFORTS:
            group = [r for r in rows if r["case"] == case and r["effort"] == effort]
            for method in (*VERSIONS, NAIVE):
                data = [r["results"][method] for r in group]
                yield dict(
                    case=case,
                    effort=effort,
                    method=method,
                    ap=mean(r["ap"] for r in data),
                    features=mean(len(r["selected"]) for r in data),
                    dropped_total=sum(len(r["dropped"]) for r in data),
                    seconds=median(r["seconds"] for r in data),
                    peak_mib=median(r["peak_mib"] for r in data),
                )


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=Path("src"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be distinct non-negative integers")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        sources = {
            v: snapshot(src, root / v) for v, src in zip(VERSIONS, (args.baseline, args.candidate))
        }
        rows = []
        report = dict(
            python=platform.python_version(),
            platform=platform.platform(),
            numpy=np.__version__,
            pandas=pd.__version__,
            catboost=catboost.__version__,
            sklearn=sklearn.__version__,
            model=SCORES,
            source_sha256=sources,
            seeds=args.seeds,
            train=TRAIN,
            test=TOTAL - TRAIN,
            trials=rows,
        )
        for i, case in enumerate(CASES):
            for j, seed in enumerate(args.seeds):
                for k, effort in enumerate(EFFORTS):
                    results = {}
                    for version in VERSIONS if (i + j + k) % 2 == 0 else VERSIONS[::-1]:
                        raw = subprocess.check_output(
                            [sys.executable, __file__, "_worker", case, str(seed), effort, version],
                            text=True,
                            env=dict(
                                os.environ,
                                PYTHONPATH=str(root / version),
                                PYTHONHASHSEED="0",
                                LOKY_MAX_CPU_COUNT="2",
                            ),
                        )
                        results.update(json.loads(raw))
                    rows.append(dict(case=case, seed=seed, effort=effort, results=results))
                    print(
                        case,
                        seed,
                        effort,
                        {v: round(r["ap"], 5) for v, r in results.items()},
                        flush=True,
                    )
                    if len(rows) == len(CASES) * len(args.seeds) * len(EFFORTS):
                        report["summary"] = list(summarize(rows))
                    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        if sys.argv[1:2] == ["_worker"]:
            print(
                json.dumps(evaluate(sys.argv[2], int(sys.argv[3]), *sys.argv[4:]), allow_nan=False)
            )
        else:
            run()
