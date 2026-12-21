"""Known input support and false additions under automatic selection.

Run this script with --baseline .baseline --candidate src --output results.json
after installing 0.10.4 with --no-deps --target .baseline. Each worker loads
just one package snapshot, with the same model and the same dependency versions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import catboost
import numpy as np
import pandas as pd
import sklearn
from auto_0103 import EFFORTS, SCORES, snapshot
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

VERSIONS = ("0.10.4", "0.10.5")
CASES = ("null", "single", "xor", "product", "ratio")
SEEDS = {
    "pilot": (1307, 1601, 2003, 2503, 3011, 3503),
    "fresh": (4001, 4507, 5003, 5501, 6007, 6503),
}
TRAIN, TEST = 4000, 2000


def sample(case, seed):
    rng = np.random.default_rng([seed, CASES.index(case)])
    n = TRAIN + TEST
    x = rng.normal(size=(8, n))
    a, b = x[:2]
    if case == "null":
        y = rng.binomial(1, 0.03, n)
        signal = []
    elif case == "single":
        y = rng.binomial(1, np.where(a > 1.3, 0.46, 0.01))
        signal = ["x0"]
    else:
        signal = ["x0", "x1"]
        if case == "xor":
            y = rng.binomial(1, np.where((a > 0) ^ (b > 0), 0.93, 0.07))
        elif case == "product":
            y = a * b + rng.normal(0, 0.35, n) > 1.4
        else:
            y = a - b + rng.normal(0, 0.35, n) > 2.2
            x = np.exp(x)
    frame = pd.DataFrame({f"x{i}": x[i] for i in rng.permutation(len(x))})
    return frame, y.astype(np.int8), signal


def sources(op):
    """Trace selected recipes back to their original inputs, including rule predicates."""
    families = op.report_.set_index("feature").source
    result = {}
    for name in op.selected_features_:
        family = families[name]
        if family == "input":
            result[name] = [name]
        else:
            key = name.removeprefix(family + "__")
            record = op.generation_[family].set_index("feature").loc[key]
            result[name] = sorted(set(record.get("sources", record.get("source"))))
    return result


def evaluate(version, seed):
    import mifsift as ms

    if ms.__version__ != version:
        raise RuntimeError(f"Expected {version}, imported {ms.__version__}")
    rows = []
    for case in CASES:
        frame, y, signal = sample(case, seed)
        digest = hashlib.sha256(frame.to_numpy(dtype="<f8").tobytes() + y.tobytes()).hexdigest()
        row = dict(
            dataset=case,
            seed=seed,
            series="pilot" if seed in SEEDS["pilot"] else "fresh",
            data_sha256=digest,
            signal=signal,
            positives=int(y[TRAIN:].sum()),
            methods={},
        )
        for effort in EFFORTS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
                op = ms.auto_select(frame.iloc[:TRAIN], y[:TRAIN], effort=effort)
            train = op.transform(frame.iloc[:TRAIN])
            future = op.transform(frame.iloc[TRAIN:])
            if train.shape[1]:
                model = catboost.CatBoostClassifier(**SCORES).fit(train, y[:TRAIN])
                pred = model.predict_proba(future, thread_count=2)[:, 1]
            else:
                pred = np.full(TEST, y[:TRAIN].mean())
            inputs = sources(op)
            assert list(inputs) == list(train) == list(future)
            assert all(cols and set(cols) <= set(frame) for cols in inputs.values())
            assert list(op.confirmed_features_) == (
                list(inputs) if op.audit_.iloc[0].confirmed else []
            )
            plan = getattr(op, "generation_plan_", None)
            row["methods"][effort] = dict(
                ap=float(average_precision_score(y[TRAIN:], pred)),
                decision=op.audit_.iloc[0].decision,
                sources=inputs,
                generated=op.report_.loc[
                    op.report_.selected & (op.report_.source != "input"), "feature"
                ].tolist(),
                families=list(op.generation_),
                skipped=int((plan.action == "skip").sum()) if plan is not None else None,
            )
        rows.append(row)
    return rows


def summary(rows, series, case, effort, version):
    obs = []
    for row in rows:
        if row["series"] != series or row["dataset"] != case:
            continue
        r = row["methods"][effort][version]
        signal = set(row["signal"])
        gen = set(r["generated"])
        raw = set(r["sources"]) - gen
        pure = sum(signal.isdisjoint(r["sources"][name]) for name in gen)
        mixed = sum(
            bool(signal.intersection(r["sources"][name])) and bool(set(r["sources"][name]) - signal)
            for name in gen
        )
        parents = {c for support in r["sources"].values() for c in support}
        obs.append(
            dict(
                ap=r["ap"],
                confirmed=r["decision"] == "confirmed",
                width=len(r["sources"]),
                generated=len(gen),
                raw_noise=len(raw - signal),
                pure_noise=pure,
                mixed=mixed,
                noise_inputs=len(parents - signal),
                has_noise=bool(parents - signal),
                all_signal_inputs=signal <= parents,
                no_generation=not r["families"],
            )
        )
    stats = {
        k: mean(r[k] for r in obs) if not isinstance(obs[0][k], bool) else sum(r[k] for r in obs)
        for k in obs[0]
    }
    if case == "null":
        del stats["all_signal_inputs"]
    return stats


def measure(version, package, jobs):
    def one(seed):
        out = subprocess.check_output(
            [sys.executable, __file__, "_worker", version, str(seed)],
            text=True,
            env=dict(
                os.environ,
                PYTHONPATH=str(package.resolve()),
                PYTHONHASHSEED="0",
                OMP_NUM_THREADS="2",
                OPENBLAS_NUM_THREADS="1",
            ),
        )
        print(version, seed, "complete", file=sys.stderr, flush=True)
        return json.loads(out)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return [
            r for seed_rows in pool.map(one, SEEDS["pilot"] + SEEDS["fresh"]) for r in seed_rows
        ]


def merge(results, checksums):
    rows = []
    for a, b in zip(*results, strict=True):
        left, right = a.pop("methods"), b.pop("methods")
        if a != b:
            raise RuntimeError("The two package runs did not use identical samples")
        rows.append(
            dict(**a, methods={e: dict(zip(VERSIONS, (left[e], right[e]))) for e in EFFORTS})
        )
    return dict(
        source_sha256=checksums,
        model=SCORES,
        train=TRAIN,
        test=TEST,
        environment=dict(
            sklearn=sklearn.__version__,
            catboost=catboost.__version__,
            numpy=np.__version__,
            pandas=pd.__version__,
        ),
        trials=rows,
        summary={
            series: {
                c: {e: {v: summary(rows, series, c, e, v) for v in VERSIONS} for e in EFFORTS}
                for c in CASES
            }
            for series in SEEDS
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=Path("src"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        checksums = {
            v: snapshot(src, root / v) for v, src in zip(VERSIONS, (args.baseline, args.candidate))
        }
        results = [measure(v, root / v, args.jobs) for v in VERSIONS]
    args.output.write_text(json.dumps(merge(results, checksums), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        with threadpool_limits(limits=2):
            print(json.dumps(evaluate(sys.argv[2], int(sys.argv[3])), allow_nan=False))
    else:
        main()
