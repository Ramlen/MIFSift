"""Pair the two versions on the 0.10.5 noise controls and on drift challenges.

python benchmarks/noise_0106.py --baseline .baseline --candidate src --output results --jobs 3

Each effort/version is measured in a separate Python process. The timer includes
auto_select and transformation of both periods. Sample preparation, computation
of support diagnostics and the external classifier are outside the timer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import catboost
import drift_0106 as drift
import noise_0105 as noise
import numpy as np
import pandas as pd
import sklearn
from auto_0103 import EFFORTS, SCORES, rss, snapshot
from noise_0105 import TEST, TRAIN, sources
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

VERSIONS = ("0.10.5", "0.10.6")
SUITES = {"noise": noise, "drift": drift}


def sample(suite, case, seed):
    if suite == "drift":
        return drift.sample(case, seed)
    frame, y, signal = noise.sample(case, seed)
    return frame, y, signal, signal, None, None


def metadata(suite, case, seed, frame, y, prior, signal, transition, alternative):
    digest = hashlib.sha256(frame.to_numpy(dtype="<f8").tobytes() + y.tobytes()).hexdigest()
    series = next(label for label, seeds in SUITES[suite].SEEDS.items() if seed in seeds)
    row = dict(
        dataset=case,
        seed=seed,
        series=series,
        data_sha256=digest,
        prior=prior,
        signal=signal,
        transition=transition,
        positives=int(y[TRAIN:].sum()),
    )
    if alternative is not None:
        row["constant_regime_sha256"] = hashlib.sha256(alternative.tobytes()).hexdigest()
    return row


def external_predictions(train, future, y, start=0):
    if train.shape[1] == 0:
        return np.full(len(future), y[start:].mean())
    model = catboost.CatBoostClassifier(**SCORES).fit(train.iloc[start:], y[start:])
    return model.predict_proba(future, thread_count=2)[:, 1]


def counts(inputs, generated, prior, signal):
    """Trace every returned column, including indirect participation in recipes."""
    historical = set(prior)
    active = set(signal)
    relevant = active | historical
    raw = set(inputs) - set(generated)
    parents = set().union(*inputs.values())
    noise_inputs = parents - relevant
    raw_noise = len(raw - relevant)
    pure_noise = sum(relevant.isdisjoint(inputs[c]) for c in generated)
    mixed = sum(
        bool(set(inputs[c]) & relevant) and bool(set(inputs[c]) & noise_inputs) for c in generated
    )
    return dict(
        width=len(inputs),
        raw_noise=raw_noise,
        pure_noise=pure_noise,
        mixed=mixed,
        noise_outputs=raw_noise + pure_noise,
        noise_inputs=len(noise_inputs),
        stale_inputs=len(parents & (historical - active)),
        unsupported_outputs=sum(active.isdisjoint(cols) for cols in inputs.values()),
        all_signal_inputs=active <= parents if active else None,
        new_signal_inputs=(active - historical) <= parents if active - historical else None,
    )


def diagnostics(op, columns, relevant):
    """Audit the diagnostic panel separately from the features used by the model."""
    status = {r.feature: r.status for r in op.stability_.itertuples() if r.feature in columns}
    checks = op.family_loco_
    shadow = op.shadow_report_
    raw_only = not shadow.empty and set(shadow.feature) <= set(columns)
    stats = None
    if raw_only:
        # A fixed 10% reference line for inspecting the empirical estimates.
        # This is not a selection rule and does not change the fitted model.
        eligible = shadow[shadow.estimated_fdp <= 0.10]
        stats = dict(tested=len(shadow), discoveries=0, expected_false=0.0, noise=0)
        if not eligible.empty:
            edge = eligible.loc[eligible.discoveries.idxmax()]
            names = set(shadow.loc[shadow.statistic >= edge.statistic, "feature"])
            assert len(names) == edge.discoveries
            stats.update(
                discoveries=len(names),
                expected_false=float(edge.expected_false),
                noise=len(names - relevant),
            )
    return dict(
        status=status,
        shadow=stats,
        loco_checks=len(checks),
        loco_accepted=int(checks.accepted.sum()) if len(checks) else 0,
    )


def evaluate(suite, case, seed, effort, version):
    import mifsift as ms

    if ms.__version__ != version:
        raise RuntimeError(f"Expected {version}, imported {ms.__version__}")
    frame, y, prior, signal, _transition, alternative = sample(suite, case, seed)
    early, late = frame.iloc[:TRAIN], frame.iloc[TRAIN:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
        start = perf_counter()
        op = ms.auto_select(early, y[:TRAIN], effort=effort)
        train = op.transform(early)
        future = op.transform(late)
        seconds = perf_counter() - start
        peak = rss()
    if peak is None:
        raise RuntimeError("The benchmark requires process peak RSS via resource.getrusage")
    assert train.index.equals(early.index) and future.index.equals(late.index)
    inputs = sources(op)
    assert list(inputs) == list(train) == list(future)
    assert all(cols and set(cols) <= set(frame) for cols in inputs.values())
    assert list(op.confirmed_features_) == (list(inputs) if op.audit_.iloc[0].confirmed else [])
    generated = op.report_.loc[
        op.report_.selected & (op.report_.source != "input"), "feature"
    ].tolist()
    pred = external_predictions(train, future, y[:TRAIN])
    result = dict(
        ap=float(average_precision_score(y[TRAIN:], pred)),
        seconds=round(seconds, 6),
        peak_mib=peak,
        decision=op.audit_.iloc[0].decision,
        sources=inputs,
        generated=generated,
        families=list(op.generation_),
        skipped=int(op.generation_plan_.action.eq("skip").sum()),
        **counts(inputs, generated, prior, signal),
    )
    if suite == "drift":
        recent = external_predictions(train, future, y[:TRAIN], TRAIN // 2)
        result["recent_ap"] = float(average_precision_score(y[TRAIN:], recent))
        if alternative is not None:
            result["constant_regime_ap"] = float(average_precision_score(alternative, pred))
    if version == VERSIONS[1]:
        actual = {
            r.feature: sorted(set(r.sources)) for r in op.passport_.itertuples() if r.selected
        }
        assert actual == inputs
        result.update(diagnostics(op, frame.columns, set(prior) | set(signal)))
    return result


def compare(task):
    root, versions, suite, case, seed, effort = task
    out = {}
    for version in versions:
        flags = dict(
            PYTHONPATH=str(root / version),
            PYTHONHASHSEED="0",
            LOKY_MAX_CPU_COUNT="2",
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",
        )
        cmd = [sys.executable, __file__, "_worker", suite, case, str(seed), effort, version]
        out[version] = json.loads(
            subprocess.check_output(cmd, text=True, env={**os.environ, **flags})
        )
    print(suite, case, seed, effort, *(round(r["ap"], 6) for r in out.values()), flush=True)
    return (case, seed, effort), out


def summarize(rows, versions):
    summary = {}
    for label in sorted({r["series"] for r in rows}):
        section = summary[label] = {}
        for case in sorted({r["dataset"] for r in rows if r["series"] == label}):
            pairs = [
                r["methods"][e]
                for r in rows
                for e in EFFORTS
                if r["series"] == label and r["dataset"] == case
            ]
            block = section[case] = {}
            for v in versions:
                obs = [p[v] for p in pairs]
                block[v] = dict(
                    runs=len(obs),
                    ap=mean(r["ap"] for r in obs),
                    width=mean(r["width"] for r in obs),
                    seconds=median(r["seconds"] for r in obs),
                    peak_mib=median(r["peak_mib"] for r in obs),
                    noise_inputs=mean(r["noise_inputs"] for r in obs),
                    noise_outputs=mean(r["noise_outputs"] for r in obs),
                    confirmed=sum(r["decision"] == "confirmed" for r in obs),
                    has_noise=sum(r["noise_inputs"] > 0 for r in obs),
                    all_signal_inputs=sum(r["all_signal_inputs"] for r in obs)
                    if obs[0]["all_signal_inputs"] is not None
                    else None,
                )
    return summary


def tasks(suite, root, versions, first_series=False):
    for series, seeds in SUITES[suite].SEEDS.items():
        for i, seed in enumerate(seeds):
            for j, case in enumerate(SUITES[suite].CASES):
                for k, effort in enumerate(EFFORTS):
                    order = versions[::-1] if (i + j + k) % 2 else versions
                    yield root, order, suite, case, seed, effort
        if first_series:
            break


def assemble(suite, results, checksums):
    rows = []
    for case, seed, effort in results:
        if effort != EFFORTS[0]:
            continue
        row = metadata(suite, case, seed, *sample(suite, case, seed))
        row["methods"] = {e: {v: results[(case, seed, e)][v] for v in checksums} for e in EFFORTS}
        rows.append(row)
    return dict(
        source_sha256=checksums,
        model=SCORES,
        train=TRAIN,
        test=TEST,
        environment=dict(
            python=platform.python_version(),
            sklearn=sklearn.__version__,
            catboost=catboost.__version__,
            numpy=np.__version__,
            pandas=pd.__version__,
        ),
        trials=rows,
        summary=summarize(rows, checksums),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=Path("src"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--series", choices=SUITES, nargs="+", default=list(SUITES))
    parser.add_argument("--first-series", action="store_true")
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    versions = VERSIONS[:1] if args.baseline_only else VERSIONS
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(max_workers=args.jobs) as pool:
        root = Path(folder).resolve()
        checksums = {
            v: snapshot(src, root / v) for v, src in zip(versions, (args.baseline, args.candidate))
        }
        for suite in args.series:
            results = dict(pool.map(compare, tasks(suite, root, versions, args.first_series)))
            report = assemble(suite, results, checksums)
            (args.output / f"{suite}_0106.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        with threadpool_limits(limits=2):
            print(
                json.dumps(
                    evaluate(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6]),
                    allow_nan=False,
                )
            )
    else:
        main()
