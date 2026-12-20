"""Reproduce the two conditional-selection experiments in isolated MIFSift environments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import compare_versions as public
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

import mifsift as ms

VERSIONS = {"0.6.0": "tournament", "0.7.0": "conditional_tournament"}
SCENARIOS = ("columns", "frozen")
LIMIT = 3
SEED = 42


def anova(x, y):
    """Marginal F only, aggregating one-hot columns by their source feature."""
    if x.isna().any().any():
        x = x.fillna(x.median(numeric_only=True)).fillna(0)
    return public.original.standard(x, y, "anova")


def margins(x, y, xt, offset=None):
    """Raw CatBoost score, with an optional fixed logit added exactly once."""
    cats = [c for c in x if not pd.api.types.is_numeric_dtype(x[c])]
    train = Pool(x, y, cat_features=cats, baseline=offset, thread_count=2)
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
    model.fit(train)
    return model.predict(xt, prediction_type="RawFormulaVal", thread_count=2)


def tournament(x, y, blocks, anchor, offset):
    """Only historical rows are in scope. Equal time blocks stay together."""
    a, b = public.original.boundaries(blocks, [0.6, 0.8])
    groups = np.r_[0, np.cumsum(blocks[1:] != blocks[:-1])]
    candidates = [c for c in x if c != anchor]
    start = perf_counter()
    result = ms.recommend(
        x,
        y,
        features=candidates,
        conditional=[anchor] if offset is None else None,
        baseline=offset,
        baseline_kind="logit",
        strategy=VERSIONS[ms.__version__],
        method=None,
        chronological=True,
        groups=groups,
        split=tuple(np.split(np.arange(len(y)), [a, b])),
        final_model="catboost",
        final_metric="ap",
        top_k=LIMIT,
        device="cpu",
        random_state=SEED,
        on_failure="reject",
    )
    audit = result.audit.iloc[0]
    added = result.features_to_add
    if audit.fallback or (added and not audit.confirmed):
        raise ValueError("An unconfirmed conditional proposal cannot be deployed")
    print(f"{ms.__version__}: {perf_counter() - start:.2f}s, {audit.decision}", flush=True)
    detail = {}
    if "winning_prefix" in audit:
        detail["winning_prefix"] = int(audit.winning_prefix) if audit.winner else None
    return added, dict(
        **detail,
        version=ms.__version__,
        proposed=result.selected_features,
        decision=audit.decision,
        reason=audit.decision_reason,
        audit_gain=float(audit.gain),
        winner=None if pd.isna(audit.winner) else audit.winner,
        screen_n=a,
        tune_n=b - a,
        audit_n=len(y) - b,
        windows=int(audit.time_windows),
    )


def read_choices(paths, *, replay=False):
    """Require one complete run per version before the external test is scored."""
    choices = {}
    for path in paths:
        for record in json.loads(path.read_text(encoding="utf-8")):
            if replay:
                if record["method"] in ("base", "anova"):
                    continue
                # Never reuse published test statistics, even when they are present.
                for field in ("test_n", "positives", "k", "ap", "delta_ap", "auc"):
                    record.pop(field)
            key = tuple(record[k] for k in ("dataset", "fold", "scenario", "method"))
            if key in choices or record["method"] != VERSIONS[record["version"]]:
                raise ValueError(f"Duplicated or mislabeled selection: {key}")
            choices[key] = record
    expected = {
        (ds, fold, scenario, method)
        for ds in public.DATASETS
        for fold in (1, 2, 3)
        for scenario in SCENARIOS
        for method in VERSIONS.values()
    }
    if set(choices) != expected:
        raise ValueError(f"Unexpected or missing selections: {set(choices) ^ expected}")
    return choices


def evaluate(train, labels, test, y_test, anchor, offset, test_score, policies):
    """Fit the same downstream model in source-column order for each locked policy."""
    for policy in policies:
        added = policy["features"]
        cols = [c for c in train if c in added and c != anchor]
        if len(cols) != len(added) or len(cols) > LIMIT:
            raise ValueError("Invalid selected features")
        if offset is None:
            prediction = public.original.predict(train, labels, test, [anchor, *cols])
        else:
            correction = margins(train[cols], labels, test[cols], offset) if cols else 0.0
            prediction = expit(test_score + correction)
        ap = float(average_precision_score(y_test, prediction))
        if policy["method"] == "base":
            base_ap = ap
        yield dict(
            **policy,
            test_n=len(y_test),
            positives=int(y_test.sum()),
            k=len(added),
            ap=ap,
            delta_ap=ap - base_ap,
            auc=float(roc_auc_score(y_test, prediction)),
        )


def experiment(folder, dataset, download=False, choices=None):
    """Lock proposals in two separate runs. Only the evaluation stage computes test metrics."""
    x, y, clock = public.load_data(folder, dataset, download)
    cuts = public.original.boundaries(clock, [0.4, 0.6, 0.8, 1.0])
    pilot = public.original.boundaries(clock[: cuts[0]], [0.25])[0]
    anchor = anova(x.iloc[:pilot], y[:pilot])[0]
    candidates = [c for c in x if c != anchor]
    for fold, (i, j) in enumerate(zip(cuts, cuts[1:]), 1):
        for scenario in SCENARIOS:
            print(dataset, fold, scenario, anchor, flush=True)
            frozen = scenario == "frozen"
            h = public.original.boundaries(clock[:i], [0.25])[0] if frozen else 0
            if clock[i - 1] == clock[i] or (frozen and (h < pilot or clock[h - 1] == clock[h])):
                raise ValueError("Invalid history boundary")
            context = dict(
                dataset=dataset,
                fold=fold,
                scenario=scenario,
                anchor=anchor,
                pilot_n=pilot,
                history_n=i,
                frozen_fit_n=h,
                selection_n=i - h,
            )
            train = x.iloc[h:i]
            labels = y[h:i]
            offset = test_score = None
            if frozen:
                # The selector cannot access the base column, the fitting period
                # of the frozen model or its predictions on future test rows.
                end = i if choices is None else j
                scores = margins(x.iloc[:h][[anchor]], y[:h], x.iloc[h:end][[anchor]])
                offset, test_score = np.split(scores, [i - h])
                train = train[candidates]
            if choices is None:
                selected, audit = tournament(train, labels, clock[h:i], anchor, offset)
                yield dict(**context, method=VERSIONS[ms.__version__], features=selected, **audit)
                continue
            policies = [
                dict(**context, method="base", features=[]),
                dict(**context, method="anova", features=anova(train[candidates], labels)[:LIMIT]),
            ]
            for method in VERSIONS.values():
                locked = choices[dataset, fold, scenario, method]
                if any(locked[k] != value for k, value in context.items()):
                    raise ValueError("The two runs do not share the same history and base column")
                a, b = public.original.boundaries(clock[h:i], [0.6, 0.8])
                if (locked["screen_n"], locked["tune_n"], locked["audit_n"]) != (
                    a,
                    b - a,
                    i - h - b,
                ):
                    raise ValueError("Unexpected internal time partitions")
                expected = locked["proposed"] if locked["decision"] == "confirmed" else []
                if locked["features"] != expected:
                    raise ValueError("Invalid strict audit decision")
                policies.append(locked)
            yield from evaluate(
                train, labels, x.iloc[i:j], y[i:j], anchor, offset, test_score, policies
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".benchmark-data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--merge", type=Path, nargs=2, help="Score two locked selection runs")
    stage.add_argument("--replay", type=Path, help="Recompute metrics using published choices")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        choices = None
        if args.replay:
            choices = read_choices([args.replay], replay=True)
        elif args.merge:
            choices = read_choices(args.merge)
        if not choices and ms.__version__ not in VERSIONS:
            raise ValueError(f"Expected an installation of {tuple(VERSIONS)}")
        rows = [
            r for ds in public.DATASETS for r in experiment(args.data, ds, args.download, choices)
        ]
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
