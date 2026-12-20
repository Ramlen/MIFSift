"""Compare selector policies on expanding training prefixes, then refit before audit."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .consensus import FAMILY
from .temporal import periods
from .validation import Evaluator


def proposals(report, duplicate, limit):
    """Deduplicate by discovery data, preserving each selector's own order."""
    for method, rows in report.groupby("method", sort=False):
        names = rows.loc[rows.selected, "feature"]
        yield method, tuple(dict.fromkeys(duplicate.get(c, c) for c in names))[:limit]


def compete(
    d,
    screen,
    tune,
    discover,
    model,
    plan,
    metric,
    limit,
    windows,
    penalty,
    stability,
    allow_fallback,
):
    """Return policy diagnostics. The audit rows are never supplied to a contender."""
    parts = periods(d, tune, windows) or [np.arange(len(tune))]
    weights = np.arange(1, len(parts) + 1, dtype=float)
    weights /= weights.sum()
    trace = []
    fits = 0
    for fold, positions in enumerate(parts, 1):
        history = np.concatenate((screen, tune[: positions[0]]))
        validation = tune[positions]
        report, _, duplicate, _ = discover(history, False)
        judge = Evaluator(d, history, validation, model, plan, metric)
        for method, names in proposals(report, duplicate, limit):
            score = judge.score(names)
            delta = judge.delta(names)
            trace.append(
                dict(
                    step=len(trace),
                    action="validate",
                    method=method,
                    window=fold,
                    n_train=len(history),
                    n_scored=len(validation),
                    positives=int(d.y[validation].sum()),
                    weight=weights[fold - 1],
                    features=names,
                    baseline=judge.base,
                    score=score,
                    gain=delta,
                    penalized_gain=delta - penalty * len(names),
                )
            )
        fits += len(judge.cache)
        del judge, report
    trace = pd.DataFrame(trace)
    summary = []
    for method, rows in trace.groupby("method", sort=False):
        gains = rows.gain.to_numpy()
        se = float(gains.std(ddof=1) / np.sqrt(len(gains))) if len(gains) > 1 else 0.0
        summary.append(
            dict(
                method=method,
                family=FAMILY.get(method, "diagnostic"),
                metric=metric,
                model=model,
                n_scored=len(tune),
                positives=int(d.y[tune].sum()),
                baseline=float(weights @ rows.baseline),
                score=float(weights @ rows.score),
                gain=float(weights @ gains),
                window_gains=tuple(gains),
                window_weights=tuple(weights),
                window_features=tuple(rows.features),
                time_windows=len(parts),
                block_se=se,
                stability_blocks=len(parts) if len(parts) > 1 else 0,
                mean_size=float(weights @ rows.features.map(len)),
                penalized_gain=float(weights @ rows.penalized_gain) - stability * se,
            )
        )
    # Lock the order before refitting. Smaller sets break ties, then method order.
    summary.sort(key=lambda r: (-round(r["penalized_gain"], 12), r["mean_size"]))
    train = np.concatenate((screen, tune))
    report, ranking, duplicate, proxies = discover(train, True)
    options = dict(proposals(report, duplicate, limit))
    for row in summary:
        row["features"] = options[row["method"]]
        row["size"] = row["n_selected"] = len(row["features"])
    best = next((r for r in summary if r["features"] and r["mean_size"] > 0), None)
    weak = bool(best and best["penalized_gain"] <= 1e-12)
    if weak and not allow_fallback:
        best = None
    winner = best["method"] if best else None
    selected = list(best["features"]) if best else []
    overview = pd.DataFrame(summary)
    overview["winner"] = overview.method == winner
    ranking["recommended"] = ranking.feature.isin(selected)
    ranking["duplicate_of"] = pd.Series([duplicate.get(c) for c in ranking.feature], dtype=object)
    ranking["decision"] = [
        "target_proxy"
        if c in proxies
        else "duplicate"
        if c in duplicate
        else "recommended"
        if c in selected
        else "not_retained"
        if n
        else "no_support"
        for c, n in zip(ranking.feature, ranking.support)
    ]
    ranking["winner_rank"] = ranking.feature.map({c: i for i, c in enumerate(selected, 1)})
    ranking = ranking.sort_values(["winner_rank", "combined_rank"], ignore_index=True)
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    # A policy comparison has no individual leave-one-feature-out estimates.
    ranking["loss_if_removed"] = ranking["block_se"] = np.nan
    return selected, ranking, overview, report, trace, winner, weak, fits
