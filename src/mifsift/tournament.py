"""Compare selector policies on expanding training prefixes, then refit before audit."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

from .consensus import FAMILY
from .models import binary
from .temporal import periods
from .validation import Evaluator


def proposals(report, duplicate, limit):
    """Deduplicate by discovery data, preserving each selector's own order."""
    for method, rows in report.groupby("method", sort=False):
        names = rows.loc[rows.selected, "feature"]
        yield method, tuple(dict.fromkeys(duplicate.get(c, c) for c in names))[:limit]


def _finish(result, summary, trace, fits, allow_fallback):
    """Attach the winning policy to the final, pre-audit screen."""
    report, ranking, duplicate, proxies = result
    options = dict(proposals(report, duplicate, max(r["prefix"] for r in summary)))
    for row in summary:
        names = options.get(row["method"], ())[: row["prefix"]]
        row.update(features=names, size=len(names), n_selected=len(names))
    best = next(
        (r for r in summary if not r["eliminated"] and r["features"] and r["mean_size"] > 0), None
    )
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
    return selected, ranking, overview, report, pd.DataFrame(trace), winner, weak, fits


def _order(row):
    # Stable sort preserves caller order in exact ties.
    return -round(row["penalized_gain"], 12), row["mean_size"]


def _summarize(rows, metric, model, stability):
    """Score one fixed (selector, prefix length) policy over the windows it saw."""
    w = np.arange(1, len(rows) + 1, dtype=float)
    w /= w.sum()
    gains = np.array([r["gain"] for r in rows])
    sizes = [len(r["features"]) for r in rows]
    se = float(gains.std(ddof=1) / np.sqrt(len(rows))) if len(rows) > 1 else 0.0
    method = rows[0]["method"]
    return dict(
        method=method,
        family=FAMILY.get(method, "diagnostic"),
        prefix=rows[0]["prefix"],
        metric=metric,
        model=model,
        time_windows=len(rows),
        n_scored=sum(r["n_scored"] for r in rows),
        positives=sum(r["positives"] for r in rows),
        baseline=float(w @ [r["baseline"] for r in rows]),
        score=float(w @ [r["score"] for r in rows]),
        gain=float(w @ gains),
        window_gains=tuple(gains),
        window_weights=tuple(w),
        window_features=tuple(r["features"] for r in rows),
        block_se=se,
        stability_blocks=len(rows) if len(rows) > 1 else 0,
        mean_size=float(w @ sizes),
        penalized_gain=float(w @ [r["penalized_gain"] for r in rows]) - stability * se,
        eliminated=False,
        eliminated_after=None,
    )


def _leaders(records, active, metric, model, stability):
    """Choose one prefix per selector using the same prefix across all past windows."""
    leaders = []
    for method in active:
        candidates = [
            _summarize(rows, metric, model, stability)
            for (name, _), rows in records.items()
            if name == method
        ]
        leaders.append(min(candidates, key=_order))
    return sorted(leaders, key=_order)


def _prune(leaders, fold):
    """Keep the leading half, at least two finalists, and all score ties at the cutoff."""
    count = max(2, (len(leaders) + 1) // 2)
    if count >= len(leaders):
        return []
    cutoff = _order(leaders[count - 1])[0]
    dropped = [row for row in leaders[count:] if _order(row)[0] > cutoff]
    for row in dropped:
        row.update(eliminated=True, eliminated_after=fold)
    return dropped


def _prefixes(limit):
    """A logarithmic grid plus the exact user limit."""
    return tuple(sorted({limit, *(1 << i for i in range(limit.bit_length()))}))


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
    *,
    elimination=False,
    conditional=False,
):
    """Compare methods on expanding prefixes. Audit rows never enter the competition."""
    parts = periods(d, tune, windows) or [np.arange(len(tune))]
    prefixes = _prefixes(min(limit, len(d.features))) if conditional else (limit,)
    active = None
    trace, dropped, records = [], [], {}
    fits = 0
    for fold, positions in enumerate(parts, 1):
        history = np.concatenate((screen, tune[: positions[0]]))
        validation = tune[positions]
        if hasattr(d, "asof"):
            history = d.asof.training(history, validation)
            if len(np.unique(d.y[history])) < 2:
                raise ValueError("Too few mature training classes for tournament")
        report, _, duplicate, _ = discover(history, False, active)
        options = dict(proposals(report, duplicate, limit))
        if active is None:
            active = list(options)
        judge = Evaluator(d, history, validation, model, plan, metric)
        base = judge.base
        frozen = None
        if conditional and d.base_margin is not None:
            frozen = judge.measure(binary(expit(d.base_margin[validation])))
            # A correction must improve on the stronger reference in each window.
            base = (max if d.objective.greater_is_better else min)(base, frozen)
        positives = int(d.y[validation].sum())
        for method, names in options.items():
            for prefix in prefixes:
                selected = names[:prefix]
                score = judge.score(selected)
                delta = d.objective.delta(base, score)
                row = dict(
                    step=len(trace),
                    action="validate",
                    method=method,
                    prefix=prefix,
                    window=fold,
                    n_train=len(history),
                    n_scored=len(validation),
                    positives=positives,
                    weight=2 * fold / (len(parts) * (len(parts) + 1)),
                    features=selected,
                    baseline=base,
                    refitted_baseline=judge.base,
                    frozen_score=frozen,
                    score=score,
                    gain=delta,
                    penalized_gain=delta - penalty * len(selected),
                    eliminated=False,
                )
                trace.append(row)
                records.setdefault((method, prefix), []).append(row)
        fits += len(judge.cache)
        del judge, report
        if elimination and fold < len(parts) and len(active) > 2:
            losers = _prune(_leaders(records, active, metric, model, stability), fold)
            excluded = {r["method"] for r in losers}
            for r in trace:
                if r["window"] == fold and r["method"] in excluded:
                    r["eliminated"] = True
            active = [name for name in active if name not in excluded]
            dropped.extend(losers)

    leaders = _leaders(records, active, metric, model, stability)
    # Eliminated selectors remain visible in overview and trace only. Their shorter
    # histories cannot compete with finalists and their filters are never run again.
    result = discover(np.concatenate((screen, tune)), True, active)
    return _finish(result, leaders + dropped, trace, fits, allow_fallback)


def _guard_challengers(summary, trace, judge, windows):
    """Charge the expanded pool for uncertainty against the best original proposal.

    A paired one-standard-error heuristic, not a significance test. All estimates
    are computed on the tuning set. No winner or model is changed after audit.
    """
    challengers = {"extra_trees", "sklearn_mi"}
    anchors = [r for r in summary if r["method"] not in challengers and r["mean_size"]]
    if not anchors:
        for record in (*summary, *trace):
            record.update(
                reference_method=None, switch_se=0.0, switch_blocks=0, switch_allowed=True
            )
        return
    anchor = min(anchors, key=_order)
    ref = anchor["window_features"][0]
    for row, step in zip(summary, trace):
        names = step["features"]
        penalty = 0.0
        if row["method"] in challengers and names and judge.parts:
            penalty = judge.spread(names, ref)
        # On ordered data a single lucky recent window can overwhelm earlier
        # losses. Require replication when the caller requested multiple periods.
        allowed = True
        if row["method"] in challengers and judge.source.temporal and windows > 1:
            allowed = len(judge.windows) > 1 and all(
                new >= old - 1e-12 for new, old in zip(row["window_gains"], anchor["window_gains"])
            )
        info = dict(
            reference_method=anchor["method"],
            switch_se=penalty,
            switch_blocks=len(judge.parts),
            switch_allowed=allowed,
            penalized_gain=row["gain"] - penalty,
        )
        row.update(info)
        step.update(info)


def budgeted(
    d, screen, tune, discover, model, plan, limit, windows, allow_fallback, *, guard=False
):
    """One frozen proposal per cheap filter, one fit per distinct nonempty set."""
    result = discover(screen, True)
    report, _, duplicate, _ = result
    judge = Evaluator(
        d,
        screen,
        tune,
        model,
        plan,
        d.objective.key,
        blocks=5 if guard else 1,
        time_windows=windows,
    )
    trace, summary = [], []
    weights = tuple(judge.weights) or (1.0,)
    positives = int(d.y[tune].sum())
    for method, names in proposals(report, duplicate, limit):
        score = judge.score(names)
        delta = judge.delta(names)
        gains = judge.window_gains(names)
        se = float(np.std(gains, ddof=1) / np.sqrt(len(gains))) if len(gains) > 1 else 0.0
        row = dict(
            method=method,
            prefix=limit,
            n_scored=len(tune),
            positives=positives,
            baseline=judge.base,
            score=score,
            gain=delta,
            penalized_gain=delta,
            window_gains=gains,
            window_weights=weights,
            time_windows=len(weights),
        )
        trace.append(
            dict(step=len(trace), action="validate", n_train=len(screen), features=names, **row)
        )
        summary.append(
            dict(
                **row,
                family=FAMILY[method],
                model=model,
                metric=d.objective.key,
                mean_size=len(names),
                window_features=(names,) * len(weights),
                block_se=se,
                stability_blocks=len(weights) if len(weights) > 1 else 0,
                eliminated=False,
                eliminated_after=None,
            )
        )
    if guard:
        _guard_challengers(summary, trace, judge, windows)
    summary.sort(key=lambda r: (not r.get("switch_allowed", True), _order(r)))
    return _finish(result, summary, trace, len(judge.cache), allow_fallback)
