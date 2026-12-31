"""Empirical costs of frozen binary decisions and tie-preserving calibration."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from math import fsum

import numpy as np
import pandas as pd

from .operating import _aligned, _inputs, _rate


def _amount(value, n, name, *, scalar=True):
    raw = np.asarray(value)
    if raw.shape != (n,) and not (scalar and raw.ndim == 0):
        raise ValueError(f"{name} must have one value per observation")
    if isinstance(value, pd.Series) and value.dtype.kind in "iuf":
        v = value.to_numpy(dtype=float, na_value=np.nan)
    elif raw.dtype.kind in "iuf":
        v = np.asarray(raw, dtype=float)
    else:
        raise ValueError(f"{name} must be numeric")
    if not np.isfinite(v).all() or (v < 0).any():
        raise ValueError(f"{name} must be finite and nonnegative")
    return v


def _data(y, score, fp_cost, fn_cost, review_cost, sample_weight):
    _aligned(y, score, fp_cost, fn_cost, review_cost, sample_weight)
    if np.iscomplexobj(score) or np.iscomplexobj(y):
        raise ValueError("Labels and scores must be real")
    y, s = _inputs(y, score)
    n = len(y)
    w = 1.0 if sample_weight is None else _amount(sample_weight, n, "sample_weight", scalar=False)
    fp = _amount(fp_cost, n, "fp_cost")
    fn = _amount(fn_cost, n, "fn_cost")
    review = _amount(review_cost, n, "review_cost")
    with np.errstate(over="ignore"):
        pos = w * y
        neg = w * (1 - y)
        missed = pos * fn
        called = w * review + neg * fp
        total_weight = pos.sum() + neg.sum()
        # Validate all decisions before calibration, even if a limit rules one out.
        max_cost = np.maximum(missed, called).sum()
    if not (0 < total_weight < np.inf):
        raise ValueError("sample_weight requires a finite positive sum")
    if not np.isfinite(max_cost):
        raise ValueError("Weighted costs exceed the numeric range")
    return s, pos, neg, missed, called, sample_weight is not None


def _report(data, threshold):
    s, pos, neg, missed, called, weighted = data
    fire = s >= threshold
    silent = ~fire
    mass = fsum if weighted else np.sum
    p, n = mass(pos), mass(neg)
    base = missed.sum()
    valid = not np.isnan(threshold)
    tp = mass(pos[fire]) if valid else np.nan
    fp = mass(neg[fire]) if valid else np.nan
    total = called[fire].sum() + missed[silent].sum() if valid else np.nan
    return dict(
        status="ok" if p and n else "insufficient",
        threshold=threshold,
        rows=len(s),
        tp=tp,
        fp=fp,
        tn=mass(neg[silent]) if valid else np.nan,
        fn=mass(pos[silent]) if valid else np.nan,
        fpr=fp / n if n else np.nan,
        recall=tp / p if p else np.nan,
        monetary_recall=missed[fire].sum() / base if valid and base else np.nan,
        total_cost=total,
        mean_cost=total / (p + n),
        cost_if_silent=base,
        savings=base - total,
    )


def decision_cost(
    y, score, threshold, *, fp_cost=0.0, fn_cost=1.0, review_cost=0.0, sample_weight=None
):
    """Price a frozen score >= threshold rule on observed binary outcomes.

    Each alert incurs review_cost and each false alert additionally incurs fp_cost.
    Each missed positive incurs fn_cost. Prices may be scalars or per-row vectors.
    sample_weight weights both the confusion matrix and the costs. With one class
    absent the available metrics and costs are returned with status='insufficient'.
    """
    if (
        isinstance(threshold, (bool, np.bool_))
        or not isinstance(threshold, (int, float, np.integer, np.floating))
        or np.isnan(threshold)
    ):
        raise ValueError("threshold must be a real scalar, possibly infinite")
    data = _data(y, score, fp_cost, fn_cost, review_cost, sample_weight)
    return pd.DataFrame([_report(data, float(threshold))])


def _boundary(values, ends, limit, *, weighted, upper):
    """Last FPR-admissible or first recall-admissible prefix, including ties."""
    if upper and limit == 1:
        return len(ends) - 1
    if not upper and limit == 0:
        return 0
    prefix = np.cumsum(values)
    rates = np.r_[0.0, prefix[ends[1:] - 1] / prefix[-1]]
    if upper:
        i = int(np.searchsorted(rates, limit, side="right")) - 1
    else:
        i = int(np.searchsorted(rates, limit, side="left"))
    if not weighted:
        return i
    # Long floating cumulative sums may cross a strict cap by rounding error.
    # Check the transition using exactly the same sum as the returned report.
    total = fsum(values)

    def rate(end):
        return fsum(values[:end]) / total

    if upper:
        if rate(ends[i]) <= limit and (i == len(ends) - 1 or rate(ends[i + 1]) > limit):
            return i
        return bisect_right(ends, limit, key=rate) - 1
    if rate(ends[i]) >= limit and (i == 0 or rate(ends[i - 1]) < limit):
        return i
    return bisect_left(ends, limit, key=rate)


def _candidates(data, max_fpr, min_recall, objective):
    s, pos, neg, missed, called, weighted = data
    order = np.argsort(-s, kind="stable")
    scores = s[order]
    # Prefix length zero is the silent policy. Never cut inside an equal-score group.
    ends = np.r_[0, np.flatnonzero(scores[1:] != scores[:-1]) + 1, len(s)]

    right = _boundary(neg[order], ends, max_fpr, weighted=weighted, upper=True)
    left = _boundary(pos[order], ends, min_recall, weighted=weighted, upper=False)
    feasible = left <= right
    best = right
    if objective == "cost" and feasible and left < right:
        # Subtract unavoidable per-row expenses. Equal-price decisions now
        # contribute exactly zero regardless of how many such rows we see.
        # Sum nonnegative excess costs separately to avoid cancellation.
        extra = called - missed
        cost = np.zeros(len(ends))
        cost[1:] = np.cumsum(np.maximum(extra[order], 0), dtype=np.longdouble)[ends[1:] - 1]
        cost[:-1] += np.cumsum(np.maximum(-extra[order[::-1]], 0), dtype=np.longdouble)[
            len(s) - ends[:-1] - 1
        ]
        # Among equal minima take the longest prefix for maximal recall.
        best -= int(np.argmin(cost[left : right + 1][::-1]))
    # Dropping trailing groups with no positive mass preserves recall, cannot
    # increase cost and minimizes FP. This also resolves zero-weight ties.
    positive = np.flatnonzero(pos[order[: ends[best]]])
    size = ends[ends.searchsorted(positive[-1] + 1)] if positive.size else 0
    return float(scores[size - 1]) if size else np.inf, feasible


def optimize_cutoff(
    y,
    score,
    *,
    max_fpr=1.0,
    min_recall=0.0,
    objective="recall",
    fp_cost=0.0,
    fn_cost=1.0,
    review_cost=0.0,
    sample_weight=None,
):
    """Select a calibration threshold under empirical FPR and recall constraints.

    Maximize recall then minimize cost, or with objective='cost' minimize mean
    cost then maximize recall. Remaining ties favor fewer false positives and
    higher thresholds. If min_recall is impossible, report the best attainable
    recall under max_fpr with status='infeasible'. A missing class gives status
    'insufficient' and no threshold. Audit on separate, mature future outcomes.
    """
    max_fpr = _rate(max_fpr, "max_fpr", endpoints=True)
    min_recall = _rate(min_recall, "min_recall", endpoints=True)
    if not isinstance(objective, str) or objective not in ("recall", "cost"):
        raise ValueError("objective must be 'recall' or 'cost'")
    data = _data(y, score, fp_cost, fn_cost, review_cost, sample_weight)
    if data[1].any() and data[2].any():
        threshold, feasible = _candidates(data, max_fpr, min_recall, objective)
    else:
        threshold, feasible = np.nan, False
    result = _report(data, threshold)
    if not feasible and result["status"] == "ok":
        result["status"] = "infeasible"
    return pd.DataFrame([{**result, "feasible": feasible}])
