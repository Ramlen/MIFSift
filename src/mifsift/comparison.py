"""Finite-cohort comparisons of two frozen review queues under arbitrary label delay."""

from __future__ import annotations

from itertools import product
from math import fsum
from numbers import Real

import numpy as np
import pandas as pd

from .alerts import _factorize
from .costs import _amount
from .memory_guard import guard
from .operating import _aligned, _mature

# Decision cells in order (baseline, candidate) = 00, 01, 10, 11.
# In each cell an unknown outcome is allowed to be either 0 or 1.
_CORNERS = np.asarray(list(product((False, True), repeat=4)))


def _binary(values, name):
    if values.dtype.kind in "biuf":
        ok = ((values == 0) | (values == 1)).all()
    else:
        ok = all(isinstance(v, (Real, np.bool_)) and v in (0, 1) for v in values)
    if not ok:
        raise ValueError(f"{name} must contain binary 0/1 values")
    return values.astype(np.uint8, copy=False)


def _vector(v, n, name):
    # A future placeholder like "pending" must not turn earlier integer labels into strings.
    arr = np.asarray(v, dtype=object if isinstance(v, (tuple, list)) else None)
    if arr.shape != (n,):
        raise ValueError(f"{name} must have one value per observation")
    return arr


def _codes(y, baseline, candidate, n, available_at, cutoff):
    """Treat hidden labels as missing before validating their values."""
    mature = _mature(n, available_at, cutoff)
    labels = _vector(y, n, "y")
    known = np.zeros(n, dtype=bool)
    known[mature] = ~pd.isna(labels[mature])
    outcome = np.full(n, 2, dtype=np.uint8)
    outcome[known] = _binary(labels[known], "Observed labels")
    a = _binary(_vector(baseline, n, "baseline"), "baseline")
    b = _binary(_vector(candidate, n, "candidate"), "candidate")
    return (a * 2 + b) * 3 + outcome


def _parts(blocks, n):
    if blocks is None:
        yield None, slice(None)
        return
    codes, keys = _factorize(blocks, n, "blocks")
    guard("compare_alerts blocks", 112 * n + 12288 * len(keys))
    order = np.argsort(codes, kind="stable")
    start = 0
    for name, size in zip(keys, np.bincount(codes)):
        yield name, order[start : start + size]
        start += size


def _mass(code, counts, w, price=1.0):
    """Aggregate before evaluating corners. Only 12 nonnegative masses per price."""
    values = w * price
    if np.ndim(values) == 0:
        return counts * values
    totals = np.zeros(12)
    for k in np.flatnonzero(counts):
        totals[k] = fsum(values[code == k])
    return totals.reshape(4, 3)


def _range(metric, a, b, delta, status, **counts):
    return dict(
        **counts,
        metric=metric,
        status=status,
        baseline_lower=a.min(),
        baseline_upper=a.max(),
        candidate_lower=b.min(),
        candidate_upper=b.max(),
        delta_lower=delta.min(),
        delta_upper=delta.max(),
    )


def _rate_bounds(metric, mass, label, counts):
    # For any assignment, each cell contributes a mass in [0,U] in
    # addition to observed mass. A ratio is linear-fractional in each
    # cell and monotone or constant while its denominator is positive.
    # Both endpoints are attainable even for unequal observation weights.
    seen, unknown = mass[:, label], mass[:, 2]
    corners = _CORNERS if unknown.any() else _CORNERS[:1]
    totals = seen + corners * unknown
    denom = np.array([fsum(row) for row in totals])
    if not denom[0]:
        undefined = np.array([np.nan])
        if not denom.any():
            return _range(metric, undefined, undefined, undefined, "undefined", **counts)
        status = "may_be_undefined"
        totals, denom = totals[denom > 0], denom[denom > 0]
    else:
        status = "bounded" if unknown.any() else "observed"
    a = (totals[:, 2] + totals[:, 3]) / denom
    b = (totals[:, 1] + totals[:, 3]) / denom
    # A shared numerator can dwarf the true paired difference.
    delta = (totals[:, 1] - totals[:, 2]) / denom
    return _range(metric, a, b, delta, status, **counts)


def _cost_bounds(mass, fp, fn, review, prices, counts):
    weight = fsum(mass.ravel())
    if not weight:
        raise ValueError("Each block needs positive total sample weight")

    def absolute(price, fire, silent):
        # The smallest unknown-label charge is zero for both actions.
        # The largest is FP for a review and FN for a silent decision.
        fixed = (
            weight * price,
            *review[fire].ravel(),
            *fp[fire, 0],
            *fn[silent, 1],
        )
        lo = fsum(fixed)
        hi = fsum((*fixed, *fp[fire, 2], *fn[silent, 2]))
        if not np.isfinite(hi):
            raise ValueError("Feature cost exceeds the numeric range")
        return np.array([lo, hi])

    a = absolute(prices[0], [2, 3], [0, 1])
    b = absolute(prices[1], [1, 3], [0, 2])
    # Cancel shared decisions algebraically. On a new alert the possible
    # changes (above the review charge) are -FN and +FP. On a removed
    # alert they are -FP and +FN. The extremes are attained simultaneously.
    fixed = (
        (prices[1] - prices[0]) * weight,
        *review[1],
        *(-review[2]),
        fp[1, 0],
        -fp[2, 0],
        fn[2, 1],
        -fn[1, 1],
    )
    delta = np.array(
        [
            fsum((*fixed, -fn[1, 2], -fp[2, 2])),
            fsum((*fixed, fp[1, 2], fn[2, 2])),
        ]
    )
    status = "bounded" if mass[:, 2].any() else "observed"
    return _range("total_cost", a, b, delta, status, **counts)


def _block(name, code, w, fp_cost, fn_cost, review_cost, prices):
    cells = np.bincount(code, minlength=12).reshape(4, 3)
    counts = dict(
        block=name,
        rows=len(code),
        known=len(code) - cells[:, 2].sum(),
        pending=cells[:, 2].sum(),
        baseline_alerts=cells[2:].sum(),
        candidate_alerts=cells[1::2].sum(),
        baseline_only=cells[2].sum(),
        candidate_only=cells[1].sum(),
        changed_pending=cells[1:3, 2].sum(),
    )
    mass, fp, fn, review = (
        _mass(code, cells, w, price) for price in (1.0, fp_cost, fn_cost, review_cost)
    )
    for table in (mass, fp, fn, review):
        if not np.isfinite(table.sum()):
            raise ValueError("Weights or costs exceed the numeric range")
    yield _cost_bounds(mass, fp, fn, review, prices, counts)
    yield _rate_bounds("recall", mass, 1, counts)
    yield _rate_bounds("fpr", mass, 0, counts)
    yield _rate_bounds("monetary_recall", fn, 1, counts)


def compare_alerts(
    y,
    baseline,
    candidate,
    *,
    available_at=None,
    cutoff=None,
    blocks=None,
    fp_cost=0.0,
    fn_cost=1.0,
    review_cost=0.0,
    baseline_feature_cost=0.0,
    candidate_feature_cost=0.0,
    sample_weight=None,
):
    """Bound the change from baseline to candidate on the same decided cases.

    Pass two fixed 0/1 decision vectors, not scores. Labels are 0, 1 or missing.
    With available_at and cutoff only labels strictly before cutoff are observed.
    All rows remain in the comparison. Decisions, costs and weights must already
    be known. Do not mix populations or use outcomes changed by the intervention.

    Per block return marginal and paired extrema of total cost, recall, FPR and
    loss-weighted recall over all binary completions. Delta is candidate minus
    baseline. Bounds are finite-cohort arithmetic, not confidence intervals.
    When a rate may be undefined, extrema are conditional on a positive
    denominator. A wholly undefined metric has NaN bounds. Costs follow
    decision_cost, with a separate per-scored-row feature price for each model.
    """
    _aligned(
        y, baseline, candidate, available_at, blocks, fp_cost, fn_cost, review_cost, sample_weight
    )
    if not hasattr(y, "__len__") or getattr(y, "ndim", 1) != 1 or not len(y):
        raise ValueError("Require one or more binary labels or placeholders")
    n = len(y)
    guard("compare_alerts", 112 * n)
    codes = _codes(y, baseline, candidate, n, available_at, cutoff)
    prices = []
    for name, value in (
        ("baseline_feature_cost", baseline_feature_cost),
        ("candidate_feature_cost", candidate_feature_cost),
    ):
        price = _amount(value, n, name)
        if price.ndim:
            raise ValueError(f"{name} must be a scalar")
        prices.append(float(price))
    values = [
        1.0 if sample_weight is None else _amount(sample_weight, n, "sample_weight", scalar=False),
        _amount(fp_cost, n, "fp_cost"),
        _amount(fn_cost, n, "fn_cost"),
        _amount(review_cost, n, "review_cost"),
    ]
    rows = []
    with np.errstate(over="raise", invalid="raise"):
        try:
            for name, idx in _parts(blocks, n):
                part = [v[idx] if np.ndim(v) else float(v) for v in values]
                rows.extend(_block(name, codes[idx], *part, prices))
        except (FloatingPointError, OverflowError) as error:
            raise ValueError("Weights or costs exceed the numeric range") from error
    return pd.DataFrame(rows)
