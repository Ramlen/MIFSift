"""Hard limits on a finite scoring cohort, without looking at outcomes."""

from __future__ import annotations

from collections.abc import Mapping
from math import ceil
from numbers import Integral

import numpy as np
import pandas as pd

from .memory_guard import guard
from .operating import _aligned, _rate, _scores


def _count(limit):
    if isinstance(limit, (bool, np.bool_)) or not isinstance(limit, Integral) or limit < 0:
        raise ValueError("max_alerts must be a non-negative integer")
    return int(limit)


def _threshold(value):
    if isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)):
        return int(value)
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or np.isnan(value)
    ):
        raise ValueError("threshold must be a real scalar, possibly infinite")
    return float(value)


def _ordered(score, threshold):
    """Keep distinct signed and unsigned 64-bit priorities distinct, even above 2**53."""
    dtype = getattr(score, "dtype", None)
    if pd.api.types.is_integer_dtype(dtype) and hasattr(score, "to_numpy"):
        if score.ndim != 1 or pd.isna(score).any():
            raise ValueError("Require one finite score per observation")
        values = score.to_numpy(dtype=getattr(dtype, "numpy_dtype", dtype))
    else:
        values = np.asarray(score)
    if (
        values.ndim == 1
        and len(values)
        and (
            values.dtype.kind == "O"
            or (values.dtype.kind == "f" and isinstance(score, (list, tuple)))
        )
    ):
        # NumPy may guess float64 for an integer list such as [0, 2**64-1].
        # Do not use the already-rounded array to recover the original order.
        original = score if isinstance(score, (list, tuple)) else values
        if all(isinstance(v, Integral) for v in original):
            low, high = min(map(int, original)), max(map(int, original))
            if 0 <= low <= high < 2**64:
                values = np.asarray(original, dtype=np.uint64)
            elif -(2**63) <= low <= high < 2**63:
                values = np.asarray(original, dtype=np.int64)
            else:
                raise ValueError(
                    "Integer priorities must fit in one signed or unsigned 64-bit type"
                )
    if values.ndim != 1 or values.dtype.kind not in "iu":
        return _scores(values), threshold
    info = np.iinfo(values.dtype)
    if threshold <= int(info.min):
        bound = -np.inf
    elif threshold > int(info.max):
        bound = np.inf
    else:
        bound = values.dtype.type(ceil(threshold))
    return values, bound


def _factorize(v, n, name, sort=False):
    if np.ndim(v) != 1 or len(v) != n:
        raise ValueError(f"{name} must have one value per score")
    try:
        labels, keys = pd.factorize(pd.Series(v, copy=False), sort=sort)
    except (ValueError, TypeError) as e:
        raise ValueError(f"{name} must contain comparable scalar keys") from e
    if (labels < 0).any():
        raise ValueError(f"Missing values in {name}")
    return labels, keys


def _floor(rate, sizes):
    # 0.58 * 100 can round down to 57.999... . Compare the actual fraction,
    # including limits immediately below an admissible rate. Sizes are positive.
    m = np.floor(rate * sizes).astype(np.int64)
    m += (m + 1) / sizes <= rate
    m -= m / sizes > rate
    return m


def _limits(groups, keys, sizes, count, rate, fpr, prevalence):
    cap = sizes.copy()
    if isinstance(count, Mapping):
        if groups is None:
            raise ValueError("Per-group max_alerts requires groups")
        for value in count.values():
            _count(value)
        for i, k in enumerate(keys):
            if k not in count:
                raise ValueError("Missing max_alerts for an observed group")
            cap[i] = min(cap[i], count[k])
    elif count is not None:
        cap = np.minimum(cap, min(_count(count), int(sizes.sum())))
    if rate is not None:
        rate = _rate(rate, "max_alert_rate", endpoints=True)
        cap = np.minimum(cap, _floor(rate, sizes))
    minimum = None
    if fpr is not None or prevalence is not None:
        if fpr is None or prevalence is None:
            raise ValueError("Supply both max_fpr and max_prevalence for a guarded queue")
        fpr = _rate(fpr, "max_fpr", endpoints=True)
        prevalence = _rate(prevalence, "max_prevalence", endpoints=True)
        if prevalence >= 1:
            raise ValueError("max_prevalence must be strictly below 1")
        minimum = sizes - _floor(prevalence, sizes)
        # If at most floor(n*pi) cohort members are positive, any queue
        # has FP <= alerts and TN + FP >= minimum. No label estimates.
        if fpr < 1:
            cap = np.minimum(cap, _floor(fpr, minimum))
    return cap, minimum


def _cohort_mask(s, limit, threshold):
    """Linear-time top-k membership. Never partially include a boundary tie."""
    if limit == 0:
        return np.zeros(len(s), dtype=bool)
    if limit == len(s):
        return s >= threshold
    boundary = np.partition(s, len(s) - limit)[len(s) - limit]
    if boundary < threshold:
        return s >= threshold
    take = s >= boundary
    return s > boundary if np.count_nonzero(take) > limit else take


def allocate_alerts(
    score,
    *,
    max_alerts=None,
    max_alert_rate=None,
    max_fpr=None,
    max_prevalence=None,
    threshold=-np.inf,
    groups=None,
    tie_breaker=None,
    return_mask=False,
):
    """Apply a hard queue capacity to the complete, currently known batch.

    Sort descending within each group. Without a secondary key, reject the
    entire score tie at the boundary and all lower scores. Supplying a
    predeclared label-independent key resolves a tie in ascending key order.
    Never use a future cohort to make an earlier online decision.
    Optional max_fpr requires a predeclared upper bound max_prevalence on
    the actual positive fraction of each group. This worst-case cap uses
    no labels and has no guarantee if that premise fails.
    return_mask=True produces just the boolean Series. For a single group
    with complete ties this avoids building ranks or sorting the whole batch.
    """
    if all(v is None for v in (max_alerts, max_alert_rate, max_fpr, max_prevalence)):
        raise ValueError("Supply max_alerts, max_alert_rate or max_fpr with max_prevalence")
    if np.iscomplexobj(score):
        raise ValueError("Require real scores")
    if not isinstance(return_mask, (bool, np.bool_)):
        raise ValueError("return_mask must be boolean")
    _aligned(score, groups, tie_breaker)
    s, threshold = _ordered(score, _threshold(threshold))
    limits = max_alerts, max_alert_rate, max_fpr, max_prevalence
    n = len(s)
    index = next((v.index for v in (score, groups, tie_breaker) if isinstance(v, pd.Series)), None)
    if return_mask and groups is None and tie_breaker is None:
        guard("allocate_alerts", n * 16)
        sizes = np.array([n], dtype=np.int64) if n else np.empty(0, dtype=np.int64)
        cap, _ = _limits(None, (), sizes, *limits)
        mask = _cohort_mask(s, int(cap[0]) if n else 0, threshold)
        return pd.Series(mask, index=index, name="alert")
    row_bytes = 224 if groups is not None or tie_breaker is not None else 168
    guard("allocate_alerts", n * (row_bytes + 40 * int(max_fpr is not None)))
    if groups is not None:
        group, keys = _factorize(groups, n, "groups")
    else:
        group, keys = np.zeros(n, dtype=np.intp), ()
    sizes = np.bincount(group)
    cap, minimum = _limits(groups, keys, sizes, *limits)
    descending = ~s if s.dtype.kind in "iu" else -s
    if tie_breaker is None:
        order = np.lexsort((descending, group))
    else:
        tie, _ = _factorize(tie_breaker, n, "tie_breaker", sort=True)
        order = np.lexsort((tie, descending, group))
    del descending
    v, g = s[order], group[order]
    same = (v[1:] == v[:-1]) & (g[1:] == g[:-1])
    if tie_breaker is not None and np.any(same & (tie[order[1:]] == tie[order[:-1]])):
        raise ValueError("tie_breaker must be unique within equal-score groups")
    ends = np.r_[0, np.flatnonzero(~same) + 1, n] if n else np.array([0], dtype=int)
    width = np.diff(ends)
    offsets = (np.cumsum(sizes) - sizes)[g]
    first = np.repeat(ends[:-1], width) + 1 - offsets
    last = np.repeat(ends[1:], width) - offsets
    rank = first if tie_breaker is None else np.arange(1, n + 1) - offsets
    limit = cap[g]
    eligible = v >= threshold
    accepted = eligible & ((last if tie_breaker is None else rank) <= limit)
    if return_mask:
        mask = np.empty(n, dtype=bool)
        mask[order] = accepted
        return pd.Series(mask, index=index, name="alert")
    # Store repeated reason strings only once, including on very large cohorts.
    codes = np.where(~eligible, 1, np.where(accepted, 0, 2))
    if tie_breaker is None:
        codes[eligible & (first <= limit) & (last > limit)] = 3
    inverse = np.empty(n, dtype=np.intp)
    inverse[order] = np.arange(n)
    result = pd.DataFrame(
        dict(
            alert=accepted[inverse],
            eligible=eligible[inverse],
            rank=rank[inverse],
            tie_size=(last - first + 1)[inverse],
            limit=limit[inverse],
            reason=pd.Categorical.from_codes(
                codes[inverse],
                categories=["selected", "below_threshold", "capacity", "boundary_tie"],
            ),
        ),
        index=index,
    )
    if minimum is not None:
        alerts = np.bincount(g[accepted], minlength=len(minimum))
        result["min_negatives"] = minimum[group]
        result["fpr_bound"] = np.minimum(1.0, alerts / minimum)[group]
    return result
