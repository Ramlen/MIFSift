"""Ordered screening for binary targets with optional discrete strata."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype
from scipy import stats
from scipy.special import betaln

from .inference import result, tail


def _values(screen, name):
    d = screen.d
    s = d.frame[name]
    if screen.rows is not None:
        s = s.iloc[screen.rows]
    if isinstance(s.dtype, pd.CategoricalDtype) and s.cat.ordered:
        return s.cat.codes.to_numpy()
    if name in d.cats and not is_bool_dtype(s.dtype):
        return None
    x = d.ordered_numeric(name, screen.rows)
    if np.isnan(x).any():
        x = np.where(np.isnan(x), -np.inf, x)
    return x


ORDERED = ("ks", "cvm", "xi")
_METRICS = {"ks": "ks_distance", "cvm": "symmetric_cvm", "xi": "chatterjee_xi"}


def _scores(y, ends, sizes, n_pos, methods):
    """One cumulative pass within a mixed stratum, only complete ties."""
    hits = np.cumsum(y, dtype=np.int64)[ends]
    return grouped_statistics(hits, ends, sizes, n_pos, methods, y)


def grouped_statistics(hits, ends, sizes, n_pos, methods, labels=None):
    """Exact statistics on ordered group counts without expanding a stream."""
    n = int(ends[-1]) + 1
    n_pos = int(n_pos)
    denom = n_pos * (n - n_pos)
    out = {}
    if "ks" in methods or "cvm" in methods:
        if n * n_pos <= np.iinfo(np.int64).max:
            diff = hits * n - (ends + 1) * n_pos
        else:
            diff = hits * float(n) - (ends + 1) * float(n_pos)
        if "ks" in methods:
            out["ks"] = float(np.max(np.abs(diff))) / denom
        if "cvm" in methods:
            # Average both endpoints of each jump for reversal symmetry.
            gap = np.square(diff / denom)
            out["cvm"] = float((sizes @ gap + sizes[1:] @ gap[:-1]) / (2 * n))
    if "xi" in methods:
        # Binary-response Chatterjee xi depends only on adjacent changes.
        # Average uniformly over permutations *inside* tied X blocks. An
        # inner edge crosses classes with probability 2pq/(s(s-1)).
        if len(ends) == n:
            if labels is None:
                labels = np.diff(hits, prepend=0)
            transitions = np.count_nonzero(labels[1:] != labels[:-1])
        else:
            pos = np.diff(hits, prepend=0)
            rate = pos / sizes
            inner = 2 * np.sum(rate * (sizes - pos))
            left, right = rate[:-1], rate[1:]
            transitions = inner + np.sum(left * (1 - right) + (1 - left) * right)
        xi = 1.0 - n * transitions / (2 * denom)
        out["xi"] = 0.0 if abs(xi) < 1e-14 else float(xi)
    return out


def _analytic_ks(values, y, n_pos, observed):
    n = len(y)
    neg = n - n_pos
    if observed == 1.0:
        # Two completely separated arrangements among C(n, n_pos).
        engine = "exact"
        return min(1.0, float(np.exp(np.log(2 * (n + 1)) + betaln(n_pos + 1, neg + 1)))), engine
    elif n_pos * neg <= 25_000_000 or min(n_pos, neg) >= 100:
        engine = "exact" if n_pos * neg <= 25_000_000 else "asymp"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                ks = stats.ks_2samp(values[y == 0], values[y == 1], method=engine)
            if np.isfinite(ks.pvalue):
                return float(ks.pvalue), engine
        except RuntimeWarning:
            pass

    return None


def _bounds(method, score, groups, n, level):
    """Fixed stratum weights and class counts, independent draws within cells."""
    if method == "xi":
        # Couple tie breaks by independent uniform keys. Replacing one X
        # of fixed class removes 0..2 transitions then adds 0..2. Taking
        # expectation over the keys preserves this bound on the difference.
        scale = sum(size * ((size / n) * size / (pos * (size - pos))) ** 2 for size, pos in groups)
        radius = np.sqrt(np.log(2 / (1 - level)) * scale / 2)
        return (max(-1.0, score - radius), min(1.0, score + radius)), "mcdiarmid_mean_sample_xi"
    # Simultaneous DKW bands for the 2 * number_of_groups class CDFs.
    scale = np.log(4 * len(groups) / (1 - level)) / 2
    radius = 0.0
    for size, pos in groups:
        a, b = np.sqrt(scale / pos), np.sqrt(scale / (size - pos))
        delta = a + b
        if method == "cvm":
            # Squaring changes the gap by <=2(a+b), and the true
            # squared-gap integrand has total variation at most four.
            delta = 2 * delta + 4 * (a * pos + b * (size - pos)) / size
        radius += size / n * delta
    return (max(0.0, score - radius), min(1.0, score + radius)), "dkw_union_bound"


def _test(screen, x, groups, n, methods):
    d = screen.d
    observed = dict.fromkeys(methods, 0.0)
    analytic = None
    if d.infer:
        rng = np.random.default_rng(d.seed)
        null = {m: np.zeros(d.B) for m in methods}
    for idx, n_pos, count in groups:
        a = x[idx]
        order = np.argsort(a, kind="stable" if d.infer else "quicksort")
        values = a[order]
        y = screen.y[idx][order]
        ends = np.r_[np.flatnonzero(values[1:] != values[:-1]), count - 1]
        sizes = np.diff(ends, prepend=-1)
        weight = count / n
        for m, v in _scores(y, ends, sizes, n_pos, methods).items():
            observed[m] += weight * v
        if not d.infer or len(ends) == 1:
            continue
        if "ks" in methods and len(groups) == 1 and len(ends) == n:
            analytic = _analytic_ks(values, y, n_pos, observed["ks"])
        simulate = tuple(m for m in methods if m != "ks" or analytic is None)
        if simulate:
            for i in range(d.B):
                for m, v in _scores(rng.permutation(y), ends, sizes, n_pos, simulate).items():
                    null[m][i] += weight * v
    out = {}
    for m, score in observed.items():
        score = min(1.0, score)
        test = {}
        if d.infer:
            bounds, ci = _bounds(m, score, [(k, pos) for _, pos, k in groups], n, d.level)
            if m == "ks" and analytic is not None:
                p, engine = analytic
                test = result(p, bounds, "ks_2samp_" + engine, ci, resamples=0)
            else:
                test = result(
                    tail(null[m], score),
                    bounds,
                    f"within_stratum_{m}_permutation",
                    ci,
                    resamples=d.B,
                )
        out[m] = dict(score=score, **test)
    return out


def ordered_scores(screen, requested):
    """Screen ordered variables once. Pure strata have no two-sample contrast."""
    methods = tuple(m for m in ORDERED if m in requested)
    groups = []
    for idx in screen.groups if screen.groups is not None else (slice(None),):
        y = screen.y[idx]
        pos = int(y.sum())
        if 0 < pos < len(y):
            groups.append((idx, pos, len(y)))
    n = sum(count for _, _, count in groups)
    rows = {m: [] for m in methods}
    for name in screen.d.features:
        x = _values(screen, name)
        if x is None or not n:
            why = "unordered_category" if x is None else "no_mixed_strata"
            detail = dict.fromkeys(methods, dict(score=np.nan, unavailable=why))
        else:
            detail = _test(screen, x, groups, n, methods)
        for m in methods:
            rows[m].append(
                dict(
                    feature=name,
                    metric=_METRICS[m],
                    conditioning=screen.scope,
                    device="cpu",
                    strata=len(groups),
                    n_scored=n,
                    **detail[m],
                )
            )
    return rows
