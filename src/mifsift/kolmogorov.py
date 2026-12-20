"""Kolmogorov screening for binary targets with optional discrete strata."""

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
    x = d.numerical(name, screen.rows)
    if np.isnan(x).any():
        x = np.where(np.isnan(x), -np.inf, x)
    return x


def _distance(y, ends, n_pos):
    # Evaluate only after complete tied blocks. Integer arithmetic also makes
    # comparisons under label randomization insensitive to roundoff in the two CDFs.
    hits = np.cumsum(y, dtype=np.int64)[ends]
    diff = hits * len(y) - (ends + 1) * n_pos
    return float(np.max(np.abs(diff))) / (n_pos * (len(y) - n_pos))


def _test(screen, x, groups, n):
    d = screen.d
    observed = 0.0
    if d.infer:
        rng = np.random.default_rng(d.seed)
        null = np.zeros(d.B)
        radius = 0.0
        analytic_p = None
    for idx, n_pos in groups:
        a = x[idx]
        order = np.argsort(a, kind="stable")
        values = a[order]
        y = screen.y[idx][order]
        ends = np.r_[np.flatnonzero(values[1:] != values[:-1]), len(y) - 1]
        weight = len(y) / n
        observed += weight * _distance(y, ends, n_pos)
        if not d.infer:
            continue
        # Simultaneous one-sample DKW bands for the 2 * number_of_groups CDFs.
        scale = np.log(4 * len(groups) / (1 - d.level)) / 2
        radius += weight * (np.sqrt(scale / n_pos) + np.sqrt(scale / (len(y) - n_pos)))
        if len(groups) == 1 and len(ends) == n:
            # An untied marginal score has a distribution-free null. With ties or
            # multiple strata use the same fixed group sizes on each random draw.
            neg = n - n_pos
            if observed == 1.0:
                # Two completely separated arrangements among C(n, n_pos).
                engine = "exact"
                analytic_p = min(
                    1.0, float(np.exp(np.log(2 * (n + 1)) + betaln(n_pos + 1, neg + 1)))
                )
            elif n_pos * neg <= 25_000_000 or min(n_pos, neg) >= 100:
                engine = "exact" if n_pos * neg <= 25_000_000 else "asymp"
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", RuntimeWarning)
                        ks = stats.ks_2samp(values[y == 0], values[y == 1], method=engine)
                    if np.isfinite(ks.pvalue):
                        analytic_p = float(ks.pvalue)
                except RuntimeWarning:
                    pass
        if analytic_p is None and len(ends) > 1:
            for i in range(d.B):
                null[i] += weight * _distance(rng.permutation(y), ends, n_pos)
    test = {}
    if d.infer:
        p = tail(null, observed) if analytic_p is None else analytic_p
        method = "within_stratum_ks_permutation" if analytic_p is None else "ks_2samp_" + engine
        test = result(
            p,
            (max(0.0, observed - radius), min(1.0, observed + radius)),
            method,
            "dkw_union_bound",
            resamples=0 if analytic_p is not None else d.B,
        )
    return min(observed, 1.0), test


def kolmogorov(screen):
    """Mean of within-stratum two-sample KS distances, weighted by usable observations."""
    groups = []
    for idx in screen.groups if screen.groups is not None else (slice(None),):
        y = screen.y[idx]
        pos = int(y.sum())
        if 0 < pos < len(y):
            groups.append((idx, pos))
    n = sum(len(screen.y[idx]) for idx, _ in groups)
    rows = []
    for name in screen.d.features:
        row = dict(
            feature=name,
            metric="ks_distance",
            conditioning=screen.scope,
            device="cpu",
            strata=len(groups),
            n_scored=n,
        )
        x = _values(screen, name)
        if x is None:
            row.update(score=np.nan, unavailable="unordered_category")
        elif not n:
            row.update(score=np.nan, unavailable="no_mixed_strata")
        else:
            score, detail = _test(screen, x, groups, n)
            row.update(score=score, **detail)
        rows.append(row)
    return rows
