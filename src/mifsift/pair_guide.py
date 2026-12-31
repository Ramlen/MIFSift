"""Bounded, out-of-time Boolean interaction screen used only to propose recipes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .history import _NAT
from .tabular_recipes import fit_switch, switch_values

_FIELDS = ["left", "right", "joint_gain", "extra_gain", "supported"]
_LIMITS = {"light": (96, 4096, 3), "medium": (256, 8192, 6), "heavy": (512, 16384, 12)}


def _totals(x):
    """Exact counts in float32 for at most 16384 binary rows."""
    return float(len(x)), x.sum(axis=0, dtype=np.float64), (x.T @ x).astype(np.float64)


def _gain(train, valid, prior):
    """Log likelihood relative to the training prevalence, summed on later rows."""
    a, b = train
    c, d = valid
    den = a + b + 8
    return c * np.log((a + 8 * (1 - prior)) / (den * (1 - prior))) + d * np.log(
        (b + 8 * prior) / (den * prior)
    )


def _pair_scores(x, y, cut):
    """All four cells per pair from Gram matrices. Never build an n by p by p tensor."""
    prior = float(y[:cut].mean())
    early = [_totals(x[:cut][y[:cut] == k]) for k in (0, 1)]
    late = [_totals(x[cut:][y[cut:] == k]) for k in (0, 1)]

    def cell(parts, u, v):
        for total, margin, joint in parts:
            if u and v:
                yield joint
            elif u:
                yield margin[:, None] - joint
            elif v:
                yield margin[None, :] - joint
            else:
                yield total - margin[:, None] - margin[None, :] + joint

    score = np.zeros((x.shape[1], x.shape[1]))
    for u, v in ((0, 0), (0, 1), (1, 0), (1, 1)):
        score += _gain(cell(early, u, v), cell(late, u, v), prior)
    # Diagonal entries are exactly the corresponding one-split models.
    single = np.maximum(0, np.diag(score))
    return score, score - np.maximum.outer(single, single)


def _thin(rows, n):
    if len(rows) <= n:
        return rows
    return rows[np.linspace(0, len(rows) - 1, n, dtype=np.intp)]


def guide(values, names, y, effort, memory, *, eligible=None, clock=None, released=None, cats=()):
    """Propose a few replicated pairs. Threshold is a heuristic, not a significance test."""
    limit, sample, retain = _LIMITS[effort]
    out = pd.DataFrame(columns=_FIELDS)
    out.attrs.update(width=len(names), screened=0, reason="limited_support")
    if len(names) < 2 or len(y) < 80:
        return out, {}
    if np.max(y) > 1:
        out.attrs["reason"] = "binary_only"
        return out, {}
    # Never allocate more than this small slice of the estimated work space.
    cap = min(memory // 6, 96 * 1024**2)
    limit = min(limit, int(np.sqrt(cap // 256)), cap // (sample * 24))
    if limit < 2:
        out.attrs["reason"] = "memory_budget"
        return out, {}
    rows = np.arange(len(y)) if eligible is None else eligible
    mid = len(rows) // 2
    first = rows[:mid]
    if clock is not None and len(first):
        cutoff = clock[rows[mid]]
        first = first[clock[first] < cutoff]
        if released is not None:
            first = first[(released[first] != _NAT) & (released[first] < cutoff)]
    first = _thin(first, sample // 2)
    later = _thin(rows[mid:], sample // 2)
    cut = len(first)
    if min(len(later), cut) < 30:
        return out, {}
    if min(np.bincount(y[r], minlength=2).min() for r in (first, later)) < 6:
        return out, {}
    rows = np.r_[first, later]
    # Spread a bounded scan over the full schema instead of taking only a prefix.
    names = list(names)
    fields = [names[i] for i in _thin(np.arange(len(names)), limit)]
    x = np.empty((len(rows), len(fields)), dtype=np.float32, order="F")
    splits = {}
    for c in fields:
        s = values[c].iloc[rows]
        split = fit_switch(s.iloc[:cut], c in cats)
        if split is None:
            continue
        x[:, len(splits)] = switch_values(s, split)
        splits[c] = split
    if len(splits) < 2:
        out.attrs["reason"] = "no_pairs"
        return out, {}
    fields = list(splits)
    joint, extra = _pair_scores(x[:, : len(fields)], y[rows], cut)
    width = len(fields)
    threshold = np.log(20 * width * (width - 1) / 2)
    extra[np.tril_indices(width)] = -np.inf
    count = min(retain, width * (width - 1) // 2)
    best = np.argsort(-extra, axis=None, kind="stable")[:count]
    records = []
    for i, j in zip(*np.unravel_index(best, extra.shape)):
        records.append(
            (fields[i], fields[j], joint[i, j], extra[i, j], bool(extra[i, j] > threshold))
        )
    out = pd.DataFrame(records, columns=_FIELDS)
    out.attrs.update(
        width=len(names),
        screened=width,
        early_rows=cut,
        later_rows=len(later),
        threshold=float(threshold),
        reason="evaluated",
    )
    return out, {c: splits[c] for c in set(out.left) | set(out.right)}
