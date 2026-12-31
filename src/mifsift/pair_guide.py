"""Bounded, out-of-time Boolean interaction screen used only to propose recipes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .history import _NAT
from .tabular_recipes import fit_switch, number, switch_values

_FIELDS = ["left", "right", "joint_gain", "extra_gain", "supported", "split"]
_QUANTILES = np.array([0.025, 0.05, 0.10, 0.20, 0.80, 0.90, 0.95, 0.975])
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


def _ranks(n, limit):
    return np.linspace(0, n - 1, min(n, limit), dtype=np.intp)


def discovery_halves(n, limit, clock=None, released=None, eligible=None):
    """Two capped, ordered discovery samples. Filter maturity before thinning.

    Clock and eligible positions are already sorted by the calling contract.
    Index scratch space stays bounded even on a table with 100M+ rows.
    """
    size = n if eligible is None else len(eligible)
    mid = size // 2
    right = mid + _ranks(size - mid, limit)
    later = right if eligible is None else eligible[right]
    stop = mid
    if clock is not None and mid:
        split = mid if eligible is None else eligible[mid]
        cutoff = clock[split]
        stop = int(np.searchsorted(clock[:split], cutoff))
        if eligible is not None:
            stop = int(np.searchsorted(eligible[:mid], stop))
    if clock is None or released is None or not stop:
        idx = _ranks(stop, limit)
        return (idx if eligible is None else eligible[idx]), later

    def chunks():
        for start in range(0, stop, 65536):
            part = slice(start, min(stop, start + 65536))
            times = released[part] if eligible is None else released[eligible[part]]
            valid = np.flatnonzero((times != _NAT) & (times < cutoff))
            yield start + valid if eligible is None else eligible[part][valid]

    if stop <= 65536:
        rows = next(chunks())
        return rows[_ranks(len(rows), limit)], later
    # Counts, then a second scan for only the required order statistics.
    targets = _ranks(sum(len(chunk) for chunk in chunks()), limit)
    first = np.empty_like(targets)
    offset = done = 0
    for chunk in chunks():
        hi = int(np.searchsorted(targets, offset + len(chunk)))
        first[done:hi] = chunk[targets[done:hi] - offset]
        offset += len(chunk)
        done = hi
    return first, later


def _tail(s, split, rare, gate):
    """Learn a rare-state indicator on the first half only, before any pair scoring."""
    n = len(s)
    num = int(rare.sum())
    prior = num / n
    if split[0] == "gt":
        a = number(s)
        known = np.isfinite(a)
        v = a[known]
        if len(v) < 30:
            return None
        # Order statistics never divide a tie. Missing values satisfy neither side.
        pos = np.ceil(len(v) * _QUANTILES).astype(int) - 1
        edges = np.partition(v, pos)[pos]
        left = v[:, None] <= edges
        counts = left.sum(axis=0)
        hits = left[rare[known]].sum(axis=0)
        counts[4:] = len(v) - counts[4:]
        hits[4:] = rare[known].sum() - hits[4:]
    else:
        codes, levels = pd.factorize(s, sort=False)
        if len(levels) < 2:
            return None
        known = codes >= 0
        freq = np.bincount(codes[known])
        top = np.argsort(-freq, kind="stable")[:8]
        counts = freq[top]
        hits = np.bincount(codes[known & rare], minlength=len(levels))[top]
    yes = (counts - hits, hits)
    no = (n - num - yes[0], num - hits)
    gain = _gain(yes, yes, prior) + _gain(no, no, prior)
    admissible = (counts >= 6) & (counts <= n - 6) & (hits > prior * counts)
    gain[~admissible] = -np.inf
    k = int(gain.argmax())
    if gain[k] <= gate:
        return None
    if split[0] == "gt":
        rule = ("le" if k < 4 else "gt", float(edges[k]))
    else:
        rule = ("eq", levels[top[k]])
    return None if rule == split else (float(gain[k]), rule)


def _best(joint, extra, keys, width, retain):
    """Rank distinct source pairs relative to the strongest single split of either source."""
    owners = np.array([i for i, _ in keys])
    if len(keys) > width:
        single = np.zeros(width)
        np.maximum.at(single, owners, np.diag(joint))
        np.subtract(joint, np.maximum.outer(single[owners], single[owners]), out=extra)
    extra[np.tril_indices(len(keys))] = -np.inf
    extra[owners[:, None] == owners] = -np.inf
    # At most two switches per source, hence at most four versions of a pair.
    count = min(retain, width * (width - 1) // 2)
    order = np.argsort(-extra, axis=None, kind="stable")[: 4 * count]
    # Complementing a binary split leaves the four-cell score unchanged. In a
    # tie, prefer the predicates for the rare cell so AND can express it.
    ranked = sorted(
        zip(*np.unravel_index(order, extra.shape)),
        key=lambda ij: (-round(float(extra[ij]), 10), -sum(bool(k >= width) for k in ij)),
    )
    seen = set()
    for i, j in ranked:
        gain = extra[i, j]
        if owners[i] > owners[j]:
            i, j = j, i
        pair = (owners[i], owners[j])
        if pair not in seen:
            seen.add(pair)
            yield i, j, gain
            if len(seen) == count:
                return


def guide(
    values,
    names,
    y,
    effort,
    memory,
    *,
    eligible=None,
    clock=None,
    released=None,
    cats=(),
    tails=False,
):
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
    capacity = min(int(np.sqrt(cap // 256)), cap // (sample * 24))
    limit = min(limit, capacity)
    if limit < 2:
        out.attrs["reason"] = "memory_budget"
        return out, {}
    first, later = discovery_halves(len(y), sample // 2, clock, released, eligible)
    cut = len(first)
    if min(len(later), cut) < 30:
        return out, {}
    if min(np.bincount(y[r], minlength=2).min() for r in (first, later)) < 6:
        return out, {}
    rows = np.r_[first, later]
    # Spread a bounded scan over the full schema instead of taking only a prefix.
    names = list(names)
    fields = [names[i] for i in _ranks(len(names), limit)]
    rare = y[first] == int(np.argmin(np.bincount(y[first])))
    extra_cap = (
        min({"light": 16, "medium": 32, "heavy": 64}[effort], capacity - len(fields))
        if tails and rare.mean() <= 0.10
        else 0
    )
    gate = float(np.log(20 * len(fields) * len(_QUANTILES)))
    x = np.empty((len(rows), len(fields) + extra_cap), dtype=np.float32, order="F")
    splits = {}
    proposals = []
    for c in fields:
        s = values[c].iloc[rows]
        past = s.iloc[:cut]
        split = fit_switch(past, c in cats)
        if split is None:
            continue
        if extra_cap:
            tail = _tail(past, split, rare, gate)
            if tail is not None:
                proposals.append((tail[0], len(splits), tail[1]))
        x[:, len(splits)] = switch_values(s, split)
        splits[c] = split
    if len(splits) < 2:
        out.attrs["reason"] = "no_pairs"
        return out, {}
    fields = list(splits)
    width = len(fields)
    keys = list(enumerate(splits.values()))
    for _, i, split in sorted(proposals, key=lambda item: -item[0])[:extra_cap]:
        x[:, len(keys)] = switch_values(values[fields[i]].iloc[rows], split)
        keys.append((i, split))
    joint, extra = _pair_scores(x[:, : len(keys)], y[rows], cut)
    pairs = len(keys) * (len(keys) - 1) // 2 - (len(keys) - width)
    threshold = np.log(20 * pairs)
    records, options = [], {}
    for i, j, gain in _best(joint, extra, keys, width, retain):
        left, right = fields[keys[i][0]], fields[keys[j][0]]
        options[left, right] = keys[i][1], keys[j][1]
        records.append(
            (
                left,
                right,
                joint[i, j],
                gain,
                bool(gain > threshold),
                "tail" if max(i, j) >= width else "central",
            )
        )
    out = pd.DataFrame(records, columns=_FIELDS)
    out.attrs.update(
        width=len(names),
        screened=width,
        early_rows=cut,
        later_rows=len(later),
        threshold=float(threshold),
        tail_candidates=len(keys) - width,
        tail_search=bool(extra_cap),
        comparisons=pairs,
        reason="evaluated",
    )
    return out, options
