"""Time-aware screening, evaluation periods and an explicit provisional-answer policy."""

from __future__ import annotations

import warnings
from copy import copy

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from .data import _indices
from .information import expected, info


class UnconfirmedSelectionWarning(UserWarning):
    """The returned list is a proposal without a confirmed held-out improvement."""


def mode(d, split, chronological):
    """Auto preserves explicit non-temporal splits and group-disjoint defaults."""
    if chronological is not None and not isinstance(chronological, (bool, np.bool_)):
        raise ValueError("chronological must be a boolean or None")
    if d.temporal and chronological is not None and not chronological:
        raise ValueError("Temporal encoders require chronological=True or cat_order='random'")
    if chronological is not None:
        return bool(chronological)
    if d.temporal:
        return True
    if split is None:
        # An unresolved object column may need a temporal encoder. Never inspect
        # future values to decide whether grouped rows may be shuffled.
        if d.cfg.temporal and d.pending_types:
            return True
        return d.groups is None and d.cfg.cat_order == "time"
    if len(split) != 3:
        raise ValueError("split must contain three arrays: screen, tune, audit")
    last = -1
    for part in split:
        indices = _indices(part, d.n)
        if indices[0] <= last or (indices[1:] <= indices[:-1]).any():
            return False
        last = indices[-1]
    return True


def _group_boundaries(groups):
    """Return all cuts with disjoint prefix and suffix, even for interleaved groups."""
    codes = np.asarray(groups)
    n = len(codes)
    # Data normally supplies dense integer codes. Recode sparse subsets to
    # keep the per-group workspace bounded by the current sample size.
    if codes.dtype.kind not in "iu" or codes.min() < 0 or codes.max() >= n:
        codes = pd.factorize(codes)[0]
        if (codes < 0).any():
            raise ValueError("groups contains missing values")
    dtype = np.int32 if n <= np.iinfo(np.int32).max else np.int64
    rows = np.arange(n, dtype=dtype)
    last = np.zeros(int(codes.max()) + 1, dtype=dtype)
    np.maximum.at(last, codes, rows)
    # A cut is legal when every group seen so far has already ended.
    through = last[codes]
    np.maximum.accumulate(through, out=through)
    cuts = np.flatnonzero(through[:-1] == rows[:-1])
    cuts += 1
    return cuts


def _group_windows(groups, n, cv):
    """Move nominal TimeSeriesSplit cuts to nearby distinct legal boundaries."""
    if np.shape(groups) != (n,):
        raise ValueError("groups must be one-dimensional and aligned with discovery rows")
    if n <= cv:
        raise ValueError("cv must be smaller than the number of discovery rows")
    cuts = _group_boundaries(groups)
    if not len(cuts):
        raise ValueError("Groups overlap at every chronological discovery boundary")
    count = min(cv, len(cuts))
    width = n // (count + 1)
    previous = -1
    selected = []
    for i in range(count):
        target = n - (count - i) * width
        pos = int(np.searchsorted(cuts, target))
        if pos and (pos == len(cuts) or target - cuts[pos - 1] <= cuts[pos] - target):
            pos -= 1
        # Reserve one distinct cut per remaining fold even if one very
        # large group spans several of the nominal validation periods.
        previous = min(max(pos, previous + 1), len(cuts) - count + i)
        selected.append(int(cuts[previous]))
    selected.append(n)
    # Release the potentially large array of all legal cuts before fitting.
    return zip(selected, selected[1:])


class ForwardCV:
    """Enforce forward-only discovery folds even when all features are numeric."""

    def __init__(self, cv):
        self.cv = cv

    def split(self, frame, y, groups=None):
        cv = self.cv
        if isinstance(cv, int):
            if isinstance(cv, bool) or cv < 2:
                raise ValueError("cv must be at least 2")
            if groups is None:
                windows = (
                    (int(va[0]), int(va[-1]) + 1)
                    for _, va in TimeSeriesSplit(n_splits=cv).split(frame)
                )
            else:
                windows = _group_windows(groups, len(frame), cv)
            # Pool consecutive classless validation periods. No future row is
            # included in a training set. The outer audit is never inspected.
            start = None
            emitted = False
            for left, end in windows:
                if start is None:
                    start = left
                if np.unique(y[:start]).size < 2:
                    start = end
                    continue
                if np.unique(y[start:end]).size < 2:
                    continue
                emitted = True
                yield np.arange(start), np.arange(start, end)
                start = None
            if groups is not None and not emitted:
                raise ValueError(
                    "Grouped chronological cv yielded no folds with both classes in "
                    "train and validation. Supply explicit discovery splits or more events"
                )
            return
        if hasattr(cv, "split"):
            cv = cv.split(frame, y, None if isinstance(cv, TimeSeriesSplit) else groups)
        for train, test in cv:
            tr, va = _indices(train, len(y)), _indices(test, len(y))
            if tr[-1] >= va[0] or np.any(tr[1:] <= tr[:-1]) or np.any(va[1:] <= va[:-1]):
                raise ValueError(
                    "Temporal discovery requires sorted training rows before validation"
                )
            yield tr, va


def periods(d, rows, requested):
    """Partition sorted tuning rows, avoiding group overlap and nearly empty classes."""
    if not d.temporal or requested == 1:
        return []
    y = d.y[rows]
    n = len(rows)
    count = min(requested, int(np.bincount(y).min()) // 5)
    if count < 2:
        return []
    # Forbid boundaries that divide any group, including interleaved groups.
    if d.groups is not None:
        boundaries = _group_boundaries(d.groups[rows])
        count = min(count, len(boundaries) + 1)
    else:
        boundaries = None
    if hasattr(d, "asof"):
        for units in (d.asof.clock, *(u for _, u in d.asof.units)):
            allowed = _group_boundaries(units[rows])
            boundaries = allowed if boundaries is None else np.intersect1d(boundaries, allowed)
        count = min(count, len(boundaries) + 1)
    for k in range(count, 1, -1):
        cuts = np.arange(1, k) * n // k
        if boundaries is not None:
            pos = np.searchsorted(boundaries, cuts)
            before = boundaries[np.maximum(0, pos - 1)]
            after = boundaries[np.minimum(pos, len(boundaries) - 1)]
            cuts = np.where(cuts - before <= after - cuts, before, after)
            if np.any(np.diff(cuts) <= 0):
                continue
        windows = np.split(np.arange(n), cuts)
        if all(np.bincount(y[q], minlength=2).min() >= 5 for q in windows):
            return windows
    return []


def within_time(d, frame, screen, eligible, count):
    """Corrected I(X;Y|period)/H(Y|period) on the discovery sample only."""
    data = copy(d)
    data.frame = frame
    data.n = len(screen)
    y = d.y[screen]
    # Do not shred the positive class into tiny time bins.
    n_periods = min(count * 2, int(np.bincount(y).min()) // 10)
    if n_periods < 2:
        return {}
    period = np.arange(len(y), dtype=np.int64) * n_periods // len(y)
    offset = period * 512 + y
    scores = {}
    for name in eligible:
        key = offset + data.codes(name).astype(np.int32) * 2
        cube = np.bincount(key, minlength=n_periods * 512).reshape(1, n_periods, 256, 2)
        mi, _, hy = info(cube)
        corrected = mi[0] - (expected(cube)[0] if d.cfg.bias_correction else 0)
        scores[name] = float(max(0, corrected) / hy[0]) if hy[0] > 0 else 0.0
    return scores


def protect_target(features, frame, y):
    """Block binary copies of the discovery labels, including reversed encodings."""
    probe = np.linspace(0, len(y) - 1, min(64, len(y)), dtype=int)
    probe = np.r_[probe, y.argmax(), y.argmin()]
    suspect = []
    positive = y.argmax()
    for name in features:
        column = frame[name]
        codes = pd.factorize(column.iloc[probe], use_na_sentinel=False)[0]
        if codes.max() == 1 and np.array_equal(codes == codes[-2], y[probe]):
            codes = pd.factorize(column, use_na_sentinel=False)[0]
            if codes.max() == 1 and np.array_equal(codes == codes[positive], y):
                suspect.append(name)
    return suspect


def decision(row, allow_fallback, weak_tuning):
    """Never use the audit to choose between feature sets."""
    confirmed = bool(
        row["status"] == "improved"
        and not row.get("quick_rejected", False)
        and row.get("gain_vs_frozen", 1) > 0
    )
    fallback = bool(row["features"] and allow_fallback and not confirmed)
    reason = row.get("quick_reason", row["status"])
    if row.get("gain_vs_frozen", 1) <= 0 and row["features"]:
        reason = "no_gain_vs_frozen"
    row.update(
        confirmed=confirmed,
        fallback=fallback,
        weak_tuning=weak_tuning,
        decision="confirmed"
        if confirmed
        else "provisional"
        if fallback
        else "rejected"
        if row["features"]
        else "empty",
        decision_reason=reason,
    )
    if fallback:
        warnings.warn(
            f"Returning an unconfirmed proposal ({reason}, held-out {row['metric']} gain "
            f"{row['gain']:+.6g}). Validate on future data or use on_failure='reject'.",
            UnconfirmedSelectionWarning,
            stacklevel=4,
        )
