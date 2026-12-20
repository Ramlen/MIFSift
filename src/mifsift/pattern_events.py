"""Vectorized candidate proposal and exact ordered matching on one event stream."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .sequence_plan import _duration


def _limit(value, name):
    if value is None:
        return None, None
    if isinstance(value, str):
        return None, _duration(value)
    if type(value) is not int or value < (0 if name == "max_gap" else 2):
        raise ValueError(f"{name} must be a count or positive duration")
    return value, None


@dataclass(frozen=True)
class Limits:
    gap: int | None
    pause: int | None
    span: int | None
    duration: int | None

    @classmethod
    def parse(cls, max_gap, max_span):
        gap, pause = _limit(0 if max_gap is None else max_gap, "max_gap")
        span, duration = _limit(max_span, "max_span")
        return cls(gap, pause, span, duration)


def _elapsed(later, earlier):
    # Times are ordered. Their nonnegative difference may exceed int64.max.
    return later.astype(np.uint64) - earlier.astype(np.uint64)


def encode(data, name, context, order):
    values = data[name].to_numpy(dtype=object)
    if context is not None:
        values = np.concatenate((context[name].to_numpy(dtype=object), values))
    try:
        codes, labels = pd.factorize(values[order], sort=False)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Expected scalar events in {name!r}") from exc
    return codes, pd.Index(labels, dtype=object)


def _steps(length, rules, rng):
    """Bounded proposals. Constrained matching is exact after nomination."""
    fixed = (1,) * (length - 1)
    yield fixed
    skip = rules.gap if rules.gap is not None else 8
    if not skip:
        return
    seen = {fixed}
    for size in dict.fromkeys((1, min(2, skip), min(4, skip), min(64, skip))):
        for j in range(length - 1):
            strides = list(fixed)
            strides[j] += size
            strides = tuple(strides)
            if strides not in seen:
                yield strides
                seen.add(strides)
    for _ in range(3):
        strides = tuple(rng.integers(1, min(skip, 8) + 2, size=length - 1))
        if strides not in seen:
            yield strides
            seen.add(strides)


def _probes(lo, hi, length, rules, times, rng):
    # Inspect the latest placements and a few older ones without enumerating
    # every possible embedding in every training history.
    for strides in _steps(length, rules, rng):
        offsets = np.r_[0, np.cumsum(strides)][::-1]
        if rules.span is not None and offsets[0] >= rules.span:
            continue
        room = hi - lo - offsets[0]
        if room.max() <= 0:
            continue
        for distance in (0, 1, 2, None):
            delay = rng.integers(0, np.maximum(room, 1)) if distance is None else distance
            rows = np.flatnonzero(room > delay)
            if not len(rows):
                continue
            end = (hi - 1 - delay)[rows]
            index = end[:, None] - offsets
            t = times[index]
            valid = np.all(t[:, 1:] > t[:, :-1], axis=1)
            if rules.pause is not None:
                valid &= np.all(_elapsed(t[:, 1:], t[:, :-1]) <= rules.pause, axis=1)
            if rules.duration is not None:
                valid &= _elapsed(t[:, -1], t[:, 0]) <= rules.duration
            if valid.any():
                yield rows[valid], index[valid]


def propose(history, codes, rows, y, length, rules, windows, limit, rng):
    """Prioritize tokens whose placement rates differ between the two classes."""
    lo, hi = history.starts[rows], history.ends[rows]
    if None not in windows:
        # Only the largest count and duration can extend the proposal region.
        left = hi.copy()
        for kind in (int, str):
            group = [w for w in windows if isinstance(w, kind)]
            if group:
                widest = max(group, key=_duration if kind is str else int)
                if kind is int:
                    left = np.minimum(left, np.maximum(lo, hi - min(widest, len(codes))))
                else:
                    left = np.minimum(left, history.bounds(widest)[0][rows])
        lo = left
    n, positives = len(rows), int(y.sum())
    candidates = {}
    for part, positions in _probes(lo, hi, length, rules, history._times, rng):
        tokens = codes[positions]
        valid = (tokens >= 0).all(axis=1)
        if not valid.any():
            continue
        tokens = tokens[valid]
        # Fixed-width byte strings are exact keys, without multiplying codes
        # by a potentially unbounded alphabet size.
        packed = tokens.view(np.dtype((np.void, tokens.dtype.itemsize * length))).ravel()
        _, first, groups = np.unique(packed, return_index=True, return_inverse=True)
        total = np.bincount(groups)
        yes = np.bincount(groups, weights=y[part[valid]])
        # Absolute phi for a binary occurrence at the sampled placement.
        strength = np.abs(n * yes - positives * total) / np.sqrt(
            np.maximum(total.astype(float) * (n - total), 1.0) * positives * (n - positives)
        )
        for j in np.argsort(-strength, kind="stable")[:limit]:
            key = tuple(tokens[first[j]])
            candidates[key] = max(candidates.get(key, 0.0), float(strength[j]))
        if len(candidates) > 2 * limit:
            candidates = dict(sorted(candidates.items(), key=lambda x: -x[1])[:limit])
    return sorted(candidates, key=lambda k: -candidates[k])[:limit]


class Matcher:
    """Match one completion per end event, irrespective of how many paths reach it."""

    def __init__(self, history, rules):
        self.h, self.rules = history, rules
        t = history._times
        self.first = np.repeat(history.offsets[:-1], np.diff(history.offsets))
        # Events at equal timestamps are unordered. A match can use at most
        # one of them, including when a previous block comes from context.
        boundary = np.ones(len(t), dtype=bool)
        boundary[1:] = (t[1:] != t[:-1]) | (self.first[1:] != self.first[:-1])
        self.before = np.maximum.accumulate(np.where(boundary, np.arange(len(t)), 0))

    def occurrences(self, codes, tokens):
        t, rules = self.h._times, self.rules
        starts = ends = np.flatnonzero(codes == tokens[0])
        for token in tokens[1:]:
            if not len(ends):
                break
            pos = np.flatnonzero(codes == token)
            # Latest valid starts are monotone in the completion position.
            # The most recent feasible predecessor therefore maximizes the
            # start and minimizes the gap, also for repeated token values.
            prev = np.searchsorted(ends, self.before[pos]) - 1
            keep = (prev >= 0) & (starts[prev] >= self.first[pos])
            if rules.gap is not None:
                keep &= pos - ends[prev] - 1 <= min(rules.gap, len(t))
            if rules.pause is not None:
                keep &= _elapsed(t[pos], t[ends[prev]]) <= rules.pause
            if rules.span is not None:
                keep &= pos - starts[prev] < min(rules.span, len(t) + 1)
            if rules.duration is not None:
                keep &= _elapsed(t[pos], t[starts[prev]]) <= rules.duration
            starts, ends = starts[prev[keep]], pos[keep]
        return starts, ends

    def features(self, occurrences, window, names):
        starts, ends = occurrences
        lo, hi = self.h.bounds(window)
        right = np.searchsorted(ends, hi)
        count = np.maximum(right - np.searchsorted(starts, lo), 0)
        hit = count > 0
        for name in names:
            if name == "presence":
                values = hit.astype(float)
            elif name == "count":
                values = count.astype(float)
            else:
                values = np.full(len(lo), np.nan)
                recent = ends[right[hit] - 1]
                values[hit] = _elapsed(self.h._now[hit], self.h._times[recent]) / 1e9
            yield name, values, hit
