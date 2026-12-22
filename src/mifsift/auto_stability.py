"""Bounded temporal screening and empirical shadow controls on pre-audit rows."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import xlogy

from .auto_policy import _codes
from .auto_search import _periods
from .history import _NAT

_STABILITY = [
    "feature",
    "blocks",
    "hits",
    "frequency",
    "earlier",
    "recent",
    "status",
    "direction_change",
    "late_peak",
    "early_missing",
    "recent_missing",
    "distribution_tv",
]
_BLOCKS = ["feature", "period", "block", "rows", "mi", "shadow_limit", "hit", "direction"]
_SHADOW = ["feature", "statistic", "shadow_tail", "expected_false", "discoveries", "estimated_fdp"]
_LIMITS = {"light": (12, 768, 7), "medium": (20, 1280, 15), "heavy": (32, 2048, 31)}


def _windows(probe, clock, releases):
    """Split discovery and tuning independently. Keep tied times and purge late outcomes."""
    a, b = probe.start, len(probe.y)
    for start, end, period in ((0, a, "discovery"), (a, b, "tuning")):
        if start == end:
            continue
        times = None if clock is None else clock[start:end]
        for j, part in enumerate(_periods(end - start, times, 2)):
            rows = start + part
            stop = rows[-1] + 1
            if releases is not None:
                rows = rows[releases[rows] != _NAT]
                # The outer split already purges the discovery and tuning ends.
                if stop < end:
                    rows = rows[releases[rows] < clock[stop]]
            yield period, j + 1, rows


def _information(encoded, y, k, permutations):
    """n * MI for each feature against both real and identically shuffled outcomes."""
    p, n = encoded.shape
    offsets = (encoded + np.arange(p, dtype=np.int32)[:, None] * 9) * k
    width = p * 9 * k
    result = np.empty((len(permutations), p))
    for j, ix in enumerate(permutations):
        counts = np.bincount((offsets + y[ix]).ravel(), minlength=width).reshape(p, 9, k)
        if j == 0:
            x_freq = counts.sum(axis=2)
            y_freq = counts[0].sum(axis=0)
            fixed = n * np.log(n) - xlogy(x_freq, x_freq).sum(axis=1) - xlogy(y_freq, y_freq).sum()
        result[j] = np.maximum(0, xlogy(counts, counts).sum(axis=(1, 2)) + fixed)
    return result


def _direction(x, y):
    # Used only for ordinal numeric bins, without the missing bucket.
    a = x.astype(float)
    a -= a.mean(axis=1, keepdims=True)
    b = y.astype(float) - y.mean()
    norm = np.sqrt((a * a).sum(axis=1) * np.dot(b, b))
    return np.divide(a @ b, norm, out=np.zeros(len(a)), where=norm > 0)


def _shadow_table(names, scores):
    """Expected shadow exceedances across this finite panel, not inferential q-values."""
    obs = scores[0]
    null = scores[1:]
    total = np.sort(null.ravel())
    found = len(names) - np.searchsorted(np.sort(obs), obs)
    # One extra exceedance avoids claiming zero expected false positives
    # from a finite number of permutations.
    expected = np.minimum(len(names), (1 + len(total) - np.searchsorted(total, obs)) / len(null))
    tail = (1 + (null >= obs).sum(axis=0)) / len(scores)
    return pd.DataFrame(
        dict(
            feature=names,
            statistic=obs,
            shadow_tail=tail,
            expected_false=expected,
            discoveries=found,
            estimated_fdp=np.minimum(1, expected / found),
        )
    )


def temporal_screen(search, names, effort, clock, releases, memory):
    """Select against shadow ranks separately within disjoint periods."""
    probe = search.probe
    width, cap, repeats = _LIMITS[effort]
    names = list(dict.fromkeys(names))[:width]
    k = len(probe.keys)
    if probe.valid:
        rare = np.bincount(search.y).min() / len(search.y)
        cap = max(cap, min(4096, int(np.ceil(9 / rare))))
    cap = min(cap, memory // max(1, 512 * len(names)))
    info = dict(width=len(names), rows_limit=cap, permutations=0, reason="unavailable")

    def empty(reason):
        info["reason"] = reason
        return (
            pd.DataFrame(columns=_STABILITY),
            pd.DataFrame(columns=_BLOCKS),
            pd.DataFrame(columns=_SHADOW),
            info,
        )

    if not names or not probe.valid:
        return empty("no_tuning")
    if probe.train_weight is not None:
        return empty("weighted_sample")
    if cap < 64 or k * len(names) * 9 * 128 > memory // 8:
        return empty("memory")
    groups = []
    for period, j, idx in _windows(probe, clock, releases):
        if len(idx) > cap:
            idx = idx[np.linspace(0, len(idx) - 1, cap, dtype=int)]
        groups.append((period, j, idx))
    if len(groups) != 4 or min(len(ix) for _, _, ix in groups) < 24:
        return empty("few_blocks")
    rows = np.concatenate([g[-1] for g in groups])
    fit = len(groups[0][-1]) + len(groups[1][-1])
    encoded = np.stack([_codes(search.values[c], fit, rows) for c in names])
    numeric = np.array([pd.api.types.is_numeric_dtype(search.values[c]) for c in names])
    rng = np.random.default_rng(42)
    records = []
    stats = []
    hits = []
    directions = []
    peaks = np.zeros(len(names), dtype=bool)
    start = 0
    for period, j, idx in groups:
        size = len(idx)
        target = probe.y[idx].astype(np.int32)
        codes = encoded[:, start : start + size]
        start += size
        available = np.bincount(target, minlength=k).min() >= 3
        if available:
            perm = [np.arange(size)] + [rng.permutation(size) for _ in range(repeats)]
            values = _information(codes, target, k, perm)
            threshold = np.quantile(values[1:], 0.9, axis=0, method="higher")
            hit = (values[0] > threshold + 1e-10) & (values[0] > np.log(10))
            direction = _direction(codes, target) if k == 2 else np.full(len(names), np.nan)
            direction[~numeric | (codes == 8).any(axis=1)] = np.nan
            if period == "tuning" and j == 2 and size >= 128:
                # Extra look at the trailing quarter of tuning. Calibrate
                # the screen at the same horizon for the entire shadow panel.
                recent = np.arange(size // 2, size)
                if clock is not None:
                    recent = np.flatnonzero(clock[idx] >= clock[idx[size // 2]])
                if np.bincount(target[recent], minlength=k).min() >= 4:
                    perm = [np.arange(len(recent))] + [
                        rng.permutation(len(recent)) for _ in range(repeats)
                    ]
                    tail = _information(codes[:, recent], target[recent], k, perm)
                    peaks = tail[0] > tail[1:].max(axis=0) + np.log(20 * len(names))
        else:
            values = np.full((repeats + 1, len(names)), np.nan)
            threshold = direction = np.full(len(names), np.nan)
            hit = np.zeros(len(names), dtype=bool)
        hits.append(hit)
        stats.append(values)
        directions.append(direction)
        records.extend(
            (
                c,
                period,
                j,
                size,
                values[0, i] / size,
                threshold[i] / size,
                bool(hit[i]) if available else None,
                direction[i],
            )
            for i, c in enumerate(names)
        )
    blocks = pd.DataFrame(records, columns=_BLOCKS)
    valid = np.isfinite(np.asarray(stats)[:, 0, 0])
    if not valid.any():
        state, _, shadow, info = empty("rare_classes")
        return state, blocks, shadow, info
    # Compare identical aggregate statistics for the observed and shadow panels.
    stats = np.asarray(stats)
    hits = np.asarray(hits)
    dirs = np.asarray(directions)
    valid_count = int(valid.sum())
    scores = stats[valid].sum(axis=0)
    shadow = _shadow_table(names, scores)
    info.update(permutations=repeats, reason="measured", rows=len(rows), blocks=valid_count)
    state = []
    for i, c in enumerate(names):
        wins = hits[:, i]
        count = int(wins.sum())
        old, now = int(wins[:2].sum()), int(wins[2:].sum())
        late = bool(
            valid.all() and old < 2 and peaks[i] and stats[-1, 0, i] > stats[:3, 0, i].mean()
        )
        a, b = dirs[:2, i], dirs[2:, i]
        sign = bool(
            np.all(np.isfinite(dirs[:, i]))
            and old
            and now
            and a.mean() * b.mean() < 0
            and min(abs(a.mean()), abs(b.mean())) > 0.08
        )
        if not valid.all():
            status = "limited"
        elif sign:
            status = "reversed"
        elif late or (now == 2 and old == 0):
            status = "emerging"
        elif old == 2 and now == 0:
            status = "fading"
        elif count >= 3:
            status = "stable"
        elif count >= 1:
            status = "intermittent"
        else:
            status = "unresolved"
        s = search.values[c].iloc[rows]
        miss = s.isna().to_numpy(copy=True)
        if numeric[i]:
            miss |= ~np.isfinite(s.to_numpy(dtype=float, na_value=np.nan))
        earlier = np.bincount(encoded[i, :fit], minlength=9) / fit
        recent = np.bincount(encoded[i, fit:], minlength=9) / (len(rows) - fit)
        state.append(
            (
                c,
                valid_count,
                count,
                count / valid_count,
                old,
                now,
                status,
                sign,
                late,
                miss[:fit].mean(),
                miss[fit:].mean(),
                0.5 * abs(earlier - recent).sum(),
            )
        )
    return pd.DataFrame(state, columns=_STABILITY), blocks, shadow, info
