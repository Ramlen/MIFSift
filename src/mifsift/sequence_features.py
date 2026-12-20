"""Numerical features on ordered history slices. No target or learned parameters."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from pandas.api.indexers import BaseIndexer

AGGREGATIONS = (
    "count",
    "sum",
    "mean",
    "std",
    "min",
    "max",
    "median",
    "q25",
    "q75",
    "iqr",
    "mad",
    "last",
    "first",
    "delta",
    "trend",
    "ewm",
    "entropy",
    "unique",
    "positive_rate",
    "change_rate",
    "autocorr",
    "up_streak",
    "last_zscore",
)
CURRENT_AGGREGATIONS = (
    "current_delta",
    "current_ratio",
    "current_zscore",
    "current_robust_zscore",
)
_FILTERS = {
    f"conv_{shape}_d{d}_{stat}": (shape, d, stat)
    for shape in ("rise", "peak")
    for d in (1, 2, 4)
    for stat in ("ppv", "max")
}
KERNELS = tuple(_FILTERS)
_QUANTILES = {"median": 0.5, "q25": 0.25, "q75": 0.75}
_DEPENDS = {
    "iqr": ("q75", "q25"),
    "mad": ("median",),
    "last_zscore": ("last", "mean", "std"),
    "current_delta": ("mean",),
    "current_ratio": ("mean",),
    "current_zscore": ("mean", "std"),
    "current_robust_zscore": ("median", "mad"),
}
_MAX_CELLS = 524_288


def _prefix_count(mask):
    prefix = np.empty(len(mask) + 1, dtype=np.intp)
    prefix[0] = 0
    np.cumsum(mask, out=prefix[1:])
    return prefix


def _finite(x, start, end):
    """Compress missing cells once. Every half-open window stays a half-open window."""
    valid = np.isfinite(x)
    if valid.all():
        return x, start, end
    counts = _prefix_count(valid)
    return x[valid], counts[start], counts[end]


def _ratio(x, denominator, center=0.0, factor=1.0):
    out = np.full(len(x), np.nan)
    ok = np.isfinite(denominator) & (denominator != 0)
    with np.errstate(over="ignore", invalid="ignore"):
        diff = x - center
        np.divide(diff / factor, denominator, out=out, where=ok)
        # Opposite finite extremes can have a finite standardized difference.
        bad = ok & np.isinf(diff) & np.isfinite(x)
        if bad.any():
            half = x[bad] * 0.5 - center[bad] * 0.5
            out[bad] = (half / denominator[bad]) * (2 / factor)
    return out


class _Indexer(BaseIndexer):
    """The public pandas rolling API supplies incremental reductions for overlapping rows."""

    def get_window_bounds(
        self, num_values=0, min_periods=None, center=None, closed=None, step=None
    ):
        return self.lo, self.hi


def _overlap(x, start, end, size):
    """Use a rolling pass only if expanding windows would repeatedly copy many cells."""
    if size < max(100_000, 4 * (len(x) + len(start))):
        return None
    order = None
    if np.any(end[1:] < end[:-1]) or np.any(start[1:] < start[:-1]):
        order = np.lexsort((start, end))
        start, end = start[order], end[order]
        if np.any(start[1:] < start[:-1]):
            return None
    # BaseIndexer requires one output per input. The history buffer and the
    # requests can have different lengths (empty rows, context and tied times).
    n = len(start)
    if n < len(x):
        start = np.pad(start, (0, len(x) - n), constant_values=len(x))
        end = np.pad(end, (0, len(x) - n), constant_values=len(x))
    return start.astype(np.int64, copy=False), end.astype(np.int64, copy=False), order


def _rolling(x, plan, n, name):
    start, end, order = plan
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)), constant_values=np.nan)
    roll = pd.Series(x, copy=False).rolling(_Indexer(lo=start, hi=end), min_periods=1)
    if name in _QUANTILES:
        result = roll.quantile(_QUANTILES[name])
    elif name == "std":
        result = roll.std(ddof=0)
    else:
        result = getattr(roll, name)()
    values = result.to_numpy(copy=False)[:n]
    if order is None:
        return values.copy()
    out = np.empty(n)
    out[order] = values
    return out


def _rolling_trend(x, plan, start, lengths, batch):
    """OLS with locally centered times, using two sliding sums for long overlaps."""
    n = len(start)
    weighted = _rolling(x * np.arange(len(x)), plan, n, "sum")
    correction = _rolling(x, plan, n, "sum") * (start + (lengths - 1) * 0.5)
    numerator = weighted - correction
    divisor = lengths * (lengths.astype(float) ** 2 - 1) / 12
    out = _ratio(numerator, divisor)
    # Large absolute offsets can remove the slope by cancellation. Recompute the
    # ambiguous nonconstant windows with the locally scaled, centered reduction.
    ambiguous = (lengths > 1) & (np.abs(numerator) <= 1e-8 * np.abs(correction))
    if ambiguous.any():
        i = np.flatnonzero(ambiguous)
        changes = _prefix_count(x[1:] != x[:-1])
        varied = changes[start[i] + lengths[i] - 1] != changes[start[i]]
        out[i] = 0.0
        j = i[varied]
        out[j] = _reduce(x, start[j], lengths[j], "trend", batch)
    return out


def _rolling_ewm(x, start, lengths, batch):
    """Subtract pre-window history from one exponentially weighted prefix."""
    from scipy.signal import lfilter

    prefix = np.empty(len(x) + 1)
    prefix[0] = 0.0
    prefix[1:] = lfilter([1.0], [1.0, -0.5], x)
    decay = np.exp2(-lengths.astype(float))
    correction = decay * prefix[start]
    numerator = prefix[start + lengths] - correction
    out = _ratio(numerator, 2 * (1 - decay))
    bad = (lengths > 0) & (np.abs(numerator) < 1e-7 * np.abs(correction))
    if bad.any():
        out[bad] = _reduce(x, start[bad], lengths[bad], "ewm", batch)
    return out


def _rolling_autocorr(x, plan, start, lengths, batch):
    """Rolling correlation of the two lag-one sequences, excluding cross-window pairs."""
    lo, hi, order = plan
    pair_plan = lo, np.maximum(lo, hi - 1), order
    n = len(start)
    right = np.roll(x, -1)  # Its last cell is outside every pair window.
    left_mean = _rolling(x, pair_plan, n, "mean")
    right_mean = _rolling(right, pair_plan, n, "mean")
    cov = _rolling(x * right, pair_plan, n, "mean") - left_mean * right_mean
    std = _rolling(x, pair_plan, n, "std") * _rolling(right, pair_plan, n, "std")
    result = _ratio(cov, std)

    # Detect constant windows exactly. Large offsets can lose the covariance
    # when subtracting two nearly equal products, so recenter locally if needed.
    changes = _prefix_count(x[1:] != x[:-1])
    i = np.flatnonzero(lengths >= 3)
    first, last = start[i], start[i] + lengths[i] - 1
    varied = (changes[last - 1] != changes[first]) & (changes[last] != changes[first + 1])
    result[lengths < 3] = np.nan
    result[i[~varied]] = np.nan
    j = i[varied]
    suspect = j[
        ~np.isfinite(result[j])
        | (np.abs(result[j]) > 1 + 1e-10)
        | (std[j] < 1e-5 * np.abs(left_mean[j] * right_mean[j]))
    ]
    if len(suspect):
        result[suspect] = _reduce(x, start[suspect], lengths[suspect], "autocorr", batch)
    return np.clip(result, -1.0, 1.0)


def _rolling_frequency(x, plan, n):
    """Each valid observation enters and exits the sorted windows at most once.

    Sort those transitions by value and time. The running count returns to zero
    at each value boundary. Only counts 0→1 and 1→0 affect the number of unique
    values. The entropy update is the corresponding change in count*log(count).
    """
    starts, ends, order = plan
    positions = np.arange(len(x))
    enter = np.searchsorted(ends[:n], positions, side="right")
    leave = np.searchsorted(starts[:n], positions, side="right")
    active = enter < leave
    times = np.column_stack((enter[active], leave[active])).ravel()
    del positions, enter, leave
    events = np.lexsort((times, np.repeat(x[active], 2)))
    times = times[events]
    step = 1 - 2 * (events % 2).astype(np.int8)
    del events, active
    high = step.cumsum()
    high += step < 0
    distinct = np.bincount(times, step * (high == 1), minlength=n + 1)[:n].cumsum()
    freq = np.arange(int(high.max(initial=0)) + 1, dtype=float)
    freq[1:] *= np.log(freq[1:])
    change = step * (freq[high] - freq[high - 1])
    del freq, high, step
    log_total = np.bincount(times, change, minlength=n + 1)[:n].cumsum()
    lengths = ends[:n] - starts[:n]
    entropy = np.full(n, np.nan)
    ok = lengths > 0
    entropy[ok] = np.log(lengths[ok]) - log_total[ok] / lengths[ok]
    entropy[distinct == 1] = 0.0
    distinct[~ok] = np.nan
    if order is not None:
        restore = np.argsort(order)
        return distinct[restore], entropy[restore]
    return distinct, entropy


def _batches(lengths, batch, minimum):
    """Cap both rows and gathered valid cells. A single long history is never split."""
    for off in range(0, len(lengths), batch):
        local = lengths[off : off + batch]
        rows = np.flatnonzero(local >= minimum)
        if not len(rows):
            continue
        cumulative = np.cumsum(local[rows], dtype=np.int64)
        first = 0
        while first < len(rows):
            limit = (cumulative[first - 1] if first else 0) + _MAX_CELLS
            stop = max(first + 1, np.searchsorted(cumulative, limit, side="right"))
            yield off + rows[first:stop]
            first = stop


def _interp(values, offsets, sizes, q):
    """Linear interpolation between two order statistics, including opposite extremes."""
    rank = q * (sizes - 1)
    pos = offsets + rank.astype(np.intp)
    fraction = rank - np.floor(rank)
    lo, hi = values[pos], values[pos + (fraction > 0)]
    return lo * (1 - fraction) + hi * fraction


def _scale(values, offsets):
    """An exact power-of-two scale per row keeps squares and sums in range."""
    peak = np.maximum.reduceat(np.abs(values), offsets)
    exponent = np.frexp(peak)[1] - 1
    return np.ldexp(np.ones_like(peak), exponent)


def _sort_rows(values, lengths, owner, position):
    """Sort similar-sized rows locally. Avoid a giant rectangle on ragged inputs."""
    width = lengths.max()
    if width == lengths.min():
        return np.sort(values.reshape(len(lengths), -1), axis=1).ravel()
    if width * len(lengths) <= 2 * len(values):
        tmp = np.full((len(lengths), width), np.inf)
        tmp[owner, position] = values
        tmp.sort(axis=1)
        return tmp[owner, position]
    return values[np.lexsort((values, owner))]


def _mad(values, lengths, owner, position, offsets):
    """Align the middle elements so a single partition works for different lengths."""
    mid = max(1, int(lengths.max()) // 2)
    if (2 * mid + 1) * len(lengths) > 2 * len(values):
        return _interp(_sort_rows(values, lengths, owner, position), offsets, lengths, 0.5)
    tmp = np.empty((len(lengths), 2 * mid + 1))
    tmp[:, :mid] = -np.inf
    tmp[:, mid:] = np.inf
    tmp[owner, mid + position - lengths[owner] // 2] = values
    tmp.partition((mid - 1, mid), axis=1)
    result = tmp[:, mid].copy()
    even = lengths % 2 == 0
    result[even] = (result[even] + tmp[even, mid - 1]) * 0.5
    return result


def _small(x, start, lengths, name, center=None):
    """One ragged block. No padding to the longest input or row-by-row Python loop."""
    offsets = lengths.cumsum() - lengths
    owner = np.repeat(np.arange(len(lengths)), lengths)
    position = np.arange(len(owner)) - offsets[owner]
    if np.all(start - offsets == start[0]):
        values = x[start[0] : start[0] + len(owner)]
    else:
        values = x[start[owner] + position]
    if name in ("min", "max"):
        op = np.minimum if name == "min" else np.maximum
        return op.reduceat(values, offsets)
    if name in _QUANTILES or name in ("entropy", "unique"):
        sorted_values = _sort_rows(values, lengths, owner, position)
        if name in _QUANTILES:
            return _interp(sorted_values, offsets, lengths, _QUANTILES[name])
        distinct = np.empty(len(owner), dtype=bool)
        distinct[1:] = sorted_values[1:] != sorted_values[:-1]
        distinct[offsets] = True
        if name == "unique":
            return np.add.reduceat(distinct, offsets, dtype=np.intp)
        run = np.flatnonzero(distinct)
        counts = np.diff(np.append(run, len(owner)))
        first_run = np.searchsorted(run, offsets)
        # Sum p log(1/p), giving exact zero to any constant window.
        return np.add.reduceat(counts * np.log(lengths[owner[run]] / counts), first_run) / lengths

    scale = _scale(values, offsets)
    v = values / scale[owner]
    if name == "sum":
        return np.add.reduceat(v, offsets) * scale
    if name == "mad":
        absolute = np.abs(v - (center / scale)[owner])
        return _mad(absolute, lengths, owner, position, offsets) * scale
    if name == "ewm":
        # Adjusted EW mean, alpha=1/2. Position of the latest valid cell has weight one.
        weights = np.exp2(position + 1.0 - lengths[owner])
        avg = np.add.reduceat(weights * v, offsets) / np.add.reduceat(weights, offsets)
        return (
            np.clip(avg, np.minimum.reduceat(v, offsets), np.maximum.reduceat(v, offsets)) * scale
        )
    if name == "mean":
        return np.add.reduceat(v, offsets) / lengths * scale
    if name == "autocorr":
        before = v[position < lengths[owner] - 1]
        after = v[position > 0]
        sizes = lengths - 1
        starts = offsets - np.arange(len(lengths))

        def centered(a):
            delta = a - np.repeat(a[starts], sizes)
            delta -= np.repeat(np.add.reduceat(delta, starts) / sizes, sizes)
            return delta

        a, b = centered(before), centered(after)
        norm = np.sqrt(np.add.reduceat(a * a, starts)) * np.sqrt(np.add.reduceat(b * b, starts))
        return np.clip(_ratio(np.add.reduceat(a * b, starts), norm), -1.0, 1.0)

    # Center before differencing: large offsets must not swamp small changes.
    delta = v - v[offsets][owner]
    if name == "std":
        delta -= (np.add.reduceat(delta, offsets) / lengths)[owner]
        return np.sqrt(np.add.reduceat(delta * delta, offsets) / lengths) * scale
    assert name == "trend"
    centered_index = position - 0.5 * (lengths[owner] - 1)
    covariance = np.add.reduceat(centered_index * delta, offsets)
    return covariance / (lengths * (lengths.astype(float) ** 2 - 1) / 12) * scale


def _filter(values, start, end, shape, dilation, stat, batch):
    """Only triples with all three observed taps participate. Never bridge a missing tap."""
    if len(values) <= 2 * dilation:
        return np.full(len(start), np.nan)
    a, b, c = values[: -2 * dilation], values[dilation:-dilation], values[2 * dilation :]
    valid = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
    with np.errstate(over="ignore", invalid="ignore"):
        response = (b - a) + (b - c) if shape == "peak" else c - a
        if shape == "peak":
            # A single subtraction may overflow even for a representable response.
            bad = valid & ~np.isfinite(response)
            if bad.any():
                response[bad] = (b[bad] * 0.5 - a[bad] * 0.25 - c[bad] * 0.25) * 4
        if stat == "ppv":
            response = (response > 0).astype(float)
    response[~valid] = np.nan
    left = np.minimum(start, len(response))
    right = np.maximum(left, end - 2 * dilation)
    x, lo, hi = _finite(response, left, right)
    if stat == "ppv":
        hits = _prefix_count(x > 0)
        return _ratio(hits[hi] - hits[lo], hi - lo)
    lengths = hi - lo
    result = _reduce(x, lo, lengths, "max", batch, plan=_overlap(x, lo, hi, lengths.sum()))
    # A positive overflow is the true maximum, even if a smaller tap is finite.
    if np.isposinf(response).any():
        overflow = _prefix_count(np.isposinf(response))
        result[overflow[right] > overflow[left]] = np.nan
    return result


def _reduce(x, start, lengths, name, batch, center=None, plan=None):
    if plan is not None:
        if name in ("mean", "sum", "min", "max", "std", *_QUANTILES):
            out = _rolling(x, plan, len(start), name)
            if name == "std":
                # Removing old observations can leave positive round-off even
                # when the remaining window has exactly one distinct value.
                changes = _prefix_count(x[1:] != x[:-1])
                i = np.flatnonzero(lengths)
                flat = changes[start[i] + lengths[i] - 1] == changes[start[i]]
                out[i[flat]] = 0.0
                suspect = i[~flat & (out[i] <= 1e-6 * np.abs(x[start[i]]))]
                if len(suspect):
                    out[suspect] = _reduce(x, start[suspect], lengths[suspect], "std", batch)
            return out
        if name == "mad" and lengths.sum() > 5_000_000:
            # For a few distinct window medians, reuse incremental medians.
            medians = np.unique(center[np.isfinite(center)])
            if len(medians) <= 8:
                out = np.full(len(start), np.nan)
                for m in medians:
                    active = center == m
                    out[active] = _rolling(np.abs(x - m), plan, len(start), "median")[active]
                return out
        if name == "trend":
            return _rolling_trend(x, plan, start, lengths, batch)
        if name == "ewm":
            return _rolling_ewm(x, start, lengths, batch)
        if name == "autocorr":
            return _rolling_autocorr(x, plan, start, lengths, batch)
    minimum = {"autocorr": 3, "trend": 2}.get(name, 1)
    out = np.full(len(start), np.nan)
    if name == "ewm":
        # At lag 2150 even the largest finite float contributes less than the
        # smallest subnormal. This also avoids expanding very long histories.
        start = start + np.maximum(lengths - 2150, 0)
        lengths = np.minimum(lengths, 2150)
    for rows in _batches(lengths, batch, minimum):
        out[rows] = _small(
            x, start[rows], lengths[rows], name, None if center is None else center[rows]
        )
    return out


def _basic(x, start, end, lengths, name):
    if name == "count":
        return lengths.astype(float)
    if name == "positive_rate":
        prefix = _prefix_count(x > 0)
        return _ratio(prefix[end] - prefix[start], lengths)
    if name == "change_rate":
        prefix = _prefix_count(x[1:] != x[:-1])
        valid = lengths > 1
        out = np.full(len(start), np.nan)
        out[valid] = (prefix[end[valid] - 1] - prefix[start[valid]]) / (lengths[valid] - 1)
        return out
    valid = lengths > 0
    out = np.full(len(start), np.nan)
    lo, last = start[valid], end[valid] - 1
    if name == "up_streak":
        reset = np.zeros(len(x), np.intp)
        reset[1:] = np.where(x[1:] <= x[:-1], np.arange(1, len(x)), 0)
        np.maximum.accumulate(reset, out=reset)
        out[valid] = last - np.maximum(lo, reset[last])
    elif name == "delta":
        out[valid] = x[last] - x[lo]
    else:
        out[valid] = x[lo if name == "first" else last]
    return out


def aggregate_window(history, window, aggregations, *, row_batch_size=131_072):
    """Yield named float64 vectors in request order. All scalar features ignore missing cells.

    Use valid-position least squares for trend and Pearson correlation of lag-one pairs
    for autocorr. The final strict run counts increases, not observations. MAD is the
    unscaled median absolute deviation. The robust z-score uses 1.4826 times MAD.
    """
    names = (aggregations,) if isinstance(aggregations, str) else tuple(aggregations)
    allowed = AGGREGATIONS + CURRENT_AGGREGATIONS + KERNELS
    if not names or any(not isinstance(n, str) or n not in allowed for n in names):
        raise ValueError(f"Choose one or more valid aggregations from {allowed}")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate aggregations are not allowed")
    if set(names).intersection(CURRENT_AGGREGATIONS) and history.current is None:
        raise ValueError("Provide current for current_* aggregations")
    if (
        isinstance(row_batch_size, bool)
        or not isinstance(row_batch_size, int)
        or row_batch_size < 1
    ):
        raise ValueError("row_batch_size must be a positive integer")
    raw_start, raw_end = history.bounds(window)
    x, start, end = _finite(history.values, raw_start, raw_end)
    lengths = end - start
    plan = _overlap(x, start, end, lengths.sum())
    if plan is not None:
        peak = np.max(np.abs(x), initial=0)
        if peak > 1e140 or 0 < peak < 1e-140:
            plan = None

    cache = {}
    uses = Counter(names)
    # Reserve only reusable dependencies. A MAD needs one median per window.
    for name in set(names):
        uses.update(_DEPENDS.get(name, ()))
    if "mad" in uses and "mad" not in names:
        uses.update(("median",))

    def compute(name):
        if name in ("unique", "entropy") and plan is not None:
            unique, entropy = _rolling_frequency(x, plan, len(start))
            other = "entropy" if name == "unique" else "unique"
            if uses[other]:
                cache[other] = entropy if other == "entropy" else unique
            return unique if name == "unique" else entropy
        if name in _FILTERS:
            return _filter(history.values, raw_start, raw_end, *_FILTERS[name], row_batch_size)
        if name in ("count", "first", "last", "delta", "positive_rate", "change_rate", "up_streak"):
            return _basic(x, start, end, lengths, name)
        args = [take(dep) for dep in _DEPENDS.get(name, ())]
        if name == "iqr":
            return args[0] - args[1]
        if name == "last_zscore":
            return _ratio(args[0], args[2], args[1])
        if name == "current_delta":
            return history.current - args[0]
        if name == "current_ratio":
            return _ratio(history.current, args[0])
        if name in ("current_zscore", "current_robust_zscore"):
            factor = 1.4826 if name == "current_robust_zscore" else 1.0
            return _ratio(history.current, args[1], args[0], factor)
        return _reduce(x, start, lengths, name, row_batch_size, args[0] if args else None, plan)

    def take(name):
        value = cache.pop(name, None)
        if value is None:
            value = compute(name)
            value[~np.isfinite(value)] = np.nan
        uses[name] -= 1
        if uses[name] > 0:
            cache[name] = value
        return value

    for name in names:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            result = take(name)
        yield name, result
