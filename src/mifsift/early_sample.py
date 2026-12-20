"""Exact proportional quick-selection sample without a full-length label encoding."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .memory_guard import guard
from .sampling import take_vector

_BLOCK = 1_000_000
_BINARY_ERROR = "quick_select requires binary labels. For multiclass use select(method='mi')"


@dataclass(frozen=True)
class Sample:
    rows: np.ndarray
    cuts: tuple

    @property
    def parts(self):
        return tuple(np.split(np.arange(len(self.rows)), self.cuts))

    @property
    def screen(self):
        return self.rows[: self.cuts[0]]


def _source(value, frame, name):
    if isinstance(value, pd.Series):
        if not value.index.equals(frame.index):
            raise ValueError(f"{name} Series index must match data.index in order")
        if isinstance(value.dtype, np.dtype):
            value = value.to_numpy(copy=False)
    elif not isinstance(value, np.ndarray):
        value = np.asarray(value)
    if value.ndim != 1 or len(value) != len(frame):
        raise ValueError(f"{name} must be a 1D vector of length {len(frame)}")
    return value


def _part(a, start, stop):
    if isinstance(a, pd.Series):
        return np.asarray(a.iloc[start:stop])
    # Scanning a single label column of a mapped row-major table could fault
    # in the entire file. Reuse bounded reads, including for strided baselines.
    if not a.flags.c_contiguous or a.nbytes > 512 << 20:
        return take_vector(a, np.arange(start, min(stop, len(a))))
    return a[start:stop]


def gather(value, frame, name, rows, *, baseline_kind=None):
    """Retain validation of every baseline value even outside the selected rows."""
    a = _source(value, frame, name)
    if baseline_kind is not None:
        for start in range(0, len(a), _BLOCK):
            x = _part(a, start, start + _BLOCK)
            if pd.isna(x).any():
                raise ValueError("baseline contains missing values")
            b = x.astype(float, copy=False)
            if not np.isfinite(b).all():
                raise ValueError("Baseline must be finite")
            if baseline_kind == "probability" and ((b < 0).any() or (b > 1).any()):
                raise ValueError("Probabilities must be in [0,1]")
    if isinstance(a, pd.Series):
        return np.asarray(a.iloc[rows])
    return take_vector(a, rows)


def _counts(x):
    if x.dtype.kind in "bu" and x.max() <= 1:
        ones = int(np.count_nonzero(x))
        return {value: count for value, count in ((0, len(x) - ones), (1, ones)) if count}
    if pd.isna(x).any():
        raise ValueError("target contains missing values")
    codes, levels = pd.factorize(x, sort=False)
    if len(levels) > 2:
        raise ValueError(_BINARY_ERROR)
    return dict(zip(levels, np.bincount(codes)))


def _choose(a, positive_label, maximum, seed):
    n = len(a)
    bounds = (0, 3 * n // 5, 4 * n // 5, n)
    k = (0, 3 * maximum // 5, 4 * maximum // 5, maximum)
    counts = []
    x_is_object = a.dtype.kind == "O"
    labels = {}
    for lo, hi in zip(bounds, bounds[1:]):
        blocks = []
        for start in range(lo, hi, _BLOCK):
            end = min(start + _BLOCK, hi)
            totals = _counts(_part(a, start, end))
            if x_is_object and not all(np.isscalar(c) for c in totals):
                return None
            labels.update(totals)
            if len(labels) > 2:
                raise ValueError(_BINARY_ERROR)
            blocks.append((start, end, totals))
        counts.append(blocks)
    if len(labels) != 2:
        raise ValueError("Expected a discrete classification target with 2..128 classes")
    # Match Data's sorted class dictionary, including explicit reversal.
    _, classes = pd.factorize(np.asarray(list(labels), dtype=object), sort=True)
    if positive_label is not None:
        if positive_label not in classes:
            raise ValueError("positive_label must be a known label of a binary target")
        if classes[0] == positive_label:
            classes = classes[::-1]
    rng = np.random.default_rng(seed)
    result = []
    for i, blocks in enumerate(counts):
        size = bounds[i + 1] - bounds[i]
        budget = k[i + 1] - k[i]
        positives = sum(int(freq.get(classes[1], 0)) for _, _, freq in blocks)
        if not 0 < positives < size:
            raise ValueError("Each split must contain both classes. Supply split explicitly")
        if size <= budget:
            result.append(np.arange(bounds[i], bounds[i + 1]))
            continue
        quota = max(1, min(budget - 1, round(positives / size * budget)))
        # choice(flatnonzero(...)) draws exactly these integer ranks. Both
        # classes share a single second pass, skipping blocks with no draws.
        draws = (
            np.sort(rng.choice(size - positives, size=budget - quota, replace=False)),
            np.sort(rng.choice(positives, size=quota, replace=False)),
        )
        chosen = []
        offsets = [0, 0]
        first = [0, 0]
        for start, end, freq in blocks:
            block = None
            for j, (cls, ranks) in enumerate(zip(classes, draws)):
                limit = offsets[j] + int(freq.get(cls, 0))
                last = ranks.searchsorted(limit)
                if last > first[j]:
                    if block is None:
                        block = _part(a, start, end)
                    positions = np.flatnonzero(block == cls)
                    chosen.append(start + positions[ranks[first[j] : last] - offsets[j]])
                first[j], offsets[j] = last, limit
        result.append(np.sort(np.concatenate(chosen)))
    rows = np.concatenate(result)
    if n < 2**31:
        rows = rows.astype(np.int32, copy=False)
    return Sample(rows, (len(result[0]), len(result[0]) + len(result[1])))


def prepare(data, target, maximum, positive_label, seed):
    """Unsupported inputs retain the original Data/partitions path."""
    if not isinstance(data, (np.ndarray, pd.DataFrame)) or data.ndim != 2 or len(data) <= maximum:
        return None
    frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data, copy=False)
    if not frame.columns.is_unique:
        return None
    if isinstance(target, (str, int, np.integer)):
        if target not in frame:
            return None
        target = frame[target]
    a = _source(target, frame, "target")
    if type(a) not in (np.ndarray, np.memmap) or a.dtype.kind not in "biufOUS":
        return None
    guard("quick_select (sample)", 32 * maximum)
    return _choose(a, positive_label, maximum, seed)
