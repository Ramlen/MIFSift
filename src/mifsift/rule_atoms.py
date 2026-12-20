"""Frozen scalar predicates, packed intersections and bounded working storage."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import pandas as pd

_COUNTS = (
    np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1).astype(np.uint8)
)


def popcount(bits):
    if hasattr(np, "bitwise_count"):
        return int(np.bitwise_count(bits).sum())
    return int(_COUNTS[bits].sum())


def _num(s):
    return pd.to_numeric(s, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _literal(v):
    if isinstance(v, str):
        return "'" + v.replace("'", "''") + "'"
    if isinstance(v, (bool, np.bool_)):
        return "TRUE" if v else "FALSE"
    if isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v):
        return repr(v.item() if isinstance(v, np.generic) else v)
    raise ValueError(f"Unsupported SQL literal of type {type(v).__name__}")


@dataclass(frozen=True)
class Predicate:
    column: object
    op: str
    value: object = None
    numeric: bool = False

    def apply(self, frame):
        s = frame[self.column]
        if not self.numeric:
            if self.op == "is_null":
                return s.isna().to_numpy()
            return s.eq(self.value).fillna(False).to_numpy(dtype=bool)
        x = _num(s)
        if self.op == "is_null":
            return ~np.isfinite(x)
        if self.op == "<=":
            return np.isfinite(x) & (x <= self.value)
        return np.isfinite(x) & (x > self.value)

    def format(self, *, sql=False):
        col = str(self.column)
        if sql:
            col = '"' + col.replace('"', '""') + '"'
        if self.op == "is_null":
            return f"{col} IS NULL"
        if sql:
            val = _literal(self.value)
        else:
            val = repr(self.value.item() if isinstance(self.value, np.generic) else self.value)
        return f"{col} {self.op} {val}"


def atoms(d, names, bins, max_categories):
    """Learn observed cut points on training data, preserving rare binary levels."""
    result = []
    rng = np.random.default_rng(d.seed)
    for col in names:
        if col in d.cats:
            s = d.frame[col]
            counts = s.value_counts(dropna=True)
            levels = counts[(counts > 0) & (counts < d.n)].nlargest(max_categories)
            result.extend(Predicate(col, "=", level) for level in levels.index)
            missing = int(s.isna().sum())
        else:
            x = d.numerical(col)
            valid = np.isfinite(x)
            missing = d.n - int(valid.sum())
            if missing < d.n:
                ref = x[valid] if missing else x
                lo, hi = ref.min(), ref.max()
                cap = d.cfg.bin_sample
                if cap is not None and len(ref) > cap:
                    ref = ref[rng.choice(len(ref), cap, replace=False)]
                if lo != hi:
                    cuts = np.unique(
                        np.quantile(ref, np.arange(1, bins) / bins, method="inverted_cdf")
                    )
                    if len(cuts) < bins - 1 or cuts[-1] == hi:
                        levels = np.unique(np.r_[lo, ref, hi])
                        cuts = levels[:-1] if len(levels) <= bins else cuts[cuts < hi]
                    for cut in cuts:
                        for op in ("<=", ">"):
                            result.append(Predicate(col, op, float(cut), True))
        if 0 < missing < d.n:
            result.append(Predicate(col, "is_null", numeric=col not in d.cats))
    return result


class PackedBank:
    """Cache only atom masks. A conjunction needs a single packed scratch buffer."""

    def __init__(self, predicates, frame, y, probabilities, memory_mb):
        self.items = predicates
        self.frame = frame
        self.n = len(y)
        self.capacity = (int(memory_mb) << 20) // ((self.n + 7) // 8)
        self.cache = OrderedDict()
        self.target = np.packbits(y)
        self.pos = np.flatnonzero(y)
        self.weights = None
        if probabilities is not None:
            weights = 1.0 - probabilities[self.pos]
            self.weights = np.cumsum(weights / weights.sum())
            self.weights[-1] = 1
        self.sample = None
        self.cursor = 0

    def get(self, i):
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        bits = np.packbits(self.items[i].apply(self.frame))
        if self.capacity:
            if len(self.cache) >= self.capacity:
                self.cache.popitem(last=False)
            self.cache[i] = bits
        return bits

    def intersect(self, key):
        bits = self.get(key[0]).copy()
        for i in key[1:]:
            bits &= self.get(i)
        return bits

    def positive_atoms(self, rng):
        # Amortize pandas work over a bounded batch of positive transactions.
        if self.sample is None or self.cursor == len(self.sample):
            size = max(1, min(512, 2**20 // max(1, len(self.items))))
            idx = (
                rng.integers(len(self.pos), size=size)
                if self.weights is None
                else self.weights.searchsorted(rng.random(size))
            )
            rows = self.pos[idx]
            self.sample = np.empty((size, len(self.items)), dtype=bool)
            subset = self.frame.iloc[rows]
            for i, atom in enumerate(self.items):
                self.sample[:, i] = atom.apply(subset)
            self.cursor = 0
        self.cursor += 1
        return np.flatnonzero(self.sample[self.cursor - 1])
