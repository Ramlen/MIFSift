"""Shared cutoffs for feature visibility, label maturity and independent units."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .history import _NAT, time_ns


def timestamps(frame, time, *others):
    """Distinguish unavailable dates from the first observed date."""
    clock, aware = time_ns(frame[time], return_aware=True)
    out = [clock]
    for key in others:
        if key is None:
            out.append(None)
            continue
        vector, zone = time_ns(frame[key], return_aware=True, allow_nat=True)
        if zone is not None and zone != aware:
            raise ValueError("Inconsistent timezone awareness")
        out.append(vector)
    return out


def _codes(frame, key):
    ids, _ = pd.factorize(frame[key], sort=False)
    if np.any(ids < 0):
        raise ValueError(f"Missing identifier in {key}")
    return ids


@dataclass(eq=False)
class AsOfSplit:
    """Absolute positions, filters and fold ledger for one ordered frame."""

    parts: tuple
    clock: np.ndarray
    released: np.ndarray
    visible: np.ndarray
    units: tuple
    metadata: tuple
    report: pd.DataFrame
    index: pd.Index
    date_key: str
    label_key: str | None
    availability_key: str | None
    history: list = field(default_factory=list)

    def __iter__(self):
        return iter(self.parts)

    def __len__(self):
        return len(self.parts)

    def __getitem__(self, item):
        return self.parts[item]

    def _check(self, frame):
        if not self.index.equals(frame.index):
            raise ValueError("AsOfSplit requires its original row index and order")
        t, r, a = timestamps(frame, self.date_key, self.label_key, self.availability_key)
        if (
            not np.array_equal(t, self.clock)
            or not np.array_equal(t if r is None else r, self.released)
            or not np.array_equal(
                np.ones(len(t), bool) if a is None else (a != _NAT) & (a <= t), self.visible
            )
            or any(not np.array_equal(_codes(frame, c), u) for c, u in self.units)
        ):
            raise ValueError("AsOfSplit metadata changed")

    def training(self, rows, validation, stage="tournament"):
        """Strictly past mature training positions, disjoint from validation units."""
        rows, validation = np.asarray(rows), np.asarray(validation)
        cutoff = self.clock[validation].min()
        keep = (self.clock[rows] < cutoff) & self.visible[rows]
        keep &= (self.released[rows] != _NAT) & (self.released[rows] < cutoff)
        for _, u in self.units:
            keep &= ~np.isin(u[rows], u[validation])
        self.history.append(
            dict(
                stage=stage,
                cutoff_ns=int(cutoff),
                candidates=len(rows),
                used=int(keep.sum()),
                validation=len(validation),
            )
        )
        return rows[keep]

    def cv(self, rows=None, n_splits=3):
        """Forward folds relative to rows (screen by default)."""
        return _MatureCV(self, self.parts[0] if rows is None else np.asarray(rows), n_splits)


class _MatureCV:
    def __init__(self, plan, rows, count):
        self.plan, self.rows, self.count = plan, rows, count

    def split(self, frame, y, groups=None):
        p, rows = self.plan, self.rows
        if len(frame) != len(rows) or np.any(np.diff(rows) <= 0):
            raise ValueError("CV rows must be sorted and aligned")
        if not isinstance(self.count, int) or self.count < 2:
            raise ValueError("AsOfSplit requires an integer cv >= 2")
        ticks = p.clock[rows]
        cuts = np.searchsorted(
            ticks, ticks[(np.arange(1, self.count + 1) * len(rows)) // (self.count + 1)]
        )
        k = len(np.unique(y))
        for lo, hi in zip(cuts, np.r_[cuts[1:], len(rows)]):
            if not lo or lo == hi:
                continue
            va = np.arange(lo, hi)
            tr = np.searchsorted(rows, p.training(rows[:lo], rows[va], "cv"))
            if groups is not None:
                group_values = np.asarray(groups)
                tr = tr[~np.isin(group_values[tr], group_values[va])]
            if len(np.unique(y[tr])) == k == len(np.unique(y[va])):
                yield tr, va


def as_of_split(
    data,
    time,
    *,
    label_available_at=None,
    feature_available_at=None,
    event_id=None,
    group=None,
    cutoffs=None,
    audit_end=None,
    split=None,
):
    """Plan screen/tune/audit. Ties belong to the later period. Positions are absolute."""
    t, r, a = timestamps(data, time, label_available_at, feature_available_at)
    if not len(t) or np.any(t[1:] < t[:-1]):
        raise ValueError("Sort input by decision time before computing a split")
    if r is None:
        r = t
    if np.any((r != _NAT) & (r < t)):
        raise ValueError("Label time precedes prediction")
    visible = np.ones(len(t), bool) if a is None else (a != _NAT) & (a <= t)
    units = tuple((key, _codes(data, key)) for key in (event_id, group) if key is not None)
    if split is not None and cutoffs is not None:
        raise ValueError("Supply split or cutoffs")

    def instants(values):
        x, aware = time_ns(values, return_aware=True)
        if aware != time_ns(data[time].iloc[:1], return_aware=True)[1]:
            raise ValueError("Cutoff timezone mismatch")
        return x

    if split is None:
        positions = np.arange(len(t))
        cuts = instants(cutoffs) if cutoffs is not None else t[[3 * len(t) // 5, 4 * len(t) // 5]]
        if len(cuts) != 2 or cuts[0] >= cuts[1]:
            raise ValueError("Expected two increasing cutoffs")
        parts = np.split(positions, np.searchsorted(t, cuts))
    else:
        from .data import _indices

        parts = [_indices(x, len(t)) for x in split]
        if len(parts) != 3 or any(not len(p) or np.any(np.diff(p) <= 0) for p in parts):
            raise ValueError("Expected three nonempty sorted splits")
        if any(t[left[-1]] >= t[h[0]] for left, h in zip(parts, parts[1:])):
            raise ValueError("Overlapping periods or tied timestamps")
        cuts = t[[parts[1][0], parts[2][0]]]
    last = instants([audit_end])[0] if audit_end is not None else np.iinfo(np.int64).max
    if last <= cuts[-1]:
        raise ValueError("audit_end must follow the audit start")
    out = []
    counts = []
    for i, (name, rows, stop) in enumerate(zip(("screen", "tune", "audit"), parts, [*cuts, last])):
        available = visible[rows] & (t[rows] < stop)
        mature = (r[rows] != _NAT) & (r[rows] < stop)
        keep = available & mature
        for _, u in units:
            for later in parts[i + 1 :]:
                keep &= ~np.isin(u[rows], u[later])
        if not keep.any():
            raise ValueError(f"Empty {name} after availability and group isolation")
        out.append(rows[keep])
        counts.append(
            dict(
                stage=name,
                rows=len(rows),
                used=int(keep.sum()),
                coverage=keep.mean(),
                unavailable=int((~available).sum()),
                immature=int((available & ~mature).sum()),
                overlapping=int((available & mature & ~keep).sum()),
                cutoff_ns=int(stop),
            )
        )
    meta = tuple(
        c
        for c in (time, label_available_at, feature_available_at, event_id, group)
        if c is not None
    )
    return AsOfSplit(
        tuple(out),
        t.copy(),
        r.copy(),
        visible,
        units,
        meta,
        pd.DataFrame(counts),
        data.index.copy(),
        time,
        label_available_at,
        feature_available_at,
    )


def take_screen(plan, frame, v):
    if v is None or hasattr(v, "predict") or isinstance(v, (str, int, np.integer)):
        return v
    if isinstance(v, pd.Series):
        if not v.index.equals(frame.index):
            raise ValueError("Misaligned input vector")
        return v.iloc[plan[0]]
    if np.shape(v) != (len(frame),):
        raise ValueError("Align vectors to the full input")
    return np.asarray(v)[plan[0]]


def split_features(split, data, features, conditional, target, baseline, groups):
    if not isinstance(split, AsOfSplit):
        return features
    split._check(data)
    from .data import _names

    protected = set(split.metadata)
    if protected.intersection(_names(conditional) if conditional is not None else []):
        raise ValueError("Split metadata cannot be conditional features")
    if features is not None:
        if protected.intersection(_names(features)):
            raise ValueError("Split metadata cannot be features")
        return features
    for v in (target, baseline, groups):
        if isinstance(v, (str, int, np.integer)):
            protected.add(v)
        elif isinstance(v, pd.Series) and v.name in data and v.equals(data[v.name]):
            protected.add(v.name)
    return [
        c
        for c in data
        if c not in protected and c not in (_names(conditional) if conditional is not None else [])
    ]


def encoding_view(cv, plan, n):
    """Map compact model matrices back to absolute times, including sequence wrappers."""
    if plan is not None:
        return plan, np.arange(n)
    if isinstance(cv, int):
        return None
    from .sequence_labels import EventCV
    from .temporal import ForwardCV

    while isinstance(cv, (EventCV, ForwardCV)):
        cv = cv.cv
    if not isinstance(cv, _MatureCV):
        return None
    if n == len(cv.rows):
        return cv.plan, cv.rows
    # The sequence finalist refit joins all three periods in chronological order.
    if n == sum(map(len, cv.plan)):
        return cv.plan, np.concatenate(cv.plan.parts)
    raise ValueError("Cannot align as-of categorical encoders with source positions")


def subset_encoding(source, dest, rows):
    if source.encoding_view is not None:
        plan, absolute = source.encoding_view
        dest.encoding_view = plan, absolute[rows]
