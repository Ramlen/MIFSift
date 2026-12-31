"""Event-time exponential profiles with strict publication order and bounded state."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .asof import timestamps
from .auto_schema import memory_limit
from .data import _names
from .history import _NAT, time_ns

_STATISTICS = {
    "mass": "Σ w",
    "sum": "Σ w·x",
    "mean": "Σ w·x / Σ w",
    "std": "√(Σ w·(x−mean)² / Σ w)",
    "effective_n": "(Σ w)² / Σ w²",
    "delta": "current − mean",
    "ratio": "current / mean",
    "zscore": "(current − mean) / std",
}
_CURRENT = {"delta", "ratio", "zscore"}


def _scale(value):
    if isinstance(value, (int, float, np.number, bool)) or value is None:
        raise ValueError("Use explicit durations such as '30min' or '1D' for half_lives")
    try:
        # Normalize the day alias across pandas versions.
        if isinstance(value, str) and value.endswith("d"):
            value = value[:-1] + "D"
        ns = int(pd.Timedelta(value).value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid half_lives") from error
    if ns <= 0:
        raise ValueError("half_lives must be positive")
    return ns


def _update(old, t, x, scale):
    """Weighted parallel moments, anchored at the newest *event* time.

    A common factor cancels in means, standard deviations and effective
    counts. Keeping it outside the state preserves these ratios even after
    a very long idle period. Late additions retain their true age.
    """
    if old is None:
        return (t, 1.0, x, 0.0, 1.0)
    anchor, mass, mean, sigma, squares = old
    if t < anchor:
        weight = 2.0 ** ((t - anchor) / scale)
        if not weight:
            return old
    else:
        f = 2.0 ** ((anchor - t) / scale)
        if not f:
            return (t, 1.0, x, 0.0, 1.0)
        mass *= f
        squares *= f * f
        weight = 1.0
        anchor = t
    total = mass + weight
    a, b = mass / total, weight / total
    delta = x - mean
    if math.isfinite(delta):
        center = mean + b * delta if b <= 0.5 else x - a * delta
        spread = math.sqrt(a * b) * delta
    else:
        center = a * mean + b * x
        corr = math.sqrt(a * b)
        spread = corr * x - corr * mean
    return (
        anchor,
        total,
        center,
        math.hypot(math.sqrt(a) * sigma, spread),
        squares + weight * weight,
    )


def _values(state, now, scale, current, metrics):
    if state is None:
        return [0.0 if op in ("mass", "sum") else math.nan for op in metrics]
    anchor, mass, mean, sigma, squares = state
    count = mass * 2.0 ** ((anchor - now) / scale)
    result = []
    for op in metrics:
        if op == "mass":
            v = count
        elif op == "sum":
            v = count * mean
        elif op == "mean":
            v = mean
        elif op == "std":
            v = sigma
        elif op == "effective_n":
            v = mass * mass / squares
        elif op == "delta":
            v = current - mean
        elif op == "ratio":
            v = current / mean if mean else math.nan
        else:
            v = (current - mean) / sigma if sigma else math.nan
        result.append(v if math.isfinite(v) else math.nan)
    return result


class _Changes:
    """Only materialize entities updated by a single request."""

    def __init__(self, base):
        self.base = base
        self.changes = {}
        self.size = len(base)

    def get(self, key):
        current = self.changes.get(key)
        return self.base.get(key) if current is None else current

    def __setitem__(self, key, value):
        if key not in self.changes and key not in self.base:
            self.size += 1
        self.changes[key] = value

    def __len__(self):
        return self.size


def _due(pending, last):
    """Extract the strict prefix without copying the heap of future releases.

    A heap node at or beyond the last decision prunes its entire subtree.
    For a large drain, copying the list avoids paying for a second heap pass.
    """
    if len(pending) <= 128:
        return pending.copy(), None
    work = [0]
    due = []
    while work:
        i = work.pop()
        if i >= len(pending) or pending[i][0] >= last:
            continue
        due.append(pending[i])
        if len(due) > len(pending) // 4:
            return pending.copy(), None
        work.extend((2 * i + 1, 2 * i + 2))
    heapq.heapify(due)
    return due, len(due)


@dataclass
class _Bank:
    profiles: dict | _Changes = field(default_factory=dict)
    pending: list = field(default_factory=list)
    cursor: int | None = None
    serial: int = 0
    aware: bool | None = None

    def fork(self):
        # Entries are immutable. Replacing a profile cannot modify a frozen fit.
        return _Bank(
            self.profiles.copy(), self.pending.copy(), self.cursor, self.serial, self.aware
        )

    def advance(self, now, scales, check):
        if self.cursor is not None and now < self.cursor:
            raise ValueError("Batches must be ordered by decision time")
        self.cursor = now
        while self.pending and self.pending[0][0] < now:
            _, _, key, t, items = heapq.heappop(self.pending)
            old = self.profiles.get(key)
            if old is None:
                # One decision can release an entire backlog. A profile for
                # multiple time scales can be far larger than the queued row.
                check(1)
            profile = list(old) if old is not None else [None] * (len(items) * len(scales))
            for j, x in enumerate(items):
                if math.isfinite(x):
                    for k, h in enumerate(scales):
                        i = j * len(scales) + k
                        profile[i] = _update(profile[i], t, x, h)
            self.profiles[key] = tuple(profile)


class _Batch(_Bank):
    """Single-writer transaction. Inactive entities and future releases stay shared."""

    def __init__(self, base):
        super().__init__(_Changes(base.profiles), [], base.cursor, base.serial, base.aware)
        self.base = base
        self.waiting = len(base.pending)
        self.drained = None

    def prepare(self, last):
        self.pending, self.drained = _due(self.base.pending, last)
        self.waiting = 0 if self.drained is None else len(self.base.pending) - self.drained

    def commit(self):
        # The batch was validated and its output materialized. Each entry
        # extracted by _due was consumed before the last decision. Only the
        # new events still waiting for a later decision are left to merge.
        parent = self.base
        if self.drained is not None:
            for _ in range(self.drained):
                heapq.heappop(parent.pending)
            for item in self.pending:
                heapq.heappush(parent.pending, item)
        else:
            parent.pending = self.pending
        parent.profiles.update(self.profiles.changes)
        parent.cursor, parent.serial, parent.aware = self.cursor, self.serial, self.aware
        return parent


class DecayFeatures(TransformerMixin, BaseEstimator):
    """Strictly past, exponentially weighted activity in physical time.

    Each row describes a new immutable event, not a revision. One or several
    entity keys (e.g. client and channel) define a group. Use fit_transform on
    training data and transform_batches for a chronological stream. Only
    partial_fit and partial_fit_transform extend fitted history. NaT availability means
    never visible. Target labels are ignored.
    """

    def __init__(
        self,
        entity,
        time,
        values,
        *,
        half_lives=("1h", "1d"),
        statistics=("mass", "mean", "std", "zscore"),
        decision_time=None,
        available_at=None,
        prefix="decay",
    ):
        self.entity = entity
        self.time = time
        self.values = values
        self.half_lives = half_lives
        self.statistics = statistics
        self.decision_time = decision_time
        self.available_at = available_at
        self.prefix = prefix

    def _columns(self):
        return list(
            dict.fromkeys(
                [
                    *_names(self.entity),
                    *_names(self.values),
                    self.time,
                    *(c for c in (self.decision_time, self.available_at) if c is not None),
                ]
            )
        )

    def _layout(self):
        keys = _names(self.entity)
        cols = _names(self.values)
        if not keys or not cols or len(set(keys + cols)) != len(keys) + len(cols):
            raise ValueError("Use distinct nonempty entity and values columns")
        if self.time is None or set(keys + cols).intersection(
            (self.time, self.decision_time, self.available_at)
        ):
            raise ValueError("Use a time column distinct from entity and values")
        if not isinstance(self.prefix, str) or not self.prefix:
            raise ValueError("prefix must be a nonempty string")
        stats = _names(self.statistics)
        if not stats or len(set(stats)) != len(stats) or any(m not in _STATISTICS for m in stats):
            raise ValueError(f"Choose unique statistics from {tuple(_STATISTICS)}")
        raw = (
            [self.half_lives]
            if isinstance(self.half_lives, (str, timedelta, int, float, np.number))
            else _names(self.half_lives)
        )
        scales = [_scale(h) for h in raw]
        if not scales or len(set(scales)) != len(scales):
            raise ValueError("Use distinct nonempty half_lives")
        fields = [
            (f"{self.prefix}__{c}__{h}__{m}", c, str(h), m)
            for c in cols
            for h in raw
            for m in stats
        ]
        if len(set(f[0] for f in fields)) != len(fields):
            raise ValueError("Duplicate decay feature names")
        self._keys, self._cols, self._stats, self._scales = keys, cols, stats, scales
        self._fields = fields
        return len(fields)

    def _prepare(self, X, state):
        if (
            not isinstance(X, pd.DataFrame)
            or not X.columns.is_unique
            or set(self._columns()) - set(X)
        ):
            raise ValueError(
                "Expected a DataFrame with the required decay columns and unique names"
            )
        clock_name = self.time if self.decision_time is None else self.decision_time
        clock, t, available = timestamps(X, clock_name, self.time, self.available_at)
        if len(clock):
            _, aware = time_ns(X[clock_name], return_aware=True)
            if state.aware is not None and state.aware != aware:
                raise ValueError("Inconsistent timezone awareness")
            state.aware = aware
        if (t == _NAT).any() or (t > clock).any():
            raise ValueError("Each event must occur by its decision time")
        available = t if available is None else available
        if any(X[c].isna().any() for c in self._keys):
            raise ValueError("Missing entity")
        for c in self._keys:
            if X[c].dtype.kind == "O" and not all(pd.api.types.is_hashable(k) for k in X[c].array):
                raise ValueError("Expected hashable entity keys")
        if len(self._keys) == 1:
            keys = X[self._keys[0]].to_numpy()
        else:
            keys = list(zip(*(X[c].to_numpy() for c in self._keys)))
        if any(X[c].dtype.kind in "cMm" for c in self._cols):
            raise ValueError("Decay values must be real numbers")
        try:
            values = [
                pd.to_numeric(X[c], errors="raise").to_numpy(dtype=float, na_value=np.nan)
                for c in self._cols
            ]
        except (ValueError, TypeError) as error:
            raise ValueError("Decay values must be numeric") from error
        return clock, t, available, keys, values

    def _state_costs(self):
        cell_cost = 384 + len(self._cols) * len(self._scales) * 256 + len(self._keys) * 128
        pending_cost = 512 + len(self._cols) * 48 + len(self._keys) * 128
        return cell_cost, pending_cost

    def _run(self, X, state, emit):
        budget = memory_limit()
        width = len(self._fields)
        cell_cost, pending_cost = self._state_costs()
        buffers = len(X) * (
            80 + len(self._keys) * 48 + len(self._cols) * 8 + (8 * width if emit else 0)
        )

        waiting = state.waiting if isinstance(state, _Batch) else 0

        def check(extra_profiles=0):
            if (
                buffers
                + (len(state.profiles) + extra_profiles) * cell_cost
                + (waiting + len(state.pending)) * pending_cost
                > budget
            ):
                raise MemoryError(
                    "Decay profiles exceed memory budget. Partition by entity or reduce batch size."
                )

        check()
        clock, t, available, keys, columns = self._prepare(X, state)
        order = (
            range(len(X)) if np.all(clock[1:] >= clock[:-1]) else np.argsort(clock, kind="stable")
        )
        if isinstance(state, _Batch):
            state.prepare(int(clock[order[-1]]) if len(order) else _NAT)
            waiting = state.waiting
        if emit:
            out = np.empty((len(X), width), dtype=float)
        for i in order:
            now = int(clock[i])
            release = int(available[i])
            key = keys[i]
            state.advance(now, self._scales, check)
            items = tuple(float(v[i]) for v in columns)
            if emit:
                old = state.profiles.get(key)
                row = []
                visible = release != _NAT and release <= now
                for j, v in enumerate(items):
                    current = v if visible and math.isfinite(v) else math.nan
                    for k, h in enumerate(self._scales):
                        rec = old[j * len(self._scales) + k] if old is not None else None
                        row.extend(_values(rec, now, h, current, self._stats))
                out[i] = row
            if release != _NAT and any(map(math.isfinite, items)):
                state.serial += 1
                heapq.heappush(
                    state.pending, (max(now, release), state.serial, key, int(t[i]), items)
                )
            check()
        if emit:
            return pd.DataFrame(out, index=X.index, columns=[r[0] for r in self._fields])

    def _start(self):
        for key in ("_state_", "report_", "state_summary_", "_parameters_"):
            self.__dict__.pop(key, None)
        self._layout()
        return _Bank()

    def _save(self, state):
        self._parameters_ = self._signature()
        self._state_ = state
        self.state_summary_ = dict(
            entities=len(state.profiles), pending=len(state.pending), clock_ns=state.cursor
        )
        if hasattr(self, "report_"):
            return
        self.report_ = pd.DataFrame(
            [
                dict(
                    feature=name,
                    source=c,
                    half_life=h,
                    statistic=m,
                    formula=_STATISTICS[m],
                    entity=tuple(self._keys),
                    uses_current=m in _CURRENT,
                )
                for name, c, h, m in self._fields
            ]
        )

    def fit(self, X, y=None):
        """Freeze history without allocating a dense training result."""
        return self.fit_batches([X])

    def fit_batches(self, X):
        """Fit on an ordered iterable of frames, including timestamps split across batches."""
        state = self._start()
        for frame in [X] if isinstance(X, pd.DataFrame) else X:
            self._run(frame, state, False)
        self._save(state)
        return self

    def _signature(self):
        return tuple((key, repr(val)) for key, val in self.get_params(deep=False).items())

    def _base(self):
        check_is_fitted(self, "_state_")
        if self._signature() != self._parameters_:
            raise ValueError("Parameters changed. Refit before using decay history")
        return self._state_

    def _batch(self, X, *, emit, update):
        if not hasattr(self, "_state_") and update:
            return self.fit_transform(X) if emit else self.fit(X)
        state = _Batch(self._base())
        result = self._run(X, state, emit)
        if update:
            self._save(state.commit())
        return result if emit else self

    def partial_fit(self, X, y=None):
        """Extend history with new events. Use one writer per estimator."""
        return self._batch(X, emit=False, update=True)

    def partial_fit_transform(self, X, y=None):
        """Return as-of features, then extend the bank exactly once for this batch.

        Starts empty if unfitted. Input and ordering errors leave prior state
        untouched. Serialize writes and do not replay acknowledged events.
        """
        return self._batch(X, emit=True, update=True)

    def fit_transform(self, X, y=None):
        state = self._start()
        result = self._run(X, state, True)
        self._save(state)
        return result

    def transform_batches(self, X):
        """Continue a private stream without changing the estimator."""
        base = self._base()
        if len(base.profiles) * 96 + len(base.pending) * 8 > memory_limit():
            raise MemoryError("Insufficient memory for a private decay stream")
        state = base.fork()
        for frame in [X] if isinstance(X, pd.DataFrame) else X:
            yield self._run(frame, state, True)

    def transform(self, X):
        return self._batch(X, emit=True, update=False)

    def save_checkpoint(self, path, *, position):
        """Create a new data-only local snapshot, including pending publications.

        Pass a nonempty string or nonnegative integer identifying the next
        unread position. Serialize updates and snapshots in the same writer.
        """
        from .decay_checkpoint import save

        save(self, self._base(), path, position)
        return self

    def load_checkpoint(self, path, *, position):
        """Resume a trusted snapshot after validating its configuration and cursor.

        Configure this estimator exactly as the writer. On error the old
        history remains intact. No source seek or output commit is performed.
        """
        from .decay_checkpoint import restore

        restore(self, path, position)
        return self

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "_state_")
        return np.array([r[0] for r in self._fields], dtype=object)
