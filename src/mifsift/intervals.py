"""Streaming features over visible event intervals, not values in a window."""

from __future__ import annotations

import heapq
import math
from bisect import bisect_left, insort
from collections import defaultdict
from copy import deepcopy

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .asof import timestamps
from .auto_schema import memory_limit
from .history import _NAT


def _quantile(values, q):
    ix = (len(values) - 1) * q
    i = int(ix)
    return values[i] if i == ix else values[i] + (ix - i) * (values[i + 1] - values[i])


class _Timeline:
    """Records become eligible after both occurrence and publication. Never revise emitted rows."""

    def __init__(self, cap, versioned):
        self.cap = cap
        self.versioned = versioned
        self.pending = []
        self.by_id = {}
        self.lines = defaultdict(list)
        self.serial = 0
        self.cursor = None
        self.stored = 0
        self.limit = memory_limit() // 2048

    def _line(self, entity, group, item, delete=False):
        a = self.lines[entity, group]
        if delete:
            j = bisect_left(a, item)
            if j < len(a) and a[j] == item:
                a.pop(j)
                self.stored -= 1
            return
        insort(a, item)
        self.stored += 1
        if not self.versioned and len(a) > self.cap:
            a.pop(0)
            self.stored -= 1

    def advance(self, now):
        if self.cursor is not None and now < self.cursor:
            raise ValueError("Batches must be ordered by decision time")
        self.cursor = now
        while self.pending and self.pending[0][0] < now:
            _published, seq, key, uid, version, t, group = heapq.heappop(self.pending)
            item = (t, seq)
            if self.versioned:
                old = self.by_id.get((key, uid))
                if old:
                    if version == old[0]:
                        raise ValueError("Ambiguous event revision")
                    if version < old[0]:
                        continue
                    self._line(key, None, old[1], True)
                    if old[2] is not None:
                        self._line(key, old[2], old[1], True)
                self.by_id[key, uid] = (version, item, group)
            self._line(key, None, item)
            if group is not None:
                self._line(key, group, item)

    def push(self, now, key, t, release, uid, version, group):
        if release == _NAT:
            return
        if self.stored + len(self.pending) >= self.limit:
            raise MemoryError("Timeline exceeds memory budget. Partition by entity.")
        self.serial += 1
        heapq.heappush(
            self.pending,
            (max(int(now), int(release), int(t)), self.serial, key, uid, version, t, group),
        )


class TemporalFeatures(TransformerMixin, BaseEstimator):
    """Past-only durations in seconds. Use fit_transform on training rows and transform on future rows."""

    def __init__(
        self,
        entity,
        time,
        *,
        available_at=None,
        event_id=None,
        version=None,
        decision_time=None,
        event_type=None,
        types=(),
        transitions=(),
        windows=(3, 10),
        short=60.0,
        quantiles=(0.1, 0.9),
        periods=("1d", "7d"),
    ):
        self.entity = entity
        self.time = time
        self.available_at = available_at
        self.event_id = event_id
        self.version = version
        self.decision_time = decision_time
        self.event_type = event_type
        self.types = types
        self.transitions = transitions
        self.windows = windows
        self.short = short
        self.quantiles = quantiles
        self.periods = periods

    def _init(self, X):
        for name in ("_state_", "report_"):
            self.__dict__.pop(name, None)
        self._zone = time_ns_zone(X, self.decision_time or self.time)
        self._layout()
        # A→B may need an A arbitrarily far before the last B.
        return _Timeline(
            2**63 if self.transitions else max(self.windows) + 1, self.event_id is not None
        )

    def _layout(self):
        if not self.windows or any(not isinstance(w, int) or w < 1 for w in self.windows):
            raise ValueError("windows count positive numbers of gaps")
        if (
            not np.isfinite(self.short)
            or self.short < 0
            or any(not 0 <= q <= 1 for q in self.quantiles)
        ):
            raise ValueError("Invalid gap thresholds")
        if self.version is not None and self.event_id is None:
            raise ValueError("version requires event_id")
        if (self.types or self.transitions) and self.event_type is None:
            raise ValueError("Typed gaps require event_type")
        self._types = set(self.types).union(*map(set, self.transitions))
        if any(pd.isna(t) for t in self._types):
            raise ValueError("Missing event type")
        self._periods = [
            int(pd.Timedelta(p[:-1] + "D" if isinstance(p, str) and p.endswith("d") else p).value)
            for p in self.periods
        ]
        if any(p <= 0 for p in self._periods):
            raise ValueError("periods must be positive")
        names = ["since", "last_gap"]
        for w in self.windows:
            names.extend(
                f"{k}__{w}"
                for k in [
                    "mean",
                    "std",
                    "median",
                    "short_share",
                    "trend",
                    "log_mean",
                    *[f"q{q:g}" for q in self.quantiles],
                ]
            )
        for t in self.types:
            names.extend([f"since__{t}", f"last_gap__{t}"])
        names.extend(f"transition__{a}__{b}" for a, b in self.transitions)
        names.extend(f"{op}__{p}" for p in self.periods for op in ("sin", "cos"))
        if len(set(names)) != len(names):
            raise ValueError("Duplicate temporal feature names")
        self._names = ["gap__" + k for k in names]
        return len(self._names)

    def _run(self, X, state, emit=True):
        clock, t, available = timestamps(
            X, self.decision_time or self.time, self.time, self.available_at
        )
        if len(X) and self._zone != time_ns_zone(X, self.decision_time or self.time):
            raise ValueError("Inconsistent timezone awareness")
        if np.any(t == _NAT) or np.any(t > clock):
            raise ValueError("Event cannot follow its decision time")
        if available is None:
            available = t
        key = X[self.entity].to_numpy()
        if pd.isna(key).any():
            raise ValueError("Missing entity")
        ids = X[self.event_id].to_numpy() if self.event_id is not None else None
        versions = X[self.version].to_numpy() if self.version is not None else available
        if ids is not None and (
            pd.isna(ids).any()
            or (self.version is not None and not pd.api.types.is_integer_dtype(X[self.version]))
            or pd.isna(versions).any()
        ):
            raise ValueError("Nonmissing event ids and integer versions required")
        kinds = X[self.event_type].to_numpy() if self.event_type is not None else None
        if emit:
            if len(X) * len(self._names) * 8 > memory_limit():
                raise MemoryError("Use transform_batches for large temporal outputs")
            matrix = np.full((len(X), len(self._names)), np.nan)
        for i in np.argsort(clock, kind="stable"):
            now = int(clock[i])
            k = key[i]
            state.advance(now)
            if emit:
                matrix[i] = self._values(state.lines, k, now)
            group = (
                kinds[i]
                if kinds is not None and not pd.isna(kinds[i]) and kinds[i] in self._types
                else None
            )
            state.push(
                now,
                k,
                int(t[i]),
                int(available[i]),
                None if ids is None else ids[i],
                versions[i],
                group,
            )
        if emit:
            return pd.DataFrame(matrix, index=X.index, columns=self._names)

    def _values(self, lines, key, now):
        line = lines.get((key, None), [])
        nan = np.nan

        def last(seq):
            return [
                (now - seq[-1][0]) / 1e9 if seq else nan,
                (seq[-1][0] - seq[-2][0]) / 1e9 if len(seq) > 1 else nan,
            ]

        out = last(line)
        events = line[-max(self.windows) - 1 :]
        gaps = [(b[0] - a[0]) / 1e9 for a, b in zip(events, events[1:])]
        # One sort per short window. Avoid a chain of tiny NumPy allocations per row.
        for w in self.windows:
            g = gaps[-w:]
            n = len(g)
            if not n:
                out.extend([nan] * (6 + len(self.quantiles)))
                continue
            avg = math.fsum(g) / n
            trend = nan
            if n > 1:
                slope = math.fsum((2 * i - n + 1) * v for i, v in enumerate(g))
                trend = 6 * slope / (n * (n * n - 1))
            sigma = math.sqrt(math.fsum((v - avg) ** 2 for v in g) / n)
            share = sum(v <= self.short for v in g) / n
            g.sort()
            out.extend((avg, sigma, _quantile(g, 0.5), share, trend, math.log1p(avg)))
            out.extend(_quantile(g, q) for q in self.quantiles)
        for kind in self.types:
            out.extend(last(lines.get((key, kind), [])))
        for a, b in self.transitions:
            left, right = lines.get((key, a), []), lines.get((key, b), [])
            j = bisect_left(left, right[-1]) if right else 0
            out.append((right[-1][0] - left[j - 1][0]) / 1e9 if j else nan)
        for p in self._periods:
            angle = 2 * np.pi * (now % p) / p
            out.extend((math.sin(angle), math.cos(angle)))
        return out

    def _fit(self, X, emit):
        state = self._init(X)
        out = self._run(X, state, emit)
        self._state_ = state
        self.report_ = pd.DataFrame(
            dict(
                feature=self._names,
                source=self.time,
                unit=[
                    "seconds"
                    if k.split("__")[1] not in ("sin", "cos", "short_share", "log_mean")
                    else "unitless"
                    for k in self._names
                ],
            )
        )
        return out

    def fit(self, X, y=None):
        self._fit(X, False)
        return self

    def fit_transform(self, X, y=None):
        return self._fit(X, True)

    def transform_batches(self, X):
        check_is_fitted(self, "_state_")
        state = deepcopy(self._state_)
        for batch in X:
            yield self._run(batch, state)

    def transform(self, X):
        return next(self.transform_batches([X]))

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "_state_")
        return np.array(self._names, dtype=object)


def time_ns_zone(frame, name):
    from .history import time_ns

    return time_ns(frame[name], return_aware=True)[1]
