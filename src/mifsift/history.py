"""Chronological, strictly past views of ragged histories and transaction tables."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import date
from itertools import chain

import numpy as np
import pandas as pd

_NAT = np.iinfo(np.int64).min


def _parse_dates(values):
    if pd.api.types.is_datetime64_any_dtype(getattr(values, "dtype", None)):
        return pd.DatetimeIndex(values)
    # Bare epoch numbers have no declared resolution. Never interpret them as ns.
    kind = pd.api.types.infer_dtype(values, skipna=True)
    if kind not in ("datetime64", "datetime", "date", "string"):
        if not all(
            isinstance(v, (date, np.datetime64, str)) or (pd.api.types.is_scalar(v) and pd.isna(v))
            for v in values
        ):
            raise ValueError("Expected datetimes or ISO timestamps, not numeric epochs")
    if kind in ("string", "mixed") and any(
        isinstance(v, str) and v.strip().lower() in {"now", "today"} for v in values
    ):
        raise ValueError("Use explicit datetimes")
    # The pandas 2 ISO parser re-localizes aware datetime objects, losing
    # their DST fold. Parse real datetime objects directly, and preserve
    # their offsets explicitly if they accompany ISO strings.
    fmt = "ISO8601" if kind in ("string", "mixed") else None
    if kind == "mixed":
        values = [v.isoformat() if isinstance(v, date) else v for v in values]
    try:
        # pandas 2 warns about mixed offsets, pandas 3 raises. Handle both
        # without silently interpreting local timestamps as UTC.
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            return pd.DatetimeIndex(pd.to_datetime(values, format=fmt))
    except (ValueError, TypeError, FutureWarning):
        dates = pd.DatetimeIndex(pd.to_datetime(values, format=fmt, utc=True))
        if any(
            pd.Timestamp(v).tzinfo is None
            for v, missing in zip(values, dates.isna())
            if not missing
        ):
            raise ValueError("Cannot mix timezone-aware and timezone-naive timestamps")
        return dates


def time_ns(values, *, return_aware=False, allow_nat=False):
    """Convert 1D dates to checked int64 nanoseconds. Aware dates use UTC instants.

    With allow_nat=True, explicitly mask pd.NaT.value before comparing times.
    The optional awareness flag is None if no time was observed.
    """
    if np.ndim(values) != 1:
        raise ValueError("Expected one-dimensional datetime values")
    if not len(values) or (allow_nat and np.all(pd.isna(values))):
        ns, aware = np.full(len(values), _NAT, dtype=np.int64), None
    else:
        try:
            dates = _parse_dates(values)
            # asi8 alone may represent seconds, milliseconds or microseconds.
            ns = dates.as_unit("ns").asi8
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Invalid datetime values or inconsistent timezones: {exc}") from exc
        if not allow_nat and np.any(ns == _NAT):
            raise ValueError("Missing datetime values (NaT) are not allowed")
        aware = None if np.all(ns == _NAT) else dates.tz is not None
    return (ns, aware) if return_aware else ns


def _check_zone(a, b):
    if a is not None and b is not None and a != b:
        raise ValueError("Cannot mix timezone-aware and timezone-naive timestamps")


@dataclass(frozen=True)
class History:
    """Each input row points into one ordered segment of the shared values array."""

    values: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    current: np.ndarray | None
    offsets: np.ndarray
    _times: np.ndarray | None = None
    _now: np.ndarray | None = None
    _perm: np.ndarray | None = None

    @property
    def timed(self):
        return self._times is not None

    @property
    def lengths(self):
        return self.ends - self.starts

    def bounds(self, window):
        """Return half-open positions for the last N events or [now - duration, now)."""
        if window is None:
            return self.starts, self.ends
        if isinstance(window, (int, np.integer)) and not isinstance(window, (bool, np.timedelta64)):
            if window <= 0:
                raise ValueError("A count window must be positive")
            size = min(int(window), len(self.values))
            return np.maximum(self.starts, self.ends - size), self.ends
        if not isinstance(window, (str, pd.Timedelta)):
            raise ValueError("window must be None, a positive count or a duration")
        if not self.timed:
            raise ValueError("Duration windows require event timestamps and current time")
        try:
            if isinstance(window, str):
                window = window.replace("d", "D").replace("w", "W")
            delta = pd.Timedelta(window).value
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("Invalid duration window") from exc
        if delta <= 0:
            raise ValueError("A duration window must be positive")
        # Parallel lower bounds over *disjointly sorted* segments. Cap working
        # memory independently of the number of input rows or prior events.
        starts = self.starts.copy()
        for first in range(0, len(starts), 131_072):
            rows = slice(first, first + 131_072)
            lo, hi = starts[rows], self.ends[rows].copy()
            cutoff = np.maximum(self._now[rows], _NAT + delta) - delta
            active = np.flatnonzero(lo < hi)
            while len(active):
                mid = (lo[active] + hi[active]) // 2
                before = self._times[mid] < cutoff[active]
                lo[active[before]] = mid[before] + 1
                hi[active[~before]] = mid[~before]
                active = active[lo[active] < hi[active]]
        return starts, self.ends


def _column(frame, name):
    if name not in frame.columns or not isinstance(frame[name], pd.Series):
        raise ValueError(f"Unknown or ambiguous history column: {name!r}")
    return frame[name]


def _numeric(values, name):
    """Preserve missing events and their positions, treating infinities as missing."""
    try:
        if values.dtype.kind in "mMc":
            raise ValueError
        if isinstance(values, pd.Series):
            a = values.to_numpy(dtype=np.float64, na_value=np.nan)
        else:
            a = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        try:
            if values.dtype.kind != "O":
                raise ValueError
            a = pd.to_numeric(values, errors="raise")
            if a.dtype.kind in "mMc":
                raise ValueError
            a = np.asarray(a, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Expected numeric values in {name!r}") from exc
    if np.isinf(a).any():
        a = a.copy()
        a[np.isinf(a)] = np.nan
    return a


def _cells(values, reverse, name):
    for v in values:
        if pd.api.types.is_scalar(v) and pd.isna(v):
            yield ()
        elif (
            isinstance(
                v, (list, tuple, np.ndarray, pd.Series, pd.Index, pd.api.extensions.ExtensionArray)
            )
            and getattr(v, "ndim", 1) == 1
        ):
            yield v[::-1] if reverse else v
        else:
            raise ValueError(f"Expected one-dimensional arrays in history column {name!r}")


def _arrays(data, source, time, timestamps, order, current):
    if timestamps is not None and time is None:
        raise ValueError("A timestamps column requires a current time column")
    now, aware = (None, None) if time is None else time_ns(_column(data, time), return_aware=True)
    series = _column(data, source)
    dates = None if timestamps is None else _column(data, timestamps)
    reverse = order == "newest_first"
    lengths = np.zeros(len(data), dtype=np.intp)
    blocks, times = [], []
    for first in range(0, len(data), 32_768):
        rows = slice(first, first + 32_768)
        cells = list(_cells(series.iloc[rows], reverse, source))
        lengths[rows] = [len(c) for c in cells]
        try:
            values = np.concatenate(cells)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Expected one-dimensional numeric arrays in {source!r}") from exc
        if values.ndim != 1:
            raise ValueError(f"Expected one-dimensional numeric arrays in {source!r}")
        blocks.append(_numeric(values, source))
        if dates is not None:
            cells = list(_cells(dates.iloc[rows], reverse, timestamps))
            if not np.array_equal(lengths[rows], [len(c) for c in cells]):
                raise ValueError("History values and timestamps must have equal lengths per row")
            # Concatenating mixed datetime64 units directly could wrap an
            # out-of-range timestamp or discard timezone information.
            raw = np.fromiter(chain.from_iterable(cells), dtype=object, count=len(values))
            t, zone = time_ns(raw, return_aware=True)
            _check_zone(aware, zone)
            times.append(t)
    offsets = np.empty(len(data) + 1, dtype=np.intp)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    starts, ends = offsets[:-1], offsets[1:]
    events = None
    if dates is not None:
        events = np.concatenate(times) if times else np.empty(0, dtype=np.int64)
        nonempty = np.flatnonzero(lengths)
        disorder = events[1:] < events[:-1]
        disorder[starts[nonempty[1:]] - 1] = False
        if disorder.any():
            raise ValueError(f"History timestamps do not match order={order!r}")
        if (events[ends[nonempty] - 1] >= now[nonempty]).any():
            raise ValueError(
                "All history timestamps must be strictly earlier than the current time"
            )
    values = np.concatenate(blocks) if blocks else np.empty(0, dtype=np.float64)
    return History(values, starts, ends, current, offsets, events, now)


def _long_values(data, source, current, context):
    values = _numeric(_column(data, source), source)
    observed = None
    if current is not None:
        observed = values if current == source else _numeric(_column(data, current), current)
    if context is not None:
        values = np.concatenate((_numeric(_column(context, source), source), values))
    return values, observed


def _long(data, source, entity, time, current, context, keep_order):
    now, aware = time_ns(_column(data, time), return_aware=True)
    ids = _column(data, entity)
    values, observed = _long_values(data, source, current, context)
    times = now
    before = 0
    if context is not None:
        before = len(context)
        past, zone = time_ns(_column(context, time), return_aware=True)
        _check_zone(aware, zone)
        if before and len(now) and past.max() >= now.min():
            raise ValueError("context must be strictly earlier than every row of data")
        times = np.concatenate((past, now))
        # Object keys avoid converting mixed integer/string identifiers to strings.
        ids = np.concatenate((_column(context, entity).to_numpy(object), ids.to_numpy(object)))
    try:
        ids = pd.factorize(ids, sort=False)[0]
    except TypeError as exc:
        raise ValueError("Expected hashable entity identifiers") from exc
    if (ids < 0).any():
        raise ValueError("Missing entity identifiers are not allowed")

    # Stable within ties. Rows at the same instant share the first position
    # of their time block, so no peer can enter another peer's past.
    perm = np.lexsort((times, ids))
    keys, events = ids[perm], times[perm]
    boundary = np.ones(len(keys), dtype=bool)
    boundary[1:] = keys[1:] != keys[:-1]
    offsets = np.r_[np.flatnonzero(boundary), len(keys)]
    starts = offsets[ids[before:]]
    del keys, ids, times
    boundary[1:] |= events[1:] != events[:-1]
    first = np.arange(len(perm), dtype=np.intp)
    first[~boundary] = 0
    np.maximum.accumulate(first, out=first)
    ends = np.empty(len(data), dtype=np.intp)
    if before:
        target = perm >= before
        ends[perm[target] - before] = first[target]
    else:
        ends[perm] = first
    return History(
        values[perm], starts, ends, observed, offsets, events, now, perm if keep_order else None
    )


def build_history(
    data,
    source,
    *,
    entity=None,
    time=None,
    timestamps=None,
    order="oldest_first",
    current=None,
    context=None,
    keep_order=False,
):
    """Prepare numeric past events without expanding overlapping transaction histories.

    With entity=None, source contains arrays already ordered as declared by
    order. With entity set, source contains scalar observations. Only the
    latter form accepts an explicit, strictly earlier context DataFrame.
    """
    for frame in (data,) if context is None else (data, context):
        if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
            raise ValueError("History input must be a DataFrame with unique column names")
    if order not in ("oldest_first", "newest_first"):
        raise ValueError("order must be 'oldest_first' or 'newest_first'")
    if entity is None:
        if context is not None:
            raise ValueError("context requires an entity column")
        if current is not None and current == source:
            raise ValueError("Array histories require a separate current column")
        value = None if current is None else _numeric(_column(data, current), current)
        return _arrays(data, source, time, timestamps, order, value)
    if time is None or timestamps is not None:
        raise ValueError("Long histories require entity and time, without array timestamps")
    return _long(data, source, entity, time, current, context, keep_order)
