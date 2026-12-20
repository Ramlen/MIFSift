"""Deterministic recipes shared by discovery and transform."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import pandas as pd

from .data import _names
from .history import build_history
from .sequence_features import AGGREGATIONS, CURRENT_AGGREGATIONS, KERNELS, aggregate_window

CHANGES = ("mean_shift", "mean_ratio")
_BASIC = ("count", "mean", "std", "min", "max", "last", "delta", "trend", "ewm", *CHANGES)


def _mapping(param, sources, name):
    if isinstance(param, Mapping):
        if set(param) - set(sources):
            raise ValueError(f"{name} keys must be sequence columns")
        return {s: param.get(s) for s in sources}
    return dict.fromkeys(sources, param)


@dataclass(frozen=True)
class Source:
    column: str
    time: str | None
    entity: str | None
    timestamps: str | None
    current: str | None
    order: str

    def build(self, frame, context=None):
        return build_history(
            frame,
            self.column,
            entity=self.entity,
            time=self.time,
            timestamps=self.timestamps,
            current=self.current,
            order=self.order,
            context=context,
        )


def sources_for(data, sequences, entity, time, timestamps, order, current):
    names = _names(sequences)
    if (
        not names
        or len(set(names)) != len(names)
        or not all(isinstance(s, str) and s for s in names)
    ):
        raise ValueError("sequences must contain distinct nonempty column names")
    if current is True:
        if entity is None:
            raise ValueError("Pass current column names for array histories")
        current = {s: s for s in names}
    elif current is False:
        current = None
    stamp = _mapping(timestamps, names, "timestamps")
    now = _mapping(current, names, "current")
    inputs = [*names, entity, time, *stamp.values(), *now.values()]
    if any(c is not None and (not isinstance(c, str) or c not in data) for c in inputs):
        raise ValueError("Unknown or invalid sequence, time, entity, timestamps or current column")
    if entity is not None and any(s in (entity, time) for s in names):
        raise ValueError("Sequence values must be distinct from entity and time")
    return [Source(s, time, entity, stamp[s], now[s], order) for s in names]


def _duration(value):
    # Stable, unambiguous fixed units across pandas releases.
    if not isinstance(value, str) or not re.fullmatch(
        r"[1-9]\d*(?:ns|us|ms|s|min|h|d|D|w|W)", value
    ):
        raise ValueError(
            "Use positive window counts, None or durations such as '30min', '6h', '7d'"
        )
    try:
        return pd.Timedelta(value.replace("d", "D").replace("w", "W")).value
    except (ValueError, OverflowError) as exc:
        raise ValueError("Invalid duration window") from exc


def _windows(history, windows, rows):
    if isinstance(windows, str) and windows == "auto":
        depth = int(history.lengths[rows].max())
        counts = [i for i in (3, 5, 10, 20, 50, 100, 200, 500, 1000) if i <= depth]
        if not counts or depth > counts[-1]:
            counts.append(None)
        return counts + (["1h", "6h", "1d", "7d", "30d"] if history.timed else [])
    rules = [windows] if windows is None or np.isscalar(windows) else list(windows)
    counts, dates = set(), {}
    for value in rules:
        if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.timedelta64)):
            if value < 1:
                raise ValueError("Use positive count windows")
            counts.add(int(value))
        elif value is not None:
            dates[_duration(value)] = value
    ordered = sorted(counts) + ([None] if None in rules else []) + [dates[d] for d in sorted(dates)]
    if not rules or len(ordered) != len(rules):
        raise ValueError("windows must be nonempty and distinct")
    return ordered


def _aggregations(source, request, feature_set):
    if feature_set not in ("interpretable", "all"):
        raise ValueError("feature_set must be 'interpretable' or 'all'")
    valid = AGGREGATIONS + CHANGES
    if isinstance(request, str) and request in ("auto", "all"):
        names = _BASIC if request == "auto" else valid
        if source.current is not None:
            names += CURRENT_AGGREGATIONS
        if feature_set == "all":
            names += KERNELS
        return names
    names = _names(request)
    if (
        not names
        or len(names) != len(set(names))
        or set(names) - set(valid + CURRENT_AGGREGATIONS + KERNELS)
    ):
        raise ValueError("Unknown, empty or duplicate aggregations")
    if source.current is None and set(names).intersection(CURRENT_AGGREGATIONS):
        raise ValueError("Current comparisons require current values")
    if feature_set != "all" and set(names).intersection(KERNELS):
        raise ValueError("Convolutions require feature_set='all'")
    return names


@dataclass(frozen=True)
class Recipe:
    source: Source
    window: int | str | None
    aggregation: str

    @property
    def name(self):
        suffix = "all" if self.window is None else str(self.window)
        return f"{self.source.column}__{self.aggregation}__{suffix}"

    def describe(self):
        return dict(
            feature=self.name,
            sequence=self.source.column,
            aggregation=self.aggregation,
            window="all" if self.window is None else self.window,
            window_kind="all"
            if self.window is None
            else "events"
            if isinstance(self.window, int)
            else "time",
            interpretable=self.aggregation not in KERNELS,
        )


def _prior(history, window, start):
    if isinstance(window, int):
        return np.maximum(history.starts, start - min(window, len(history.values)))
    # Clamp twice rather than constructing a potentially overflowing 2 * duration.
    ns = _duration(window)
    earlier = np.maximum(history._now, pd.NaT.value + ns) - ns
    return replace(history, ends=start, _now=earlier).bounds(window)[0]


def _values(history, window, names, batch_size, bounds=None):
    start, end = history.bounds(window) if bounds is None else bounds
    active = replace(history, starts=start, ends=end)
    conventional = [s for s in names if s not in CHANGES]
    changes = [s for s in names if s in CHANGES and window is not None]
    if changes and "mean" not in conventional:
        conventional.append("mean")
    if not conventional:
        return
    for key, values in aggregate_window(active, None, conventional, row_batch_size=batch_size):
        if key in names:
            yield key, values
        if key == "mean" and changes:
            previous = replace(history, starts=_prior(history, window, start), ends=start)
            _, before = next(aggregate_window(previous, None, ["mean"], row_batch_size=batch_size))
            for change in changes:
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    result = values - before if change == "mean_shift" else values / before
                result[~np.isfinite(result)] = np.nan
                yield change, result


def period(data, sources, times, rows):
    """Isolate a period without losing unlabelled or skipped events from the past."""
    names = dict.fromkeys(
        name
        for s in sources
        for name in (s.column, s.time, s.entity, s.timestamps, s.current)
        if name is not None
    )
    frame = data.loc[:, list(names)]
    if sources[0].entity is None:
        return frame.iloc[rows], np.arange(len(rows)), None
    first, last = times[rows[0]], times[rows[-1]]
    ids = np.flatnonzero((times >= first) & (times <= last))
    before = np.flatnonzero(times < first)
    context = frame.iloc[before] if len(before) else None
    return frame.iloc[ids], np.searchsorted(ids, rows), context


def generate(
    data,
    sources,
    windows,
    aggregations,
    feature_set,
    rows,
    batch_size,
    *,
    costs=None,
    context=None,
    reserved=None,
):
    seen = set()
    reserved = data.columns if reserved is None else reserved
    for source in sources:
        history = source.build(data, context=context)
        names = _aggregations(source, aggregations, feature_set)
        for window in _windows(history, windows, rows):
            start, end = history.bounds(window)
            median = float(np.median(end[rows] - start[rows]))
            tick = perf_counter()
            for agg, values in _values(history, window, names, batch_size, (start, end)):
                elapsed = perf_counter() - tick
                recipe = Recipe(source, window, agg)
                if recipe.name in seen or recipe.name in reserved:
                    raise ValueError(f"Generated column name collision: {recipe.name!r}")
                seen.add(recipe.name)
                if costs is not None:
                    costs[recipe.name] = elapsed * 1000
                yield recipe, values[rows], median
                tick = perf_counter()
    if not seen:
        raise ValueError("No compatible aggregation and window pairs")


def materialize(frame, recipes, batch_size, context=None):
    """Only materialize requested recipes, reusing each source once."""
    groups = {}
    for recipe in recipes:
        groups.setdefault(recipe.source, {}).setdefault(recipe.window, []).append(
            recipe.aggregation
        )
    columns = {}
    for source, by_window in groups.items():
        needs_current = any(
            set(aggs).intersection(CURRENT_AGGREGATIONS) for aggs in by_window.values()
        )
        spec = source if needs_current else replace(source, current=None)
        history = spec.build(frame, context=context)
        for window, aggs in by_window.items():
            for agg, values in _values(history, window, aggs, batch_size):
                columns[Recipe(source, window, agg).name] = values
    return pd.DataFrame({r.name: columns[r.name] for r in recipes}, index=frame.index, copy=False)
