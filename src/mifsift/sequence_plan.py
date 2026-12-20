"""Deterministic recipes shared by discovery and transform."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import pandas as pd

from .data import _names
from .history import _long_values, build_history
from .segments import Segment, indices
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

    def build(self, frame, context=None, *, keep_order=False):
        return build_history(
            frame,
            self.column,
            entity=self.entity,
            time=self.time,
            timestamps=self.timestamps,
            current=self.current,
            order=self.order,
            context=context,
            keep_order=keep_order,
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
    segment: Segment | None = None
    segment_window: str = "global"
    match_rate: float | None = None

    @property
    def name(self):
        suffix = "all" if self.window is None else str(self.window)
        base = f"{self.source.column}__{self.aggregation}__{suffix}"
        if self.segment is None:
            return base
        return f"{base}__{self.segment.name}__{self.segment_window}"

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
            **(
                {}
                if self.segment is None
                else dict(
                    **self.segment.describe(),
                    segment_window=self.segment_window,
                    match_rate=self.match_rate,
                )
            ),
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


def period(data, sources, times, rows, extra=()):
    """Isolate a period without losing unlabelled or skipped events from the past."""
    names = dict.fromkeys(
        name
        for s in sources
        for name in (s.column, s.time, s.entity, s.timestamps, s.current)
        if name is not None
    )
    names.update(dict.fromkeys(extra))
    frame = data.loc[:, list(names)]
    if sources[0].entity is None:
        return frame.iloc[rows], np.arange(len(rows)), None
    first, last = times[rows[0]], times[rows[-1]]
    ids = np.flatnonzero((times >= first) & (times <= last))
    before = np.flatnonzero(times < first)
    context = frame.iloc[before] if len(before) else None
    return frame.iloc[ids], np.searchsorted(ids, rows), context


_SHARES = {"count_share": "count", "sum_share": "sum"}
_SEGMENT_DEFAULT = ("count", "sum", "mean", *_SHARES)


def _for_source(source, request, feature_set, *, mixed=False):
    if isinstance(request, Mapping):
        request = request.get(source.column, ())
    if isinstance(request, (list, tuple)) and not request:
        return ()
    if not mixed:
        return _aggregations(source, request, feature_set)
    valid = AGGREGATIONS + tuple(_SHARES)
    if source.current is not None:
        valid += CURRENT_AGGREGATIONS
    if isinstance(request, str):
        if request == "auto":
            return _SEGMENT_DEFAULT
        if request == "all":
            return valid
    names = _names(request)
    if not names or len(set(names)) != len(names) or set(names) - set(valid):
        raise ValueError("Invalid segment_aggregations or missing current comparison column")
    return tuple(names)


def _histories(frame, sources, context, keep_order):
    """Sort a long event stream once, regardless of the number of numeric fields."""
    layout = None
    for source in sources:
        if layout is None:
            history = source.build(frame, context, keep_order=keep_order or len(sources) > 1)
            if source.entity is not None and history._perm is not None:
                layout = replace(history, values=np.empty(0), current=None)
        else:
            values, current = _long_values(frame, source.column, source.current, context)
            history = replace(layout, values=values[layout._perm], current=current)
        yield source, history
        del history


def _segment_slice(history, index, scope, window):
    if scope == "global":
        start, end = history.bounds(window)
        return index.take(start, end), start
    matches = index.take(history.starts, history.ends)
    start, end = matches.bounds(window)
    # Share denominators cover all operations back to the Nth matching event,
    # including that event. Before N matches exist use the whole prefix.
    lo = history.starts.copy()
    enough = matches.lengths >= window
    lo[enough] = index.positions[start[enough]]
    return replace(matches, starts=start, ends=end), lo


def _segment_values(history, matched, lo, missing, names, batch_size):
    # Derive shares from the same numerators as their plain counterparts.
    required = tuple(dict.fromkeys(_SHARES.get(key, key) for key in names))
    ratios = {value: key for key, value in _SHARES.items() if key in names}
    total = replace(history, starts=lo)
    for key, x in aggregate_window(matched, None, required, row_batch_size=batch_size):
        if key == "sum":
            x[matched.starts == matched.ends] = 0.0
        if missing is not None:
            x[missing] = np.nan
        if key in names:
            yield key, x
        if key in ratios:
            _, denom = next(aggregate_window(total, None, (key,), row_batch_size=batch_size))
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                share = x / denom
            share[~np.isfinite(share)] = np.nan
            yield ratios[key], share


def _scopes(windows, mode):
    if mode in ("global", "both"):
        yield "global", windows
    else:
        yield "global", [w for w in windows if not isinstance(w, int)]
    if mode in ("segment", "both"):
        yield "segment", [w for w in windows if isinstance(w, int)]


def _stream(frame, sources, context, plans, rows, batch_size, limit, mixed):
    """Execute either the search grid or only the frozen output columns."""
    for source, history in _histories(frame, sources, context, mixed):
        plan = plans(source, history) if rows is not None else plans[source]
        for (_, window), names in plan.get(None, {}).items():
            start, end = history.bounds(window)
            median = None if rows is None else float(np.median(end[rows] - start[rows]))
            tick = perf_counter()
            for agg, values in _values(history, window, names, batch_size, (start, end)):
                yield Recipe(source, window, agg), values, median, perf_counter() - tick
                tick = perf_counter()
        keys = [rule for rule in plan if rule is not None]
        if not keys:
            continue
        for rule, index, missing in indices(frame, context, history, source, keys, limit, rows):
            original = rule if rule in plan else replace(rule, values=())
            for (scope, window), names in plan[original].items():
                matched, lo = _segment_slice(history, index, scope, window)
                median, rate = None, None
                if rows is not None:
                    lengths = matched.lengths[rows]
                    median = float(np.median(lengths))
                    rate = float(np.mean(lengths > 0))
                tick = perf_counter()
                for agg, values in _segment_values(
                    history, matched, lo, missing, names, batch_size
                ):
                    recipe = Recipe(source, window, agg, rule, scope, rate)
                    yield recipe, values, median, perf_counter() - tick
                    tick = perf_counter()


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
    rules=(),
    segment_aggregations="auto",
    segment_window="global",
    max_segments=5,
):
    def make_plan(source, history):
        widths = _windows(history, windows, rows)
        plan = {}
        plain = _for_source(source, aggregations, feature_set)
        if plain:
            plan[None] = {("global", w): plain for w in widths}
        if rules:
            grouped = _for_source(source, segment_aggregations, feature_set, mixed=True)
            if grouped:
                grid = {
                    (scope, w): grouped
                    for scope, active in _scopes(widths, segment_window)
                    for w in active
                }
                plan.update(dict.fromkeys(rules, grid))
        return plan

    seen = set()
    reserved = data.columns if reserved is None else reserved
    for recipe, values, median, elapsed in _stream(
        data, sources, context, make_plan, rows, batch_size, max_segments, bool(rules)
    ):
        if recipe.name in seen or recipe.name in reserved:
            raise ValueError(f"Generated column name collision: {recipe.name!r}")
        seen.add(recipe.name)
        if costs is not None:
            costs[recipe.name] = elapsed * 1000
        yield recipe, values[rows], median
    if not seen:
        raise ValueError("No compatible aggregation and window pairs or observed segment values")


def materialize(frame, recipes, batch_size, context=None):
    """Only materialize requested recipes, reusing each source once."""
    groups = {}
    for recipe in recipes:
        by_window = groups.setdefault(recipe.source, {}).setdefault(recipe.segment, {})
        key = recipe.segment_window, recipe.window
        by_window.setdefault(key, []).append(recipe.aggregation)
    plans = {}
    for source, plan in groups.items():
        needs_current = any(
            set(aggs).intersection(CURRENT_AGGREGATIONS)
            for by_window in plan.values()
            for aggs in by_window.values()
        )
        spec = source if needs_current else replace(source, current=None)
        plans[spec] = plan
    columns = {
        recipe.name: values
        for recipe, values, _, _ in _stream(
            frame,
            list(plans),
            context,
            plans,
            None,
            batch_size,
            None,
            any(r.segment is not None for r in recipes),
        )
    }
    return pd.DataFrame({r.name: columns[r.name] for r in recipes}, index=frame.index, copy=False)
