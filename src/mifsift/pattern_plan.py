"""Frozen definitions shared by pattern discovery and prediction."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import islice, zip_longest
from urllib.parse import quote

import numpy as np
import pandas as pd

from .history import _long_values, build_history
from .pattern_events import Matcher, encode, propose
from .sequence_features import aggregate_window


@dataclass(frozen=True)
class Feature:
    source: str
    aggregation: str
    window: int | str | None
    offset: int | str = 0
    pattern: tuple = ()

    @property
    def name(self):
        window = self.window if self.window is not None else "all"
        prefix = quote(self.source, safe="")
        if self.pattern:
            tokens = ">".join(
                quote(v, safe="") if isinstance(v, str) else "#" + quote(str(v), safe="")
                for v in self.pattern
            )
            return f"pattern__{prefix}__{tokens}__{self.aggregation}__{window}"
        return f"interval__{prefix}__{self.aggregation}__{window}__{self.offset}"

    def describe(self):
        if self.pattern:
            signature = " → ".join(map(str, self.pattern))
            span = "all past events" if self.window is None else f"last {self.window}"
            if isinstance(self.window, int):
                span += " events"
            label = f"{signature} · {self.aggregation}"
            description = f"{self.source} · {label} · {span}"
        else:
            right = "t" if not self.offset else f"t−{self.offset}"
            left = "start" if self.window is None else f"t−{self.window}"
            unit = " events" if isinstance(self.window, int) else ""
            label = f"{self.aggregation} [{left}, {right}){unit}"
            description = f"{self.source} · {label}"
        return dict(
            feature=self.name,
            source=self.source,
            aggregation=self.aggregation,
            kind="pattern" if self.pattern else "interval",
            window=self.window,
            offset=self.offset,
            pattern=self.pattern,
            description=description,
            distill=label,
        )


def layout(frame, entity, time, context=None):
    """Reuse the event sort and the strict past boundaries for every input."""
    placeholder = object()

    def columns(data):
        if data is None:
            return None
        if (
            not isinstance(data, pd.DataFrame)
            or not data.columns.is_unique
            or entity not in data
            or time not in data
        ):
            raise ValueError("Expected a DataFrame with unique columns including entity and time")
        view = data[[entity, time]].copy(deep=False)
        view[placeholder] = np.int8(0)
        return view

    hist = build_history(
        columns(frame),
        placeholder,
        entity=entity,
        time=time,
        context=columns(context),
        keep_order=True,
    )
    return replace(hist, values=np.broadcast_to(0.0, hist.values.shape))


def _round_robin(lists):
    return (v for parts in zip_longest(*lists) for v in parts if v is not None)


def _intervals(source, windows, names, budget, rng):
    # Cover both recent and displaced intervals even if the full grid is too
    # large. Sample pairs rather than always truncating the longest lags.
    groups = []
    for kind in (int, str):
        grid = [w for w in windows if isinstance(w, kind)]
        pairs = [(outer, inner) for i, outer in enumerate(grid) for inner in (0, *grid[:i])]
        if pairs:
            groups.append(pairs)
    if None in windows:
        groups.append([(None, 0)])
    pairs = list(_round_robin(groups))
    if len(pairs) * len(names) > budget:
        rng.shuffle(pairs)
    return list(
        islice(
            (Feature(source, name, outer, inner) for outer, inner in pairs for name in names),
            budget,
        )
    )


def _combinations(candidates, widths):
    # Interleave breadth across tokens with additional horizons for the best.
    for depth in range(len(candidates) + len(widths) - 1):
        for j in range(max(0, depth - len(candidates) + 1), min(depth + 1, len(widths))):
            yield candidates[depth - j], widths[j]


def _patterns(source, frame, history, y, anchors, windows, names, rules, length, budget, rng):
    codes, levels = encode(frame, source, None, history._perm)
    proposals = []
    for size in range(2, length + 1):
        valid = [w for w in windows if not isinstance(w, int) or w >= size]
        if not valid or (rules.span is not None and rules.span < size):
            continue
        seeds = propose(history, codes, anchors, y, size, rules, valid, budget, rng)
        if seeds:
            proposals.append(_combinations(seeds, valid))
    result = []
    for tokens, window in _round_robin(proposals):
        pattern = tuple(levels[i] for i in tokens)
        for name in names:
            result.append(Feature(source, name, window, pattern=pattern))
            if len(result) == budget:
                return result
    return result


def plan(
    frame,
    history,
    y,
    events,
    values,
    windows,
    aggregations,
    features,
    rules,
    length,
    budget,
    seed,
    score_rows,
):
    rng = np.random.default_rng(seed)
    requests = []
    if events:
        # Keep rare targets in the pilot even when uniform sampling would miss them.
        samples = []
        for k in (0, 1):
            rows = np.flatnonzero(y == k)
            samples.append(rng.choice(rows, 2048, replace=False) if len(rows) > 2048 else rows)
        anchors = np.concatenate(samples)
        for name in events:
            requests.append(
                _patterns(
                    name,
                    frame,
                    history,
                    y[anchors],
                    score_rows[anchors],
                    windows,
                    features,
                    rules,
                    length,
                    budget,
                    rng,
                )
            )
    for name in values:
        requests.append(_intervals(name, windows, aggregations, budget, rng))
    return list(islice(_round_robin(requests), budget))


def _categorical(frame, context, history, source, groups, matcher):
    codes, levels = encode(frame, source, context, history._perm)
    for pattern, windows in groups.items():
        keys = levels.get_indexer(np.asarray(pattern, dtype=object))
        occurrences = (
            (np.empty(0, dtype=np.intp),) * 2
            if (keys < 0).any()
            else matcher.occurrences(codes, keys)
        )
        for (window, _), recipes in windows.items():
            for name, values, hit in matcher.features(occurrences, window, recipes):
                yield recipes[name], values, hit, len(levels)


def materialize(frame, context, history, recipes, rules, batch):
    groups = {}
    for feature in recipes:
        by_pattern = groups.setdefault((feature.source, bool(feature.pattern)), {})
        windows = by_pattern.setdefault(feature.pattern, {})
        windows.setdefault((feature.window, feature.offset), {})[feature.aggregation] = feature
    matcher = None
    for (source, is_event), channels in groups.items():
        if source not in frame or (context is not None and source not in context):
            raise ValueError(f"Missing history source {source!r}")
        if is_event:
            if matcher is None:
                matcher = Matcher(history, rules)
            yield from _categorical(frame, context, history, source, channels, matcher)
        else:
            raw, _ = _long_values(frame, source, None, context)
            numeric = replace(history, values=raw[history._perm])
            del raw
            for (window, offset), columns in channels[()].items():
                lo, hi = numeric.bounds(window)
                if offset:
                    hi = numeric.bounds(offset)[0]
                view = replace(numeric, starts=lo, ends=hi)
                for name, values in aggregate_window(view, None, columns, row_batch_size=batch):
                    yield columns[name], values, None, 0
