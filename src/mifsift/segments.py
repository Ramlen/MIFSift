"""Learn bounded category vocabularies and match aligned event fields."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import chain
from urllib.parse import quote

import numpy as np
import pandas as pd

from .history import _cells, _column
from .segment_index import segment_index


@dataclass(frozen=True)
class Segment:
    by: tuple[str, ...]
    mode: str
    values: tuple = ()
    current: tuple[str, ...] = ()

    @property
    def name(self):
        if self.current:
            return "same_" + "&".join(quote(k, safe="") for k in self.by)
        pairs = []
        for field, value in zip(self.by, self.values):
            # Keep numeric IDs distinct from strings with the same spelling.
            token = quote(str(value), safe="")
            if not isinstance(value, str):
                token = "#" + token
            pairs.append(f"{quote(field, safe='')}={token}")
        return "by_" + "&".join(pairs)

    def describe(self):
        return dict(
            segment_by=self.by[0] if len(self.by) == 1 else self.by,
            segment_value=None
            if self.current
            else (self.values[0] if len(self.by) == 1 else self.values),
            segment_mode=self.mode,
        )


def segment_columns(rules):
    return tuple(dict.fromkeys(c for rule in rules for c in (*rule.by, *rule.current)))


def _key(value):
    names = (value,) if isinstance(value, str) else value
    if (
        not isinstance(names, tuple)
        or not names
        or not all(isinstance(s, str) and s for s in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("A segment key must be a column name or tuple of distinct names")
    return names


def _requests(spec):
    if spec is None:
        return
    if isinstance(spec, Mapping):
        yield from spec.items()
        return
    if isinstance(spec, str):
        spec = [spec]
    if not isinstance(spec, (tuple, list)):
        raise ValueError("Use a column, list of keys or mapping for segments and same_as_current")
    for item in spec:
        yield item, None


def _value(value):
    if isinstance(value, np.generic):
        value = value.item()
    if not isinstance(value, (str, int, float)) or (
        isinstance(value, float) and not np.isfinite(value)
    ):
        raise ValueError("Segment values must be nonmissing strings or finite numeric labels")
    return value


def parse_segments(p, sources):
    """Distinguish a request for automatic discovery from a frozen recipe."""
    if p.segment_window not in ("global", "segment", "both"):
        raise ValueError("segment_window must be global, segment or both")
    if type(p.max_segments) is not int or p.max_segments < 1:
        raise ValueError("max_segments must be a positive integer")
    if p.feature_set not in ("interpretable", "all"):
        raise ValueError("feature_set must be interpretable or all")
    names = {s.column for s in sources}
    for spec in (p.aggregations, p.segment_aggregations):
        if isinstance(spec, Mapping) and set(spec) - names:
            raise ValueError("Aggregation mapping keys must be sequence columns")
    rules = []
    for field, values in _requests(p.segments):
        key = _key(field)
        if values is None or (isinstance(values, str) and values == "auto"):
            rules.append(Segment(key, "auto"))
            continue
        if not isinstance(values, (tuple, list)) or not values:
            raise ValueError("Use 'auto' or a nonempty list of segment values per key")
        for value in values:
            parts = (value,) if len(key) == 1 else value
            if not isinstance(parts, tuple) or len(parts) != len(key):
                raise ValueError("Supply a tuple of values for every composite segment key")
            rules.append(Segment(key, "fixed", tuple(map(_value, parts))))
    for field, current in _requests(p.same_as_current):
        key = _key(field)
        if p.entity is None and current is None:
            raise ValueError("For arrays map same_as_current to scalar current columns")
        now = key if current is None else _key(current)
        if len(key) != len(now):
            raise ValueError("same_as_current must have matching key lengths")
        rules.append(Segment(key, "current", current=now))
    if len(set(rules)) != len(rules) or len({r.by for r in rules if r.current}) != sum(
        bool(r.current) for r in rules
    ):
        raise ValueError("Duplicate segment rule")
    if not rules and (
        p.segments is not None
        or p.same_as_current is not None
        or p.segment_aggregations != "auto"
        or p.segment_window != "global"
    ):
        raise ValueError("Specify segments or same_as_current for segment options")
    for col in segment_columns(rules):
        if col not in p.data or col in (p.entity, p.time):
            raise ValueError(f"Unknown or reserved segment column {col!r}")
    if p.entity is None:
        aligned = {col for r in rules for col in r.by}
        if aligned.intersection(c for r in rules for c in r.current):
            raise ValueError("Array segment keys require separate scalar current columns")
    return tuple(rules)


def _aligned(frame, context, history, source, name):
    col = _column(frame, name)
    if source.entity is not None:
        a = col.to_numpy(dtype=object)
        if context is not None:
            a = np.concatenate((_column(context, name).to_numpy(dtype=object), a))
        return a[history._perm]
    result = np.empty(len(history.values), dtype=object)
    for start in range(0, len(col), 32_768):
        stop = min(start + 32_768, len(col))
        cells = list(_cells(col.iloc[start:stop], source.order == "newest_first", name))
        offsets = history.offsets[start : stop + 1]
        if not np.array_equal(np.diff(offsets), [len(c) for c in cells]):
            raise ValueError(f"Align segment array {name!r} with {source.column!r} in each row")
        result[offsets[0] : offsets[-1]] = np.fromiter(
            chain.from_iterable(cells), dtype=object, count=int(offsets[-1] - offsets[0])
        )
    return result


def _encode(columns):
    """Factorize jointly without constructing a Cartesian table or per-row tuples."""
    codes = None
    for values in columns:
        try:
            digit, levels = pd.factorize(values, sort=False)
        except (ValueError, TypeError) as exc:
            raise ValueError("Each segment field must contain scalar categories") from exc
        if codes is None:
            codes = digit
            continue
        missing = (codes < 0) | (digit < 0)
        # Each step recompresses to at most the number of observed rows.
        combined = codes.astype(np.int64, copy=False) * max(len(levels), 1) + digit
        combined[missing] = -1
        codes, _ = pd.factorize(combined, sort=False)
        codes[missing] = -1
    return codes


def _popular(codes, history, limit, rows):
    """Count each event visible in discovery once, even for overlapping windows."""
    if history._perm is not None:
        # Long histories are prefixes from a common start for each entity.
        # Mark their union. The last timestamp of each stream is not yet history.
        last = np.zeros(len(codes) + 1, dtype=np.intp)
        if len(rows) == len(history.starts):
            np.maximum.at(last, history.starts, history.ends)
        else:
            np.maximum.at(last, history.starts[rows], history.ends[rows])
        observed = np.maximum.accumulate(last[:-1]) > np.arange(len(codes))
        indices = np.flatnonzero(observed & (codes >= 0))
        del last, observed
    else:
        indices = np.flatnonzero(codes >= 0)
    if not len(indices):
        return []
    freq = np.bincount(codes[indices])
    # Stable ties use first occurrence in the aligned discovery stream.
    if len(freq) > limit:
        cutoff = np.partition(freq, len(freq) - limit)[-limit]
        above = np.flatnonzero(freq > cutoff)
        tied = np.flatnonzero(freq == cutoff)[: limit - len(above)]
        popular = np.concatenate((above, tied))
    else:
        popular = np.arange(len(freq))
    popular = popular[np.argsort(-freq[popular], kind="stable")]
    popular = popular[freq[popular] > 0]
    first = np.full(len(freq), len(codes), dtype=np.intp)
    np.minimum.at(first, codes[indices], indices)
    return first[popular]


def indices(frame, context, history, source, rules, limit, rows):
    """Yield one reusable index at a time. Never learn categories at transform."""
    groups = {}
    for rule in rules:
        groups.setdefault(rule.by, []).append(rule)
    for by, group in groups.items():
        fixed = [r for r in group if r.values]
        auto = next((r for r in group if not r.values and not r.current), None)
        current = next((r for r in group if r.current), None)
        reuse = current and source.entity is not None and current.current == by
        columns = []
        for j, field in enumerate(by):
            values = _aligned(frame, context, history, source, field)
            parts = [values]
            if fixed:
                parts.append(np.array([r.values[j] for r in fixed], dtype=object))
            if current and not reuse:
                parts.append(_column(frame, current.current[j]).to_numpy(dtype=object))
            columns.append(np.concatenate(parts) if len(parts) > 1 else values)
        n = len(history.values)
        codes = _encode(columns)
        past = codes[:n]
        requests = [(rule, codes[n + i]) for i, rule in enumerate(fixed)]
        if auto:
            for i in _popular(past, history, limit, rows):
                label = tuple(_value(col[i]) for col in columns)
                requests.append((replace(auto, values=label), past[i]))
        if current:
            if reuse:
                # The current event appears in the shared sorted stream but
                # lies outside its own history. Reuse its key without recoding.
                ordered = np.empty_like(past)
                ordered[history._perm] = past
                wanted = ordered[n - len(frame) :]
            else:
                wanted = codes[n + len(fixed) :]
            requests.append((current, wanted))
        del columns, parts, values
        for rule, wanted in requests:
            missing = wanted < 0 if rule.current else None
            yield rule, segment_index(history, past, wanted), missing
