"""Plan chronological windows before gathering any wide training table."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .auto_schema import periods, roles
from .history import time_ns
from .sampling import take_rows, take_vector
from .sequence_labels import _release


@dataclass
class Sample:
    frame: pd.DataFrame
    schema: dict
    rows: np.ndarray
    a: int
    b: int
    cutoff: int
    positions: np.ndarray
    boundary: int
    strategy: str
    weights: np.ndarray | None = None
    recent_start: int = 0
    gaps: int = 0


def _blocks(low, high, count, seed=42, strata=16):
    """Circular contiguous subsample in each chronological stratum."""
    if high - low <= count:
        return np.arange(low, high)
    if not count:
        return np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(seed)
    k = min(count, strata)
    bounds = np.linspace(low, high, k + 1, dtype=np.int64)
    quotas = count // k + (np.arange(k) < count % k)
    if np.any(quotas > np.diff(bounds)):
        quotas = np.diff((bounds - low) * count // (high - low))
    pieces = []
    for size, a, b in zip(quotas, bounds, bounds[1:]):
        pieces.append(a + np.sort((rng.integers(b - a) + np.arange(size)) % (b - a)))
    return np.concatenate(pieces)


def _rare(y, n, cap):
    # The pilot is wholly inside discovery even for the longest possible lookback.
    # In particular, a missing class in audit never changes this decision.
    pilot = y[: min(2_000_000, n // 4)]
    if y.dtype.kind in "biuf":
        levels, counts = np.unique(pilot, return_counts=True)
    else:
        # Object and string event labels deserve the same rare-class budget.
        # Only the early pilot can influence the sampling strategy.
        if pd.isna(pilot).any():
            return None
        frequencies = pd.Series(pilot, copy=False).value_counts(sort=False)
        levels, counts = frequencies.index.to_numpy(), frequencies.to_numpy()
    if (
        len(levels) > 2
        or not len(counts)
        or (len(levels) == 2 and counts.min() * cap >= 48 * len(pilot))
    ):
        return None
    majority = levels[np.argmax(counts)]
    rate = (len(pilot) - max(counts) + 1) / (len(pilot) + 1)
    length = min(n, max(cap, int(120 / rate)))
    return majority, length


def _case_control(y, start, end, limit, majority, seed):
    """Sample within class. Return pooled inverse sampling fractions for weighted AP."""
    hits = []
    total = 0
    rng = np.random.default_rng(seed)
    # Bounded reservoir via independent uniform priorities for non-majority examples.
    for j in range(start, end, 262144):
        minority = np.flatnonzero(y[j : min(j + 262144, end)] != majority) + j
        total += len(minority)
        if len(minority):
            hits.append((minority, rng.random(len(minority))))
            if len(hits) > 1 or len(minority) > limit // 2:
                pos, keys = (np.concatenate(v) for v in zip(*hits))
                idx = np.argpartition(keys, min(len(keys) - 1, limit // 2))[: limit // 2]
                hits = [(pos[idx], keys[idx])]
    pos = hits[0][0] if hits else np.empty(0, dtype=int)
    other = _blocks(start, end, limit, seed, strata=32)
    other = other[y[other] == majority]
    if len(other) > limit - len(pos):
        other = np.sort(rng.choice(other, limit - len(pos), replace=False))
    if total < end - start and not len(other):
        raise ValueError("No majority examples in the time sample. Supply a shorter period")
    rows = np.sort(np.r_[pos, other])
    weights = np.where(
        y[rows] == majority, (end - start - total) / max(1, len(other)), total / max(1, len(pos))
    )
    return rows, weights


def _table(df, y, shape, cap):
    n = len(df)
    a, b = 11 * cap // 20, 4 * cap // 5
    rare = _rare(y, n, cap)
    if rare is not None:
        majority, length = rare
        starts = [n - length, n - length + 11 * length // 20, n - length + 4 * length // 5, n]
        samples = [
            _case_control(y, lo, hi, size, majority, 42 + i)
            for i, (lo, hi, size) in enumerate(zip(starts, starts[1:], (a, b - a, cap - b)))
        ]
        positions, weights = (np.concatenate(items) for items in zip(*samples))
        a = len(samples[0][0])
        b = a + len(samples[1][0])
        return Sample(
            take_rows(df, positions, df.columns),
            shape,
            np.arange(len(positions)),
            a,
            b,
            a,
            positions,
            starts[1],
            "case_control",
            weights,
        )
    # On moderate inputs retain the established recent fit. Earlier periods
    # supply independent challengers instead of diluting the training distribution.
    if n <= 4 * cap:
        return Sample(
            df.iloc[-cap:],
            shape,
            np.arange(cap),
            a,
            b,
            a,
            np.arange(n - cap, n),
            n - cap + a,
            "recent_anchor",
        )
    # Keep both validation periods at natural prevalence and in original order.
    older = a // 4
    first = n - cap + older
    positions = np.r_[_blocks(0, first, older), np.arange(first, n)]
    return Sample(
        take_rows(df, positions, df.columns),
        shape,
        np.arange(cap),
        a,
        b,
        a,
        positions,
        n - cap + a,
        "time_blocks",
        recent_start=older,
    )


def _released(df, shape, start, end, as_of):
    time = shape["time"]
    available = shape["label_available_at"]
    times, zone = time_ns(df[time].iloc[start:end], return_aware=True)
    if len(times) > 1 and (times[1:] < times[:-1]).any():
        raise ValueError("Sort events by time before fit")
    if available is None:
        return times, np.ones(end - start, dtype=bool)
    release = _release(times, zone, df[available].iloc[start:end], None)
    eligible = release != pd.NaT.value
    if as_of is not None:
        eligible &= release < as_of
    return times, eligible


def _window(df, shape, end, need, cap, as_of):
    """Find the latest mature examples, preserving whole timestamp groups."""
    found = []
    count = 0
    while end and count < need:
        start = max(0, end - max(65536, cap))
        ticks, mask = _released(df, shape, start, end, as_of)
        valid = np.flatnonzero(mask)
        if len(valid) >= need - count:
            cut = ticks[valid[-(need - count)]]
            j = int(ticks.searchsorted(cut))
            valid = valid[valid >= j]
            found.append(start + valid)
            count += len(valid)
            # Include eligible members of this tie even across a read boundary.
            while j == 0 and start:
                end = start
                start = max(0, end - max(65536, cap))
                ticks, mask = _released(df, shape, start, end, as_of)
                if ticks[-1] > cut:
                    raise ValueError("Sort events by time before fit")
                if ticks[-1] != cut:
                    break
                j = int(ticks.searchsorted(cut))
                valid = j + np.flatnonzero(mask[j:])
                count += len(valid)
                if count > 2 * cap:
                    raise MemoryError("A single time group exceeds the working budget")
                found.append(start + valid)
            break
        if len(valid):
            found.append(start + valid)
            count += len(valid)
        end = start
    if not found:
        raise ValueError("Insufficient released labels before tuning or audit")
    result = np.concatenate(found[::-1])
    if len(result) > 2 * cap:
        raise MemoryError("A single time group exceeds the working budget")
    return result


def _journal(df, shape, cap, memory, y):
    # Split on the event clock before shrinking the working set. Excluded rows
    # remain visible for history, including rows with unknown or delayed labels.
    from .auto_history import build_context

    time = shape["time"]
    entity = shape["entity"]
    end = len(df)
    slices = []
    boundaries = []
    as_of = None
    for size in (cap // 5, cap // 4, 11 * cap // 20):
        block = _window(df, shape, end, size, cap, as_of)
        # Widen discovery only on its own released outcomes. Never move an
        # audit boundary after looking at holdout classes.
        if len(slices) == 2:
            max_search = min(end, cap * 8, memory // (5000 + 32 * len(df.columns)))
            while len(block) < max_search:
                counts = pd.Series(take_vector(y, block)).value_counts()
                if len(counts) > 1 and counts.min() >= 12:
                    break
                wider = _window(df, shape, end, min(len(block) * 2, max_search), max_search, as_of)
                if len(wider) <= len(block):
                    break
                block = wider
        end = int(block[0])
        # A partially released timestamp must still have a single fold.
        while end:
            start = max(0, end - 65536)
            ticks = time_ns(df[time].iloc[start : end + 1])
            left = int(ticks.searchsorted(ticks[-1]))
            end = start + left
            if left:
                break
        as_of = int(time_ns(df[time].iloc[end : end + 1])[0])
        boundaries.append(end)
        slices.append(block)
    train, tune, audit = slices[::-1]
    sampled = np.concatenate([train, tune, audit])
    # Keep intervening operations wherever possible. Across long gaps recover
    # per-entity counts and complete graph lookback from their original positions.
    width = 600 + sum(max(8, getattr(t, "itemsize", 8)) for t in df.dtypes)
    limit = max(cap, memory // (width + 900))
    if entity is not None:
        data = pd.DataFrame({c: df[c].array for c in [entity, time]}, copy=False)
    intervals = []
    for low, part in zip(boundaries[::-1], (train, tune, audit)):
        high = int(part[-1]) + 1
        if high - low > limit:
            raise MemoryError("Sparse label history exceeds the training budget. Narrow the period")
        if intervals and low - intervals[-1][1] <= cap // 4:
            intervals[-1] = (intervals[-1][0], high)
        else:
            intervals.append((low, high))
    chunks = []
    for low, high in intervals:
        if low and entity is not None:
            prior = build_context(
                data.iloc[:low],
                [entity, time],
                (entity, time),
                7 if shape["links"] else 0,
                True,
                limit,
            )
            chunks.append(prior.index.to_numpy())
        chunks.append(np.arange(low, high))
    positions = np.unique(np.concatenate(chunks))
    if len(positions) > limit:
        raise MemoryError("Complete warm-up exceeds the training budget. Narrow the event schema")
    frame = take_rows(df, positions, df.columns)
    rows = positions.searchsorted(sampled)
    a, b = len(train), len(train) + len(tune)
    return Sample(
        frame,
        shape,
        rows,
        a,
        b,
        int(positions.searchsorted(boundaries[1])),
        positions,
        boundaries[1],
        "mature_windows",
        gaps=int(sampled[-1] - sampled[0] + 1 - len(sampled)),
    )


def plan(df, y, schema, memory, effort, split=None, *, positive_label=None):
    if memory < 12 * 3200:
        raise MemoryError("Automatic working set too wide. Narrow schema['features']")
    n = len(df)
    cap = min(96000, memory // 3200)
    if split is not None:
        from .asof import AsOfSplit
        from .data import _names

        if not isinstance(split, AsOfSplit):
            raise ValueError("Use as_of_split for an explicit AutoSelector split")
        split._check(df)
        schema = dict(schema or {})
        for field, key in (("time", split.date_key), ("label_available_at", split.label_key)):
            if schema.get(field, key) != key:
                raise ValueError("Use the same time and label availability as AsOfSplit")
            if key is not None:
                schema[field] = key
        extras = set(split.metadata) - {split.date_key, split.label_key, schema.get("entity")}
        schema["ignore"] = list(
            dict.fromkeys(_names(schema.get("ignore")) + [c for c in df if c in extras])
        )
    shape = roles(df.iloc[:cap], schema)
    arrays = shape["sequences"] + shape["symbols"]
    cost = 3200 + min(7, len(arrays)) * 1100 + 24 * min(40, len(shape["features"]))
    cost += sum(80 if t.kind == "O" else max(8, t.itemsize) for t in df.dtypes)
    cap = min(cap, memory // cost)
    if cap < 12:
        raise MemoryError("Automatic working set too wide. Narrow schema['features']")
    if split is not None:
        if n > cap:
            raise MemoryError(
                "Explicit split exceeds the bounded working window. Supply a smaller window."
            )
        if shape["label_available_at"] != split.label_key:
            raise ValueError("Specify the label_available_at column in as_of_split")
        if shape["entity"] is not None and not split.visible.all():
            raise ValueError("Use TemporalFeatures to handle late events")
        a, b = len(split[0]), len(split[0]) + len(split[1])
        cutoff = int(split[1][0])
        rows = np.concatenate(split.parts)
        if a < 2:
            raise ValueError("Insufficient mature training rows")
        sample = Sample(
            df, shape, rows, a, b, cutoff, np.arange(n), cutoff, "full", gaps=n - len(rows)
        )
    elif n <= cap:
        rows, a, b, cutoff = periods(df, shape)
        sample = Sample(df, shape, rows, a, b, cutoff, np.arange(n), cutoff, "full")
    elif shape["time"] is not None:
        sample = _journal(df, shape, cap, memory, y)
    else:
        if effort == "light" and n > 4 * cap:
            cap = min(64000, cap)
        sample = _table(df, y, shape, cap)
    target = take_vector(y, sample.positions[sample.rows])
    if pd.isna(target).any():
        raise ValueError("Missing target for rows with available labels")
    classes = pd.Index(pd.unique(target[: sample.a])).sort_values()
    if not 2 <= len(classes) <= 128:
        raise ValueError(
            "Discovery period must contain 2..128 classes. Supply more training examples"
        )
    if positive_label is not None:
        if (
            len(classes) != 2
            or not pd.api.types.is_scalar(positive_label)
            or pd.isna(positive_label)
            or positive_label not in classes
        ):
            raise ValueError("positive_label must be a known label of a binary discovery target")
        if classes[0] == positive_label:
            classes = classes[::-1]
    return sample, classes.get_indexer(target).astype(np.int32), classes
