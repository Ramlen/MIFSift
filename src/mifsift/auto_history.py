"""Bounded training tails and strictly chronological AutoSelector replay."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack

import numpy as np
import pandas as pd

from .auto_generators import narrow
from .auto_schema import clean_values
from .history import _check_zone, time_ns
from .sampling import readonly_map

# Long automatic generators use at most this many preceding events. A final
# timestamp may also be shared with the first prediction, so keep it separately.
LOOKBACK = 20


def _carry(frame, keys, graph_days, counts):
    """Keep the last timestamp, a prefix for ties and any full graph horizon."""
    entity, time = keys
    if not len(frame):
        return frame.copy()
    ticks = time_ns(frame[time])
    last_group = ticks == ticks[-1]
    keep = last_group.copy()
    if counts:
        previous = frame.iloc[~last_group]
        keep[~last_group] = (
            previous.groupby(entity, sort=False, observed=True, dropna=False).cumcount(
                ascending=False
            )
            < LOOKBACK
        ).to_numpy()
    if graph_days:
        keep |= ticks >= int(ticks[-1]) - pd.Timedelta(days=graph_days).value
    return frame.iloc[np.flatnonzero(keep)].copy()


def _reverse_blocks(data, keys, size):
    """Scan immutable mapped keys without faulting their entire mappings into RSS."""
    with ExitStack() as stack:
        streams = {}
        for name in keys:
            series = data[name]
            if not isinstance(series.dtype, np.dtype):
                continue
            array = series.to_numpy(copy=False)
            if array.strides[0] != array.itemsize:
                continue
            source = readonly_map(array)
            if source is not None:
                path, offset = source
                file = stack.enter_context(open(path, "rb", buffering=0))
                streams[name] = file, offset, array.dtype
        for end in range(len(data), 0, -size):
            start = max(0, end - size)
            block = data.iloc[start:end].copy(deep=False)
            for name, (file, offset, dtype) in streams.items():
                file.seek(offset + start * dtype.itemsize)
                values = np.fromfile(file, dtype=dtype, count=end - start)
                if len(values) != end - start:
                    raise OSError("Short read from the mapped journal")
                block[name] = values
            yield block


def build_context(full, history_fields, keys, graph_days, counts, limit):
    """Recover the last observations of infrequent entities even outside the fit sample.

    Scan once in reverse blocks. Do not replay or accumulate the growing tail
    for every block. Only materialize selected rows and history columns.
    """
    if not history_fields:
        return None
    entity, time = keys
    data = narrow(full, history_fields)
    if not len(data):
        return data.copy()
    last, zone = time_ns(data[time].iloc[-1:], return_aware=True)
    horizon = int(last[0]) - pd.Timedelta(days=graph_days).value
    previous = last[0]
    saturated, taken, parts = set(), {}, []
    retained = 0
    size = min(262144, max(4096, limit))
    for block in _reverse_blocks(data, keys if counts else (time,), size):
        ticks, aware = time_ns(block[time], return_aware=True)
        _check_zone(zone, aware)
        if previous < ticks[-1] or (ticks[1:] < ticks[:-1]).any():
            raise ValueError("Sort events by time before fit")
        previous = ticks[0]
        keep = ticks >= horizon
        if counts:
            ids = block[entity].iloc[: ticks.searchsorted(last[0])]
            active = np.flatnonzero(~ids.isin(saturated).to_numpy())
            if len(active):
                ids = ids.iloc[active]
                if ids.isna().any():
                    raise ValueError("Missing entity identifiers are not allowed")
                codes, names = pd.factorize(ids, sort=False)
                remaining = np.fromiter(
                    (LOOKBACK - taken.get(name, 0) for name in names), dtype=np.int32
                )
                rank = ids.groupby(codes, sort=False).cumcount(ascending=False).to_numpy()
                keep[active[rank < remaining[codes]]] = True
                for name, left in zip(names, remaining - np.bincount(codes)):
                    if left <= 0:
                        taken.pop(name, None)
                        saturated.add(name)
                    else:
                        taken[name] = LOOKBACK - int(left)
        retained += int(keep.sum())
        if retained > limit:
            raise MemoryError(
                "Fitted history exceeds the automatic context limit. "
                "Partition independent entities or use manual methods"
            )
        if keep.any():
            parts.append(block.iloc[np.flatnonzero(keep)].copy())
    return pd.concat(parts[::-1]) if len(parts) > 1 else parts[0]


def _frames(model, X, size):
    if callable(X):
        source = X()
    elif isinstance(X, Iterator) or (
        isinstance(X, (tuple, list)) and len(X) and isinstance(X[0], pd.DataFrame)
    ):
        source = X
    else:
        source = (X,)
    for item in source:
        frame = model._input(item)
        if set(model._raw_ + model._history_fields_) - set(frame):
            raise ValueError("Missing required input columns")
        for start in range(0, len(frame), size):
            yield frame.iloc[start : start + size]


def _join(parts):
    return parts[0] if len(parts) == 1 else pd.concat(parts)


def _views(frame, time, size, max_group):
    """Slice an existing table without concatenating wide, disk-backed blocks."""
    start = 0
    while start < len(frame):
        end = min(start + size, len(frame))
        ticks = time_ns(frame[time].iloc[start : end + 1])
        if (ticks[1:] < ticks[:-1]).any():
            raise ValueError("Sort events by time before transform")
        if end < len(frame) and ticks[-1] == ticks[-2]:
            boundary = int(ticks.searchsorted(ticks[-1]))
            if not boundary:
                ticks = time_ns(frame[time].iloc[start : start + max_group + 1])
                if (ticks[1:] < ticks[:-1]).any():
                    raise ValueError("Sort events by time before transform")
                boundary = int(ticks.searchsorted(ticks[0], side="right"))
                if boundary > max_group:
                    raise MemoryError("Simultaneous events exceed the safe batch size")
            end = start + boundary
        yield frame.iloc[start:end]
        start = end


def _batches(model, X, size, max_group):
    """Wait for one look-ahead record before committing the last timestamp."""
    pieces = _frames(model, X, size)
    if not model._history_fields_:
        yield from pieces
        return
    time = model._keys_[1]
    if isinstance(X, pd.DataFrame):
        if set(model._raw_ + model._history_fields_) - set(X):
            raise ValueError("Missing required input columns")
        yield from _views(model._input(X), time, size, max_group)
        return
    previous = zone = None
    parts, count = [], 0
    for piece in pieces:
        ticks, aware = time_ns(piece[time], return_aware=True)
        _check_zone(zone, aware)
        if (previous is not None and ticks[0] < previous) or (ticks[1:] < ticks[:-1]).any():
            raise ValueError("Sort events by time before transform")
        if count >= size and previous < ticks[0]:
            yield _join(parts)
            parts, count = [], 0
        previous, zone = ticks[-1], aware
        parts.append(piece)
        count += len(piece)
        if count <= size:
            continue
        # A long simultaneous group can span many input shards. Wait until
        # it ends instead of repeatedly concatenating this growing prefix.
        if ticks[0] == previous and time_ns(parts[0][time].iloc[:1])[0] == previous:
            if count > max_group:
                raise MemoryError("Simultaneous events exceed the safe batch size")
            continue
        chunk = _join(parts)
        ticks = time_ns(chunk[time])
        while len(chunk) > size:
            end = int(ticks.searchsorted(ticks[size]))
            if not end:
                end = int(ticks.searchsorted(ticks[0], side="right"))
                if end > max_group:
                    raise MemoryError("Simultaneous events exceed the safe batch size")
                if end == len(chunk):
                    break
            yield chunk.iloc[:end]
            chunk, ticks = chunk.iloc[end:], ticks[end:]
        parts, count = [chunk], len(chunk)
    if parts:
        yield _join(parts)


def _split_first(batches, time, boundary):
    # At a tie with training, first score the peers without the final training
    # timestamp. Only later batches may observe both parts of that timestamp.
    first = True
    for batch in batches:
        if first and boundary is not None:
            ticks = time_ns(batch[time])
            if ticks[0] == boundary:
                end = int(ticks.searchsorted(boundary, side="right"))
                if end < len(batch):
                    yield batch.iloc[:end]
                    batch = batch.iloc[end:]
        first = False
        yield batch


def _initial(model, context, first, zone, limit):
    time = model._keys_[1]
    fields = model._history_fields_
    pending = None
    if context is None:
        history = model._context_
        if history is None or not len(history):
            return None, None
        last = time_ns(history[time].iloc[-1:])[0]
        if last < first:
            context = history
        elif last == first:
            early = time_ns(history[time]) < first
            context = history.iloc[early]
            pending = history.iloc[~early]
            _check_zone(zone, time_ns(pending[time], return_aware=True)[1])
    if context is None:
        return None, pending
    if set(fields) - set(context):
        raise ValueError("Missing columns in context")
    if len(context) > limit:
        context = build_context(
            context, fields, model._keys_, model._graph_days_, model._counts_, limit
        )
    if not len(context):
        return None, pending
    prior, aware = time_ns(context[time], return_aware=True)
    _check_zone(zone, aware)
    if (prior[1:] < prior[:-1]).any() or prior[-1] >= first:
        raise ValueError("context must be sorted and strictly earlier than X")
    return clean_values(narrow(context, fields), model.schema_["values"]), pending


def _history_rows(model, frame):
    return clean_values(narrow(frame, model._history_fields_), model.schema_["values"])


def _graph_budget(model, past, pending, ticks, limit):
    """Do not silently evict other entities from a cross-entity horizon."""
    if not model._graph_days_:
        return
    previous = [f for f in (past, pending) if f is not None]
    n = sum(map(len, previous))
    if n + len(ticks) <= limit:
        return
    time = model._keys_[1]
    all_ticks = np.concatenate([*(time_ns(f[time]) for f in previous), ticks])
    duration = pd.Timedelta(days=model._graph_days_).value
    lower = np.maximum(ticks, np.iinfo(np.int64).min + duration) - duration
    starts = np.searchsorted(all_ticks, lower)
    if np.any(n + np.arange(1, len(ticks) + 1) - starts > limit):
        raise MemoryError(
            "Graph features require the full active time window within the context limit"
        )


def replay(model, X, context, batch_size, memory, checkpoint, resume):
    """Stream complete groups. A durable cursor advances immediately before yield."""
    from .auto_checkpoint import Checkpoint

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(resume) is not bool or (resume and (checkpoint is None or context is not None)):
        raise ValueError("resume=True requires a checkpoint and no explicit context")
    if checkpoint is not None and not hasattr(model, "_checkpoint_id_"):
        raise ValueError("Refit AutoSelector before using checkpoints")
    fields = model._history_fields_
    time = model._keys_[1]
    size = min(batch_size, max(1, memory // 8192))
    limit = min(model._context_limit_, max(1024, memory // (2200 if model._graph_days_ else 700)))
    max_group = max(size, memory // 4096)
    boundary = None
    if fields and context is None and model._context_ is not None and len(model._context_):
        boundary = time_ns(model._context_[time].iloc[-1:])[0]
    disk = None
    if checkpoint is not None:
        disk = Checkpoint(model, checkpoint, resume, LOOKBACK)
    try:
        started = bool(disk and disk.status["rows"])
        if started:
            boundary = None
        past = pending = None
        batches = _batches(model, X, size, max_group)
        for frame in _split_first(batches, time, boundary):
            seed = tick = zone = None
            if fields:
                ticks, zone = time_ns(frame[time], return_aware=True)
                first, tick = int(ticks[0]), int(ticks[-1])
                if not started:
                    past, pending = _initial(model, context, first, zone, limit)
                elif disk is not None:
                    if first <= disk.status["last_time_ns"]:
                        raise ValueError("Resume strictly after the last completed timestamp")
                    past = disk.fetch(frame, first, zone, limit)
                if disk is not None and not started:
                    seed = past
                _graph_budget(model, past, pending, ticks, limit)
            result = model._chunk(frame, past)
            update = None
            if fields:
                update = _history_rows(model, frame)
                if pending is not None:
                    update = pd.concat([_history_rows(model, pending), update], ignore_index=True)
                    pending = None
                if disk is None:
                    # Spill before repeatedly rebuilding a large, mostly
                    # inactive table. Checkpoints always start directly on disk.
                    if (len(past) if past is not None else 0) + len(update) > min(limit, 131072):
                        disk = Checkpoint(model, None, False, LOOKBACK)
                        seed = past
                    else:
                        if past is not None:
                            update = pd.concat([past, update], ignore_index=True)
                        past = _carry(update, model._keys_, model._graph_days_, model._counts_)
            if disk is not None:
                disk.commit(update, len(frame), tick, zone, seed=seed)
                past = seed = None
            started = True
            yield result
        if disk is not None:
            disk.commit(None, 0, disk.status["last_time_ns"], disk.zone, finished=True)
    finally:
        if disk is not None:
            disk.close()
