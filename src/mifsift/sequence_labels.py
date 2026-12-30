"""Event-time folds and explicitly opt-in conditioning on available past labels."""

from __future__ import annotations

from itertools import chain

import numpy as np
import pandas as pd

from .data import _indices
from .history import _cells, time_ns
from .temporal import ForwardCV

_NAT = pd.NaT.value


def _release(events, aware, available, delay):
    if available is not None:
        dates, zone = time_ns(available, allow_nat=True, return_aware=True)
        if zone is not None and zone != aware:
            raise ValueError("Inconsistent timezones for label_available_at")
        if np.any((dates != _NAT) & (dates < events)):
            raise ValueError("label_available_at must not precede the event")
        return dates
    if delay is None:
        return None
    if isinstance(delay, (int, float, np.number)):
        raise ValueError("Use a duration such as '0s' or '1d' for label_delay")
    try:
        if isinstance(delay, str) and delay.endswith(("d", "w")):
            delay = delay[:-1] + delay[-1].upper()
        ns = pd.Timedelta(delay).value
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid label_delay") from exc
    if ns < 0 or np.any(events > np.iinfo(np.int64).max - ns):
        raise ValueError("Negative or overflowing label_delay")
    return events + ns


def _long_lags(groups, events, released, y, lags):
    """Last k known labels in event order, even when labels arrive out of order."""
    ids = pd.factorize(groups)[0]
    if np.any(ids < 0):
        raise ValueError("Missing entity")
    known = np.flatnonzero(released != _NAT)
    result = np.full((len(y), lags), np.nan)
    if not len(known):
        return result
    # Stable ties put prediction requests BEFORE releases at the same instant.
    timeline = np.lexsort((np.r_[events, released[known]], np.r_[ids, ids[known]]))
    is_label = timeline >= len(y)
    positions = np.empty(len(y), dtype=np.int64)
    positions[timeline[~is_label]] = is_label.cumsum()[~is_label] - 1
    sequence = np.lexsort((events, ids))
    rank = np.empty_like(sequence)
    rank[sequence] = np.arange(len(sequence))
    incoming = rank[known[timeline[is_label] - len(y)]]
    # At each insertion keep the larger rank and pass the smaller one down
    # one level. Ranks of earlier entities are always smaller and filtered out.
    for j in range(lags):
        best = np.maximum.accumulate(incoming)
        chosen = best[positions]
        rows = sequence[chosen]
        valid = (positions >= 0) & (chosen >= 0) & (ids[rows] == ids)
        result[valid, j] = y[rows[valid]]
        incoming = np.minimum(incoming, np.r_[-1, best[:-1]])
    return result


def _array_lags(frame, names, times, aware, delay, order, labels, lags):
    """Parse ragged dates in blocks. Do not construct pandas indices per prediction."""
    result = np.full((len(frame), lags), np.nan)
    levels = pd.Index(labels)
    for start in range(0, len(frame), 8192):
        part = slice(start, start + 8192)
        lengths = None
        columns = []
        for name in names:
            cells = list(_cells(frame[name].iloc[part], order == "newest_first", name))
            sizes = np.fromiter(map(len, cells), dtype=np.intp, count=len(cells))
            if lengths is not None and not np.array_equal(lengths, sizes):
                raise ValueError("Align target_history, timestamps and label_available_at arrays")
            lengths = sizes
            columns.append(
                np.fromiter(chain.from_iterable(cells), dtype=object, count=int(sizes.sum()))
            )
        if not lengths.sum():
            continue
        owner = np.repeat(np.arange(len(lengths)), lengths)
        cutoffs = times[part][owner]
        events, zone = time_ns(columns[1], return_aware=True)
        disorder = (owner[1:] == owner[:-1]) & (events[1:] < events[:-1])
        if zone != aware or disorder.any() or np.any(events >= cutoffs):
            raise ValueError("Invalid timestamps for target_history")
        available = columns[2] if len(columns) == 3 else None
        dates = _release(events, aware, available, delay)
        values = columns[0]
        observed = (dates != _NAT) & (dates < cutoffs) & ~pd.isna(values)
        known = np.flatnonzero(observed)
        rows = owner[known]
        ends = np.bincount(rows, minlength=len(lengths)).cumsum()
        lag = ends[rows] - np.arange(len(known)) - 1
        use = lag < lags
        codes = levels.get_indexer(values[known[use]])
        if (codes < 0).any():
            raise ValueError("Known historical labels must match target classes")
        result[start + rows[use], lag[use]] = codes
    return result


def label_inputs(
    frame, d, entity, time, timestamps, order, target_history, available, delay, lags, method
):
    """Return event times, current label release times and optional lag codes."""
    te = method == "transfer_entropy"
    if not isinstance(lags, int) or isinstance(lags, bool) or not 1 <= lags <= 32:
        raise ValueError("label_lags must be an integer in [1,32]")
    if not te and (target_history is not None or lags != 1):
        raise ValueError("target_history and label_lags require method='transfer_entropy'")
    if available is not None and delay is not None:
        raise ValueError("Choose label_available_at or label_delay, not both")
    if te and available is None and delay is None:
        raise ValueError("transfer_entropy needs label_available_at or an explicit label_delay")
    if time is None:
        if te or available is not None or delay is not None or entity is not None:
            raise ValueError("time is required for event tables and label availability")
        return None, None, None
    events, aware = time_ns(frame[time], return_aware=True)
    if te and entity is None:
        if target_history is None or timestamps is None:
            raise ValueError("Array transfer_entropy needs target_history and timestamps")
        names = [target_history, timestamps]
        if available is not None:
            names.append(available)
        lagged = _array_lags(frame, names, events, aware, delay, order, d.labels, lags)
        released = None
    else:
        if target_history is not None:
            raise ValueError("Long tables use the target directly, omit target_history")
        released = _release(events, aware, None if available is None else frame[available], delay)
        if not te:
            return events, released, None
        lagged = _long_lags(frame[entity], events, np.where(d.y < 0, _NAT, released), d.y, lags)
    if not np.isfinite(lagged).any():
        raise ValueError("No previous labels were available before prediction")
    return events, released, lagged


def temporal_split(n, times, released, split):
    """Split only at timestamp boundaries and purge unavailable training labels."""
    clock = np.arange(n) if times is None else times
    if split is None:
        order = np.arange(n) if times is None else np.argsort(clock, kind="stable")
        sorted_times = clock[order]
        cuts = sorted_times.searchsorted(sorted_times[[3 * n // 5, 4 * n // 5]])
        pieces = np.split(order, cuts)
    else:
        if len(split) != 3:
            raise ValueError("split must contain discovery, tuning and audit positions")
        pieces = [_indices(part, n) for part in split]
        if any(len(np.unique(p)) != len(p) for p in pieces):
            raise ValueError("Duplicate rows within split")
        pieces = [p[np.argsort(clock[p], kind="stable")] for p in pieces]
    if any(len(p) == 0 for p in pieces) or any(
        clock[a[-1]] >= clock[b[0]] for a, b in zip(pieces, pieces[1:])
    ):
        raise ValueError("Use three nonempty chronological periods with no shared timestamps")
    if released is not None:
        for i in range(2):
            dates = released[pieces[i]]
            pieces[i] = pieces[i][(dates != _NAT) & (dates < clock[pieces[i + 1][0]])]
            if not len(pieces[i]):
                raise ValueError("No labels available before the next period")
    return tuple(pieces)


class EventCV:
    """Forward-only splitter. A tied event cannot train its own timestamp."""

    def __init__(self, cv, times, released):
        self.cv, self.times, self.released = cv, times, released

    def split(self, frame, y, groups=None):
        for tr, va in ForwardCV(self.cv).split(frame, y, groups):
            if self.times is not None:
                cutoff = self.times[va[0]]
                tr = tr[self.times[tr] < cutoff]
                if self.released is not None:
                    dates = self.released[tr]
                    tr = tr[(dates != _NAT) & (dates < cutoff)]
                if len(np.unique(y[tr])) < 2:
                    if isinstance(self.cv, int):
                        continue
                    raise ValueError("Too few available training labels in temporal cv")
            yield tr, va
