"""Strictly past bipartite graph views, one edge type and one horizon at a time."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from itertools import islice

import numpy as np
import pandas as pd

from .history import _check_zone, time_ns
from .sequence_labels import _release
from .sequence_plan import _duration

STRUCTURE = ("pair_count", "entity_degree", "link_degree", "shared_neighbors", "temporal_paths")
RISK = ("link_risk", "neighbor_risk")


def _codes(frame, context, key):
    if key not in frame or (context is not None and key not in context):
        raise ValueError(f"Missing graph column {key!r}")
    values = frame[key]
    if context is not None:
        values = np.concatenate((context[key].to_numpy(object), values.to_numpy(object)))
    elif isinstance(values.dtype, pd.CategoricalDtype):
        values = values.to_numpy(object)
    try:
        # Give simultaneous neighbors a deterministic tie breaker by key.
        labels = pd.factorize(values, sort=True)[0]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected sortable scalar identifiers in {key!r}") from exc
    return labels


def _outcomes(frame, times, aware, label, available, classes, last):
    release = np.full(len(frame), pd.NaT.value, dtype=np.int64)
    outcomes = np.full(len(frame), -1, dtype=np.int8)
    if label not in frame:
        # New, unlabeled events can extend the graph without updating risk.
        return release, outcomes
    if available not in frame:
        raise ValueError("Graph outcomes require label_available_at")
    release = _release(times, aware, frame[available], None)
    ready = (release != pd.NaT.value) & (release < last) & frame[label].notna().to_numpy()
    if ready.any():
        codes = pd.Index(classes).get_indexer(frame[label].to_numpy()[ready])
        if (codes < 0).any():
            raise ValueError("Released graph outcomes must match the fitted target classes")
        outcomes[ready] = codes
    return release, outcomes


class _Edge:
    """Sorted times of one active pair plus its currently released outcomes."""

    __slots__ = ("times", "head", "known", "bad")

    def __init__(self):
        self.times = []
        self.head = self.known = self.bad = 0

    def expire(self):
        self.head += 1
        if self.head * 2 >= len(self.times):
            self.times = self.times[self.head :]
            self.head = 0

    def between(self, start, end):
        position = bisect_right(self.times, start, self.head)
        return position < len(self.times) and self.times[position] < end


def _recent(neighbors, exclude, cap):
    others = (key for key in reversed(neighbors) if key != exclude)
    return islice(others, cap)


class _Graph:
    """Active edges are shared between the two adjacency maps, never duplicated."""

    def __init__(self, cap, metrics):
        self.cap = cap
        self.by_entity = {}
        self.by_link = {}
        self.by_entity_risk = defaultdict(lambda: [0, 0])
        self.by_link_risk = defaultdict(lambda: [0, 0])
        self.paths = "temporal_paths" in metrics
        self.shared = self.paths or "shared_neighbors" in metrics
        self.propagate = "neighbor_risk" in metrics
        self.direct = "link_risk" in metrics

    def add(self, u, v, time):
        outgoing = self.by_entity.setdefault(u, {})
        incoming = self.by_link.setdefault(v, {})
        # Updating insertion order keeps the most recent distinct neighbors first
        # in a reverse traversal. Ties were sorted by endpoint IDs.
        edge = outgoing.pop(v, None)
        if edge is None:
            edge = _Edge()
        else:
            del incoming[u]
        edge.times.append(time)
        outgoing[v] = incoming[u] = edge

    def remove(self, u, v):
        outgoing, incoming = self.by_entity[u], self.by_link[v]
        edge = outgoing[v]
        edge.expire()
        if not edge.times:
            del outgoing[v], incoming[u]
            if not outgoing:
                del self.by_entity[u]
            if not incoming:
                del self.by_link[v]

    def outcome(self, u, v, y, change):
        edge = self.by_entity[u][v]
        edge.known += change
        edge.bad += change * y
        for bank, key in ((self.by_entity_risk, u), (self.by_link_risk, v)):
            counters = bank[key]
            counters[0] += change
            counters[1] += change * y
            if not counters[0]:
                del bank[key]

    def query(self, u, v):
        outgoing = self.by_entity.get(u, {})
        incoming = self.by_link.get(v, {})
        current = outgoing.get(v)
        pair = 0 if current is None else len(current.times) - current.head
        result = dict(pair_count=pair, entity_degree=len(outgoing), link_degree=len(incoming))
        if self.direct:
            known, bad = self.by_link_risk.get(v, (0, 0))
            result["link_risk"] = bad / known if known else np.nan
        if not (self.shared or self.propagate):
            return result
        previous = []
        if self.shared and incoming:
            for other in _recent(outgoing, v, self.cap):
                edge = outgoing[other]
                previous.append((other, edge.times[edge.head]))
        shared = paths = total = events = 0
        for peer in _recent(incoming, u, self.cap):
            end = incoming[peer]
            if self.propagate:
                # Exclude outcomes on this link to isolate indirect evidence.
                known, bad = self.by_entity_risk.get(peer, (0, 0))
                total += known - end.known
                events += bad - end.bad
            if previous:
                found = False
                middle = self.by_entity[peer]
                for other, first in previous:
                    if other in middle:
                        found = True
                        if not self.paths:
                            break
                        if middle[other].between(first, end.times[-1]):
                            paths += 1
                            break
                shared += found
        result.update(shared_neighbors=shared, temporal_paths=paths)
        if self.propagate:
            result["neighbor_risk"] = events / total if total else np.nan
        return result


class Stream:
    """Sort each event type once. A query time block is read before any of its writes."""

    def __init__(self, frame, context, entity, time, risk):
        self.frame, self.context = frame, context
        self.before = 0 if context is None else len(context)
        parts = [frame] if context is None else [context, frame]
        if any(time not in part for part in parts):
            raise ValueError(f"Missing graph time column {time!r}")
        now, aware = time_ns(frame[time], return_aware=True)
        stamps = [now]
        if context is not None:
            past, zone = time_ns(context[time], return_aware=True)
            _check_zone(aware, zone)
            if past.size and past.max() >= now.min():
                raise ValueError("context must be strictly earlier than every row of data")
            stamps.insert(0, past)
        self.times = np.concatenate(stamps) if self.before else now
        self.entities = _codes(frame, context, entity)
        if (self.entities < 0).any():
            raise ValueError("Missing graph entity identifiers")
        self.risk = risk is not None
        if self.risk:
            readings = [
                _outcomes(part, ns, aware, *risk, now.max()) for part, ns in zip(parts, stamps)
            ]
            self.release = np.concatenate([v[0] for v in readings])
            self.outcomes = np.concatenate([v[1] for v in readings])

    def columns(self, link, requests, cap):
        links = _codes(self.frame, self.context, link)
        order = np.lexsort((links, self.entities, self.times))
        times, users, values = self.times[order], self.entities[order], links[order]
        del links
        if self.risk:
            released, y = self.release[order], self.outcomes[order]
            known = np.flatnonzero((y >= 0) & (values >= 0))
            arrivals = known[np.argsort(released[known], kind="stable")]
        for window, names in requests.items():
            duration = None if window is None else _duration(window)
            output = {name: np.full(len(self.frame), np.nan) for name in names}
            state = _Graph(cap, names)
            left = inserted = cursor = 0
            previous = None
            for i in range(self.before, len(times)):
                now = int(times[i])
                if now != previous:
                    if duration is not None:
                        cutoff = max(pd.NaT.value, now - duration)
                        while left < i and times[left] < cutoff:
                            if left < inserted and values[left] >= 0:
                                u, v = users[left], values[left]
                                if self.risk and y[left] >= 0 and released[left] < previous:
                                    state.outcome(u, v, int(y[left]), -1)
                                state.remove(u, v)
                            left += 1
                    for j in range(max(inserted, left), i):
                        if values[j] >= 0:
                            state.add(users[j], values[j], int(times[j]))
                    inserted = i
                    if self.risk:
                        while cursor < len(arrivals) and released[arrivals[cursor]] < now:
                            pos = arrivals[cursor]
                            if pos >= left:
                                state.outcome(users[pos], values[pos], int(y[pos]), 1)
                            cursor += 1
                    previous = now
                if values[i] >= 0:
                    row = state.query(users[i], values[i])
                    for name, column in output.items():
                        column[order[i] - self.before] = row[name]
            del state
            for name, column in output.items():
                yield window, name, column
