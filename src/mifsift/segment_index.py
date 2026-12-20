"""Index matching events without expanding overlapping transaction histories."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .history import History


def _codes(values, size, name):
    a = np.asarray(values)
    if a.shape != (size,) or (a.size and a.dtype.kind not in "iu"):
        raise ValueError(f"{name} must be a one-dimensional array of {size} integer codes")
    if a.size and (int(a.min()) < -1 or int(a.max()) > np.iinfo(np.int64).max):
        raise ValueError(f"{name} requires nonnegative int64 codes or -1 for missing")
    return a.astype(np.int64, copy=False)


def _prefix(counts):
    out = np.empty(len(counts) + 1, dtype=np.intp)
    out[0] = 0
    np.cumsum(counts, out=out[1:])
    return out


def _lower(positions, starts, ends, target):
    """Parallel lower bounds on position lists sorted *within* each channel."""
    result = starts.copy()
    # Limit temporary storage even when the input contains millions of requests.
    for first in range(0, len(starts), 131_072):
        block = slice(first, first + 131_072)
        lo, hi, cutoff = result[block], ends[block], target[block]
        # Advance by successively smaller powers of two. At an empty interval
        # probe == lo == hi, so even a hit cannot advance its boundary.
        step = 1 << int((hi - lo).max()).bit_length()
        while step > 1:
            step >>= 1
            probe = np.minimum(lo + step, hi)
            np.copyto(lo, probe, where=positions[probe - 1] < cutoff)
    return result


@dataclass(frozen=True)
class _SegmentIndex:
    positions: np.ndarray
    _original: History
    _matched: History
    _prefix: np.ndarray | None = None

    def _boundary(self, values, original, matched):
        if values is original:
            return matched
        if self._prefix is not None:
            return self._prefix[values]
        return _lower(self.positions, self._matched.starts, self._matched.ends, values)

    def take(self, lo, hi):
        """Restrict each request to an original half-open window before matching."""
        src, dst = self._original, self._matched
        if lo is src.starts and hi is src.ends:
            return dst
        lo, hi = np.asarray(lo), np.asarray(hi)
        if any(a.shape != src.starts.shape or a.dtype.kind not in "iu" for a in (lo, hi)):
            raise ValueError("Expected integer window boundaries aligned with history requests")
        if np.any(lo < src.starts) or np.any(hi > src.ends) or np.any(lo > hi):
            raise ValueError("Segment windows must lie within the original histories")
        return replace(
            dst,
            starts=self._boundary(lo, src.starts, dst.starts),
            ends=self._boundary(hi, src.ends, dst.ends),
        )


def _filtered(history, keep, disjoint):
    """Keep one copy of matching event positions, regardless of window count."""
    positions = np.flatnonzero(keep)
    if disjoint:
        # Ragged arrays can contain many more events than requests. Store
        # only one boundary per row rather than a rank for every input item.
        counts = np.zeros(len(history.starts), dtype=np.intp)
        nonempty = history.starts < history.ends
        counts[nonempty] = np.add.reduceat(keep, history.starts[nonempty], dtype=np.intp)
        offsets = _prefix(counts)
        matched = History(
            history.values[positions], offsets[:-1], offsets[1:], history.current, offsets
        )
        return _SegmentIndex(positions, history, matched)
    # Long tables reuse positions heavily. A prefix map allows constant-time
    # boundary translation per request for all subsequent windows.
    rank = _prefix(keep)
    matched = History(
        history.values[positions],
        rank[history.starts],
        rank[history.ends],
        history.current,
        rank[history.offsets],
    )
    return _SegmentIndex(positions, history, matched, rank)


def segment_index(history, codes, wanted):
    """Build a reusable filter on full event histories.

    codes aligns with history.values. wanted is a fixed channel or one channel
    per request. A missing code (-1) never matches, even a missing request.
    The returned index exposes original event positions and shares one buffer
    across all take(lo, hi) calls. Apply duration bounds to the original history
    and last-matching-event counts to the returned history.
    """
    codes = _codes(codes, len(history.values), "codes")
    disjoint = np.array_equal(history.starts, history.offsets[:-1]) and np.array_equal(
        history.ends, history.offsets[1:]
    )
    wanted = np.asarray(wanted)
    if wanted.ndim == 0:
        if wanted.dtype.kind not in "iu" or not 0 <= int(wanted) <= np.iinfo(np.int64).max:
            raise ValueError("A fixed segment must be a nonnegative integer code")
        return _filtered(history, codes == int(wanted), disjoint)
    wanted = _codes(wanted, len(history.starts), "wanted")
    if disjoint:
        # Each array belongs to one request. Repeating its code costs exactly
        # one integer per stored event, independent of the number of channels.
        keep = codes == np.repeat(wanted, history.lengths)
        keep[codes < 0] = False
        return _filtered(history, keep, disjoint)

    # Long tables: each event is stored at most once, even if it matches
    # millions of future requests. Compress only the requested codes, not
    # the Cartesian product of entities and channels. Stable sorting preserves
    # original positions, which are already grouped by entity and ordered by time.
    requests, labels = pd.factorize(wanted, sort=False)
    channel = pd.Index(labels).get_indexer(codes)
    channel[codes < 0] = -1
    positions = np.flatnonzero(channel >= 0)
    active = channel[positions]
    offsets = _prefix(np.bincount(active, minlength=len(labels)))
    del channel, labels
    positions = positions[np.argsort(active, kind="stable")]
    del active
    begin, end = offsets[requests], offsets[requests + 1]
    del requests
    # The original bounds limit the search to this entity and exclude all
    # simultaneous and future events. Cache the full matched intervals once.
    starts = _lower(positions, begin, end, history.starts)
    del begin
    ends = _lower(positions, starts, end, history.ends)
    del end
    matched = History(history.values[positions], starts, ends, history.current, offsets)
    return _SegmentIndex(positions, history, matched)
