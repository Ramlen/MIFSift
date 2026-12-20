"""Segment membership and window semantics against direct per-event filters."""

import numpy as np
import pandas as pd
import pytest

from mifsift.history import build_history
from mifsift.segment_index import segment_index
from mifsift.sequence_features import aggregate_window


def _check(index, history, bounds, expected):
    view = index.take(*bounds)
    assert view.current is history.current
    assert index.positions.dtype.kind == "i" and len(index.positions) <= len(history.values)
    np.testing.assert_array_equal(view.values, history.values[index.positions])
    assert len(np.unique(index.positions)) == len(index.positions)
    assert view.values is index.take(history.starts, history.ends).values
    np.testing.assert_array_equal(view.lengths, [len(row) for row in expected])
    for count in (None, 1, 3):
        lo, hi = view.bounds(count)
        for a, b, raw in zip(lo, hi, expected):
            positions = raw if count is None else raw[-count:]
            np.testing.assert_array_equal(index.positions[a:b], positions)
            np.testing.assert_array_equal(view.values[a:b], history.values[positions])
    return view


@pytest.mark.parametrize("wanted", [2, np.array([3, -1, 1, 2, 0, -1])])
def test_ragged_histories_missing_codes_empty_cells_and_reverse_order(wanted):
    frame = pd.DataFrame(
        dict(
            s=[[30, 20, 10], None, [], [50, np.nan], [70, 60], [90, 80]],
            now=[1, 2, 3, 4, 5, 6],
            event=["2025-01-05"] * 6,
            times=[
                ["2025-01-04", "2025-01-03", "2025-01-01"],
                None,
                [],
                ["2025-01-04", "2025-01-02"],
                ["2025-01-04", "2025-01-01"],
                ["2025-01-04", "2025-01-03"],
            ],
        )
    )
    h = build_history(
        frame, "s", order="newest_first", time="event", timestamps="times", current="now"
    )
    codes = np.array([3, 2, 3, 2, 2, 0, -1, -1, 2])
    index = segment_index(h, codes, wanted)
    targets = np.broadcast_to(wanted, len(frame))
    for window in (None, "2d", 1):
        bounds = h.bounds(window)
        expected = []
        for a, b, channel in zip(*bounds, targets):
            pos = np.arange(a, b)
            expected.append(pos[(codes[pos] == channel) & (channel >= 0)])
        _check(index, h, bounds, expected)


@pytest.mark.parametrize("mode", ["fixed", "current", "unseen", "unavailable"])
def test_unsorted_long_tied_events_and_context_against_independent_scan(mode):
    rng = np.random.default_rng(349)
    n, before = 240, 64
    key = rng.choice(["c", "a", "b", "d"], size=n + before)
    hour = np.r_[rng.integers(-16, 0, size=before), rng.integers(30, size=n)]
    codes = rng.integers(-1, 5, size=n + before)
    event = pd.DataFrame(
        dict(
            account=key,
            t=pd.Timestamp("2022-01-01") + pd.to_timedelta(hour, unit="h"),
            event_id=np.arange(len(key)),
            current=rng.normal(size=len(key)),
        ),
        index=rng.integers(8, size=len(key)),
    )
    h = build_history(
        event.iloc[before:],
        "event_id",
        entity="account",
        time="t",
        current="current",
        context=event.iloc[:before],
    )
    wanted = {
        "fixed": np.int32(2),
        "current": codes[before:],
        "unseen": 100,
        "unavailable": np.full(n, -1),
    }[mode]
    # Event IDs uniquely identify original input rows after sorting all clients.
    sorted_ids = h.values.astype(int)
    position = np.argsort(sorted_ids)
    index = segment_index(h, codes[sorted_ids], wanted)
    for window in (None, "7h", 5):
        expected = []
        for i, channel in enumerate(np.broadcast_to(wanted, n), start=before):
            earlier = (key == key[i]) & (hour < hour[i])
            if window == "7h":
                earlier &= hour >= hour[i] - 7
            prior = np.flatnonzero(earlier)
            prior = prior[np.argsort(hour[prior], kind="stable")]
            if window == 5:
                prior = prior[-5:]
            selected = prior[(codes[prior] == channel) & (channel >= 0)]
            expected.append(position[selected])
        _check(index, h, h.bounds(window), expected)


def test_matching_count_is_different_from_filtering_last_n_and_keeps_missing_values():
    f = pd.DataFrame(dict(s=[[1, 2, np.nan, 4, 5, 6]], current=[10]))
    h = build_history(f, "s", current="current")
    index = segment_index(h, np.array([1, 0, 1, 1, 0, 0]), np.array([1]))
    assert index.take(*h.bounds(2)).lengths[0] == 0
    full = index.take(h.starts, h.ends)
    lo, hi = full.bounds(2)
    np.testing.assert_array_equal(index.positions[lo[0] : hi[0]], [2, 3])
    np.testing.assert_array_equal(full.values[lo[0] : hi[0]], [np.nan, 4])
    result = dict(aggregate_window(full, 2, ["count", "mean", "current_delta"]))
    assert result["count"][0] == 1 and result["mean"][0] == 4 and result["current_delta"][0] == 6


def test_repeated_takes_cover_prior_windows_and_do_not_mutate_views():
    f = pd.DataFrame(dict(id=0, t=pd.date_range("2020", periods=9, freq="h"), s=np.arange(9)))
    h = build_history(f, "s", entity="id", time="t")
    codes = np.array([-1, 1, 1, 1, 2, 1, -1, 2, 1])
    index = segment_index(h, codes, np.array([1] * 8 + [2]))
    a, b = h.bounds("6h")[0], h.bounds("2h")[0]
    prior = index.take(a, b)
    current = index.take(b, h.ends)
    full = index.take(h.starts, h.ends)
    assert prior.values is current.values is full.values
    assert prior.values[prior.starts[-1] : prior.ends[-1]].tolist() == [4]
    assert current.values[current.starts[-1] : current.ends[-1]].tolist() == [7]
    assert full.values[full.starts[-1] : full.ends[-1]].tolist() == [4, 7]


@pytest.mark.parametrize("long", [False, True])
def test_empty_inputs(long):
    f = pd.DataFrame(columns=["id", "s", "t"])
    opts = dict(entity="id", time="t") if long else {}
    h = build_history(f, "s", **opts)
    for wanted in (3, np.array([], dtype=int)):
        index = segment_index(h, np.array([], dtype=int), wanted)
        assert not len(index.positions)
        _check(index, h, h.bounds(3), [])


def test_large_overlaps_use_linear_storage_and_sparse_codes():
    n = 140_001
    f = pd.DataFrame(dict(t=pd.date_range("2024", periods=n, freq="s"), id="one", s=np.arange(n)))
    h = build_history(f, "s", entity="id", time="t")
    # Billions of matches, two code values. The IDs cannot be used directly
    # as bincount indices or multiplied by n in a packed int64.
    codes = np.iinfo(np.int64).max - np.arange(n) % 2
    index = segment_index(h, codes, codes)
    all_rows = index.take(h.starts, h.ends)
    assert len(index.positions) == len(all_rows.values) == n
    np.testing.assert_array_equal(all_rows.lengths, np.arange(n) // 2)
    recent = index.take(*h.bounds("10s"))
    np.testing.assert_array_equal(recent.lengths, np.minimum(np.arange(n) // 2, 5))
    # One different channel on every row. Each asks for exactly its predecessor.
    lookup = np.arange(n)
    unique = segment_index(h, lookup, lookup - 1)
    result = unique.take(*h.bounds("1s"))
    np.testing.assert_array_equal(result.lengths, np.minimum(lookup, 1))
    np.testing.assert_array_equal(result.values[result.starts[1:]], lookup[:-1])


@pytest.mark.parametrize(
    "codes,wanted",
    [
        ([1], 0),
        ([0, 2.0], 1),
        ([-2, 1], 1),
        ([[1, 2]], 1),
        ([1, 2], -1),
        ([1, 2], True),
        ([1, 2], [0]),
        ([1, 2], [-2, 1]),
        ([1, 2], [2.5, 1]),
    ],
)
def test_invalid_or_misaligned_codes(codes, wanted):
    h = build_history(pd.DataFrame(dict(s=[[3], [4]])), "s")
    with pytest.raises(ValueError):
        segment_index(h, codes, wanted)


def test_invalid_intervals_cannot_include_other_requests_or_future_events():
    h = build_history(pd.DataFrame(dict(s=[[1, 2], [3, 4]])), "s")
    index = segment_index(h, [0, 0, 0, 0], 0)
    for lo, hi in (
        ([0, 0], [2, 4]),
        ([0, 2], [3, 4]),
        ([2, 2], [1, 4]),
        ([0], [2]),
        ([0.0, 2.0], [2, 4]),
    ):
        with pytest.raises(ValueError):
            index.take(lo, hi)
