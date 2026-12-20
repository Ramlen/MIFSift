"""Chronological slices and validation of transaction and array histories."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from mifsift.history import build_history, time_ns


def check_rows(history, expected, window=None):
    starts, ends = history.bounds(window)
    assert starts.dtype.kind == ends.dtype.kind == "i"
    assert starts.shape == ends.shape == (len(expected),)
    for start, end, truth in zip(starts, ends, expected):
        np.testing.assert_allclose(history.values[start:end], truth, equal_nan=True)


def test_ragged_cells_preserve_missing_events_and_counts():
    cells = [np.array([3, np.nan, 1]), None, [], (2, pd.NA), pd.Series([5, 4]), np.nan]
    frame = pd.DataFrame(dict(s=cells, x=pd.array([7, pd.NA, 11, 8, 2, 4], dtype="Int64")))
    h = build_history(frame, "s", order="newest_first", current="x")
    assert h.values.dtype == h.current.dtype == np.float64 and not h.timed
    check_rows(h, [[1, np.nan, 3], [], [], [np.nan, 2], [4, 5], []])
    check_rows(h, [[np.nan, 3], [], [], [np.nan, 2], [4, 5], []], 2)
    np.testing.assert_array_equal(h.offsets, [0, 3, 3, 3, 5, 7, 7])
    np.testing.assert_array_equal(h.lengths, np.diff(h.offsets))
    np.testing.assert_allclose(h.current, [7, np.nan, 11, 8, 2, 4], equal_nan=True)
    np.testing.assert_allclose(frame.s[0], [3, np.nan, 1], equal_nan=True)
    long_window = h.bounds(2**65)
    np.testing.assert_array_equal(long_window[0], h.starts)
    with pytest.raises(ValueError, match="timestamps"):
        h.bounds("1h")


@pytest.mark.parametrize("order", ["oldest_first", "newest_first"])
def test_timed_arrays_include_lower_boundary_and_preserve_rows(order):
    t = pd.Timestamp("2024-01-02T00:00:00Z")
    times = [
        t - pd.Timedelta(hours=1, nanoseconds=1),
        t - pd.Timedelta(hours=1),
        t - pd.Timedelta(nanoseconds=1),
    ]
    step = 1 if order == "oldest_first" else -1
    frame = pd.DataFrame(
        dict(
            s=[[1, 2, 3][::step], [], [4]],
            ts=[times[::step], None, ["2023-02-01T04:30:00+02:00"]],
            now=[t, t, pd.Timestamp("2023-02-01T02:45:00Z")],
        ),
        index=[2, 2, -3],
    )
    h = build_history(frame, "s", time="now", timestamps="ts", order=order)
    assert h.timed and h.current is None
    check_rows(h, [[2, 3], [], [4]], "1h")
    check_rows(h, [[3], [], []], "1ns")
    check_rows(h, [[1, 2, 3], [], [4]])
    check_rows(h, [[1, 2, 3], [], [4]], "1d")


def test_event_table_context_ties_unsorted_rows_and_distinct_ids():
    ctx = pd.DataFrame(
        dict(entity=[7, "7", 7], t=["2023-12-30", "2023-12-30", "2023-12-31"], s=[1, 2, 3])
    )
    frame = pd.DataFrame(
        dict(
            entity=[7, 7, "7", 7, 8, 7],
            t=["2024-01-02", "2024-01-01", "2024-01-01", "2024-01-01", "2024-01-02", "2024-01-03"],
            s=[4, 5, 6, 7, 8, 9],
        ),
        index=[8, 0, 0, -1, 22, 6],
    )
    saved = frame.copy()
    h = build_history(frame, "s", entity="entity", time="t", current="s", context=ctx)
    check_rows(h, [[1, 3, 5, 7], [1, 3], [2], [1, 3], [], [1, 3, 5, 7, 4]])
    check_rows(h, [[5, 7], [3], [], [3], [], [4]], "1d")
    check_rows(h, [[7], [3], [2], [3], [], [4]], 1)
    np.testing.assert_array_equal(h.current, frame.s)
    np.testing.assert_array_equal(h.offsets, [0, 6, 8, 9])
    pd.testing.assert_frame_equal(saved, frame)


@pytest.mark.parametrize("seed", [17, 53])
def test_event_windows_against_independent_history_scan(seed):
    rng = np.random.default_rng(seed)
    n = 300
    entity = rng.integers(10, size=n)
    minute = rng.integers(50, size=n)
    signal = rng.normal(size=n)
    signal[::10] = np.nan
    frame = pd.DataFrame(
        dict(
            entity=entity,
            t=pd.Timestamp("2020-03-01") + pd.to_timedelta(minute, unit="min"),
            s=signal,
        )
    )
    h = build_history(frame, "s", entity="entity", time="t")
    for window in (None, 3, "10min"):
        expected = []
        for key, now in zip(entity, minute):
            prior = (key == entity) & (minute < now)
            if window == "10min":
                prior &= minute >= now - 10
            positions = np.flatnonzero(prior)
            positions = positions[np.argsort(minute[positions], kind="stable")]
            if window == 3:
                positions = positions[-3:]
            expected.append(signal[positions])
        check_rows(h, expected, window)


def test_long_single_entity_uses_linear_storage_and_blocked_duration_lookup():
    n = 132_001
    frame = pd.DataFrame(dict(id=0, s=np.arange(n), t=pd.date_range("2020", periods=n, freq="s")))
    h = build_history(frame, "s", entity="id", time="t")
    assert h.values.shape == (n,) and h.offsets.tolist() == [0, n]
    np.testing.assert_array_equal(h.lengths, np.arange(n))
    starts, ends = h.bounds("5s")
    np.testing.assert_array_equal(ends - starts, np.minimum(np.arange(n), 5))


def test_durations_saturate_at_datetime_minimum():
    frame = pd.DataFrame(
        dict(
            id=[1, 1], s=[1, 2], t=[pd.Timestamp.min, pd.Timestamp.min + pd.Timedelta(1, unit="ns")]
        )
    )
    h = build_history(frame, "s", entity="id", time="t")
    check_rows(h, [[], [1]], "30d")
    check_rows(h, [[], [1]], pd.Timedelta.max)


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_timestamp_units_and_missing_label_sentinel(unit):
    dates = np.array(["2001-02-03", "2019-12-10", "NaT"], dtype=f"datetime64[{unit}]")
    ns, aware = time_ns(dates, return_aware=True, allow_nat=True)
    np.testing.assert_array_equal(ns, dates.astype("datetime64[ns]").view(np.int64))
    assert aware is False and ns[-1] == pd.NaT.value
    with pytest.raises(ValueError, match="NaT"):
        time_ns(dates)


def test_offset_changes_and_aware_object_timestamps():
    t = pd.Timestamp("2024-01-01T00:00:00Z").value
    for dates in (
        ["2024-01-01T02:00:00+02:00", "2024-01-01T01:00:00+01:00"],
        [pd.Timestamp("2024-01-01", tz="UTC"), datetime(2024, 1, 1, tzinfo=timezone.utc)],
    ):
        ns, aware = time_ns(dates, return_aware=True)
        assert aware and ns.tolist() == [t, t]
    missing, aware = time_ns([pd.NA, None], return_aware=True, allow_nat=True)
    assert aware is None and (missing == pd.NaT.value).all()


@pytest.mark.parametrize(
    "dates",
    [
        [1, 2],
        ["not-a-date"],
        ["now"],
        ["2024-01-01", "2024-01-01T00:00Z"],
        np.array(["2400-01-01"], dtype="datetime64[s]"),
        [["2024-01-01"]],
    ],
)
def test_invalid_or_ambiguous_time(dates):
    with pytest.raises(ValueError, match="datetime"):
        time_ns(dates)


def test_empty_frames_and_unstamped_arrays():
    empty = pd.DataFrame(columns=["s", "t", "ts", "id"])
    for opts in (dict(time="t", timestamps="ts"), dict(entity="id", time="t")):
        h = build_history(empty, "s", **opts)
        assert h.timed and h.offsets.tolist() == [0]
        check_rows(h, [], "1h")
    h = build_history(pd.DataFrame(dict(s=[[1, 2]], t=["2024-01-01"])), "s", time="t")
    assert not h.timed
    check_rows(h, [[1, 2]])


@pytest.mark.parametrize(
    "value,times,error",
    [
        ([1, 2], ["2024-01-01"], "lengths"),
        ([1, 2], ["2024-01-02", "2024-01-01"], "order"),
        ([1], ["2024-01-03"], "strictly earlier"),
        ([1], ["2024-01-04"], "strictly earlier"),
        ([1], ["2024-01-02T00:00:00Z"], "timezone"),
        ([[1]], ["2024-01-02"], "one-dimensional"),
        (1, ["2024-01-02"], "one-dimensional"),
        (["bad"], ["2024-01-02"], "numeric"),
    ],
)
def test_malformed_or_nonpast_histories_fail(value, times, error):
    frame = pd.DataFrame(dict(s=[value], ts=[times], now=["2024-01-03"]))
    with pytest.raises(ValueError, match=error):
        build_history(frame, "s", timestamps="ts", time="now")


def test_context_must_end_before_entire_scored_period():
    frame = pd.DataFrame(dict(id=[1, 2], t=["2024-01-02", "2024-01-01"], s=[1, 2]))
    # Even though this context precedes all events for id=1, it violates
    # the global boundary for the operation being transformed.
    opts = dict(entity="id", time="t")
    with pytest.raises(ValueError, match="context"):
        build_history(frame, "s", context=frame.iloc[:1].assign(t="2024-01-01"), **opts)
    with pytest.raises(ValueError, match="timezone"):
        build_history(frame, "s", context=frame.iloc[:1].assign(t="2023-01-01T00:00Z"), **opts)
    with pytest.raises(ValueError, match="entity"):
        build_history(frame.assign(id=[1, None]), "s", **opts)


@pytest.mark.parametrize(
    "opts",
    [
        dict(entity="id"),
        dict(entity="id", time="t", timestamps="ts"),
        dict(timestamps="ts"),
        dict(current="s"),
        dict(order="bogus"),
        dict(context=pd.DataFrame()),
    ],
)
def test_incompatible_layouts(opts):
    frame = pd.DataFrame(dict(id=[1], t=["2024-01-02"], s=[[1]], ts=[["2024-01-01"]]))
    with pytest.raises(ValueError):
        build_history(frame, "s", **opts)


def test_dst_fold_and_nullable_arrays():
    times = pd.date_range("2024-10-27", periods=3, freq="h", tz="UTC")
    local = times.tz_convert("Europe/Berlin")
    for dates in (list(local), [local[0], local[1].isoformat(), local[2]]):
        ns, aware = time_ns(dates, return_aware=True)
        assert aware and ns.tolist() == [t.value for t in times]
    data = pd.DataFrame(
        dict(s=[pd.array([1, pd.NA], dtype="Int64")], ts=[list(local[:2])], t=[times[2]])
    )
    history = build_history(data, "s", time="t", timestamps="ts")
    check_rows(history, [[np.nan]], "1h")
    check_rows(history, [[1, np.nan]], "2h")
