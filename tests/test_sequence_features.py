"""Numerical reference calculations, chronology and resource boundaries for history features."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from mifsift.history import History, build_history
from mifsift.sequence_features import (
    AGGREGATIONS,
    CURRENT_AGGREGATIONS,
    KERNELS,
    aggregate_window,
)

ALL = AGGREGATIONS + CURRENT_AGGREGATIONS + KERNELS


def _reference(raw, current):
    out = dict.fromkeys(ALL, np.nan)
    x = raw[np.isfinite(raw)]
    n = len(x)
    out["count"] = n
    if not n:
        return out
    std = x.std()
    q25, median, q75 = np.quantile(x, [0.25, 0.5, 0.75])
    mad = np.median(np.abs(x - median))
    values, freq = np.unique(x, return_counts=True)
    streak = 0
    for step in np.diff(x)[::-1]:
        if step <= 0:
            break
        streak += 1
    out.update(
        sum=x.sum(),
        mean=x.mean(),
        std=std,
        min=x.min(),
        max=x.max(),
        median=median,
        q25=q25,
        q75=q75,
        iqr=q75 - q25,
        mad=mad,
        last=x[-1],
        first=x[0],
        delta=x[-1] - x[0],
        ewm=np.average(x, weights=0.5 ** np.arange(n)[::-1]),
        entropy=-np.dot(freq / n, np.log(freq / n)),
        unique=len(values),
        positive_rate=(x > 0).mean(),
        up_streak=streak,
        current_delta=current - x.mean(),
    )
    if n > 1:
        t = np.arange(n) - (n - 1) / 2
        out.update(change_rate=(np.diff(x) != 0).mean(), trend=np.dot(t, x) / np.dot(t, t))
    if n > 2 and np.ptp(x[1:]) and np.ptp(x[:-1]):
        out["autocorr"] = np.corrcoef(x[:-1], x[1:])[0, 1]
    if x.mean():
        out["current_ratio"] = current / x.mean()
    if std and np.ptp(x):
        out.update(current_zscore=(current - x.mean()) / std, last_zscore=(x[-1] - x.mean()) / std)
    if mad:
        out["current_robust_zscore"] = (current - median) / (1.4826 * mad)
    for d in (1, 2, 4):
        for shape, kernel in (("rise", [-1, 0, 1]), ("peak", [-1, 2, -1])):
            triples = [raw[j : j + 2 * d + 1 : d] for j in range(len(raw) - 2 * d)]
            z = [np.dot(t, kernel) for t in triples if np.isfinite(t).all()]
            if z:
                out[f"conv_{shape}_d{d}_ppv"] = np.mean(np.asarray(z) > 0)
                out[f"conv_{shape}_d{d}_max"] = max(z)
    return out


def _compare(history, window, batch, names=ALL):
    actual = dict(aggregate_window(history, window, names, row_batch_size=batch))
    assert tuple(actual) == tuple(names)
    lo, hi = history.bounds(window)
    expected = [
        _reference(history.values[a:b], c) for a, b, c in zip(lo, hi, history.current, strict=True)
    ]
    for name in names:
        assert actual[name].shape == lo.shape and actual[name].dtype == np.float64
        np.testing.assert_allclose(
            actual[name], [r[name] for r in expected], atol=1e-11, rtol=1e-11, err_msg=name
        )


@pytest.mark.parametrize("window", [None, 1, 2, 6, 11])
def test_all_features_against_independent_reference(window):
    rng = np.random.default_rng(42)
    cells = [[], [np.nan], [3], [0, 0], [1, 2, 1], [1, 1, 1, 3], [-1, 0, 1], [0, 2, 2, 3, 7]]
    for size in rng.integers(0, 20, 45):
        x = rng.integers(-4, 5, size).astype(float)
        x[rng.random(size) < 0.25] = np.nan
        cells.append(x)
    frame = pd.DataFrame(dict(h=cells, now=rng.normal(size=len(cells))))
    frame.loc[7, "now"] = np.nan
    h = build_history(frame, "h", current="now")
    _compare(h, window, 4)
    _compare(h, window, 131072, ALL[::-1])


def test_unsorted_long_history_ties_windows_and_partial_rows():
    frame = pd.DataFrame(
        dict(
            entity=[0, 1, 0, 0, 0, 1, 0, 1, 1, 0],
            t=pd.to_datetime(["2024-01-01"] * 10)
            + pd.to_timedelta([7, 3, 1, 2, 2, 1, 0, 2, 0, 6], unit="h"),
            x=[5, 14, 2, np.nan, 4, 9, 3, 12, 100, 8],
        )
    )
    h = build_history(frame, "x", entity="entity", time="t", current="x")
    for window in (None, 2, "5h"):
        _compare(h, window, 1)
    ix = [8, 2, 5, 0]
    sub = replace(h, starts=h.starts[ix], ends=h.ends[ix], current=h.current[ix])
    _compare(sub, None, 2)
    assert h.ends[3] == h.ends[4]
    # The current row and the other event at the same timestamp are both excluded.
    got = dict(aggregate_window(h, None, ["count", "sum"]))
    np.testing.assert_array_equal(got["count"][[3, 4]], [2, 2])
    np.testing.assert_array_equal(got["sum"][[3, 4]], [5, 5])


def test_no_missing_or_short_history_leaks_across_kernel_boundaries():
    frame = pd.DataFrame(dict(x=[[90, 10], [2], [1, np.nan, 4], [1, 8, 7, 2, 3], None]))
    h = build_history(frame, "x")
    values = dict(aggregate_window(h, None, KERNELS))
    for arr in values.values():
        assert np.isnan(arr[[0, 1, 2, 4]]).all()
    assert values["conv_rise_d1_max"][3] == 6
    assert values["conv_peak_d2_max"][3] == 10
    assert values["conv_rise_d2_ppv"][3] == 1
    assert np.isnan(values["conv_peak_d4_ppv"]).all()


def test_zero_denominators_and_extreme_numbers():
    v = np.finfo(float).max
    frame = pd.DataFrame(
        dict(
            h=[
                [v, v],
                [-v, v],
                [-v, 0, v],
                [1e-300, 2e-300, 3e-300],
                [0, 0, 0],
                [1, 1, 3],
                [np.nan],
            ],
            now=[1, v, v, 3e-300, 0, 2, v],
        )
    )
    h = build_history(frame, "h", current="now")
    with np.errstate(all="raise"):
        out = dict(aggregate_window(h, None, ALL))
    assert all(not np.isinf(v).any() for v in out.values())
    assert out["mean"][0] == v and out["std"][0] == 0 and np.isnan(out["sum"][0])
    assert out["std"][1] == v and out["last_zscore"][1] == 1
    assert out["mean"][2] == 0 and out["trend"][2] == v
    assert out["conv_rise_d1_ppv"][2] == 1
    assert out["std"][3] > 0 and out["trend"][3] == pytest.approx(1e-300, rel=1e-14, abs=0)
    assert np.isnan(out["current_ratio"][[2, 4]]).all()
    assert np.isnan(out["current_robust_zscore"][[0, 4, 5]]).all()
    assert np.isnan(out["last_zscore"][[0, 4]]).all()
    assert np.isnan(out["current_zscore"][[0, 4]]).all()
    assert out["count"][-1] == 0
    assert all(np.isnan(out[name][-1]) for name in ALL if name != "count")


def test_convolution_overflow_does_not_create_spurious_maximum():
    v = np.finfo(float).max
    data = pd.DataFrame(dict(h=[[-v, 0, v, 1], [-v, v / 4, v], [0, 7, 0, -1]]))
    out = dict(aggregate_window(build_history(data, "h"), None, KERNELS))
    assert np.isnan(out["conv_rise_d1_max"][0])
    assert out["conv_rise_d1_ppv"][0] == 1
    assert out["conv_peak_d1_max"][1] == pytest.approx(v / 2)
    assert out["conv_peak_d1_max"][2] == 14


def test_overlap_rolling_path_repeated_rows_and_context():
    rng = np.random.default_rng(42)
    x = rng.normal(size=1300)
    x[rng.random(len(x)) < 0.1] = np.nan
    end = rng.integers(0, len(x) + 1, 1650)
    start = (end - 311).clip(min=0)
    h = History(x, start, end, np.ones(len(end)), np.array([0, len(x)]))
    names = (
        "count",
        "sum",
        "mean",
        "std",
        "min",
        "max",
        "median",
        "q25",
        "q75",
        "iqr",
        "first",
        "last",
        "ewm",
        "trend",
        "entropy",
        "unique",
        "autocorr",
        *KERNELS,
    )
    for view in (h, replace(h, starts=start[:810], ends=end[:810], current=h.current[:810])):
        actual = dict(aggregate_window(view, None, names, row_batch_size=23))
        for i in [3, 20, 250, 378, 498, 672, 809]:
            expected = _reference(x[start[i] : end[i]], 1.0)
            np.testing.assert_allclose(
                [actual[k][i] for k in names], [expected[k] for k in names], rtol=1e-10, atol=1e-10
            )


def test_empty_inputs_arguments_and_isolated_dependencies():
    h = build_history(
        pd.DataFrame({"h": [[], [], [1, 2, 4]], "now": [0, 1, 2]}), "h", current="now"
    )
    for name in ALL:
        _compare(h, None, 1, [name])
    for names in (["bad"], ["mean", "mean"], [], [None]):
        with pytest.raises(ValueError, match="aggregation"):
            list(aggregate_window(h, None, names))
    with pytest.raises(ValueError, match="current"):
        list(aggregate_window(replace(h, current=None), None, "current_zscore"))
    for batch in (False, 0, 0.5):
        with pytest.raises(ValueError, match="row_batch_size"):
            list(aggregate_window(h, None, "mean", row_batch_size=batch))
    empty = build_history(pd.DataFrame({"h": [], "now": []}), "h", current="now")
    _compare(empty, None, 1)


def test_long_overlaps_match_batch_and_release_cached_arrays():
    rng = np.random.default_rng(411)
    x = rng.integers(-2, 3, size=2_000).astype(float)
    x[400:800] = 12
    x[1000:1200] = np.nan
    ends = np.arange(len(x))
    history = History(x, np.maximum(0, ends - 100), ends, x, np.array([0, len(x)]))
    fields = (
        "mean",
        "std",
        "min",
        "max",
        "ewm",
        "trend",
        "unique",
        "entropy",
        "autocorr",
        *KERNELS,
    )
    actual = dict(aggregate_window(history, None, fields))
    for ix in np.array_split(np.arange(len(ends)), 20):
        sub = replace(history, starts=history.starts[ix], ends=history.ends[ix])
        expected = dict(aggregate_window(sub, None, fields))
        for name in fields:
            np.testing.assert_allclose(
                actual[name][ix], expected[name], atol=1e-10, rtol=1e-10, err_msg=name
            )


def test_shared_medians_and_large_offset_autocorrelation():
    x = np.repeat([0.0, 1.0], 2000)
    ends = np.arange(len(x) + 1)
    h = History(x, np.zeros_like(ends), ends, None, np.array([0, len(x)]))
    out = dict(aggregate_window(h, None, ["mad", "median"]))
    for field in ("mad", "median"):
        assert np.isnan(out[field][0])
        assert (out[field][1:-1] == 0).all()
        assert out[field][-1] == 0.5
    # Both lagged sequences have nonzero variance only from length 2002.
    h = replace(h, values=x + 1e10, starts=h.starts[:2100], ends=ends[:2100])
    corr = dict(aggregate_window(h, None, "autocorr"))["autocorr"]
    assert np.isnan(corr[:2002]).all()
    for i in [2002, 2019, 2099]:
        np.testing.assert_allclose(corr[i], np.corrcoef(x[: i - 1], x[1:i])[0, 1], atol=1e-10)
