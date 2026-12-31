"""Cross-method equivalence, including tricky ties, cuts and fixed margins."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics.cluster import expected_mutual_information

import mifsift as ms
from mifsift import information
from mifsift.backend import bucketize
from mifsift.data import Data
from mifsift.direct import grouped_scores


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
@pytest.mark.parametrize("width", [0, 1, 15, 16, 17])
def test_bounded_cpu_tiles_match_searchsorted(dtype, width):
    rng = np.random.default_rng(width)
    values = rng.integers(-20, 20, size=(16603, 4)).astype(dtype)[:, 1]
    if dtype != np.int32:
        values[4:7] = [np.nan, np.inf, -np.inf]
        values[9] = np.nextafter(dtype(1), dtype(2))
    cuts = np.arange(width, dtype=np.float64)
    if width > 1:
        cuts[1] = 1 + 1e-8
    ref = np.where(np.isfinite(values), np.searchsorted(cuts, values) + 1, 0)
    actual = bucketize(values, cuts, 8192, "cpu")
    assert actual.dtype == np.uint8
    np.testing.assert_array_equal(actual, ref)


def test_group_counts_keep_all_equal_values_together():
    rng = np.random.default_rng(2027)
    for n in (0, 1, 99, 8193):
        x = rng.choice([-1.0, -0.0, 0.0, 0.01, 1.0], n)
        y = rng.integers(2, size=n, dtype=np.uint8)
        pos, neg = grouped_scores(x, y)
        assert pos.dtype == neg.dtype == np.int64
        levels = np.unique(x)
        assert pos.tolist() == [int(y[x == k].sum()) for k in levels]
        assert neg.tolist() == [int((1 - y[x == k]).sum()) for k in levels]


def test_margin_null_uses_only_two_bounded_margins():
    rng = np.random.default_rng(910)
    for shape in ((2, 2), (60, 4), (19, 9), (130, 2)):
        a = rng.integers(1, 300, size=shape, dtype=np.int64)
        a[0, 0] += 512
        n = int(a.sum())
        assert information._expected_table(a, n) == expected_mutual_information(a, n)
    a = np.array([[190, 110], [110, 190]])
    information._small_margin_null.cache_clear()
    assert information._expected_table(a, 600) == information._expected_table(a[::-1], 600)
    assert information._small_margin_null.cache_info().hits == 1


def test_reused_relative_sample_does_not_mix_fit_sets():
    x = pd.DataFrame({"x": np.arange(5000, dtype=float)})
    cfg = ms.Config(bins=5, bin_sample=64)
    d = Data(
        x, np.arange(len(x)) % 2, None, None, None, None, 2, None, None, "logit", "cpu", 77, cfg
    )
    for rows in (np.arange(1500), np.arange(4999, 3499, -1), np.arange(5000)):
        v = x.x.to_numpy()
        chosen = rows[np.random.default_rng(77).choice(len(rows), 64, replace=False)]
        cuts = np.quantile(v[chosen], np.arange(1, 5) / 5, method="inverted_cdf")
        np.testing.assert_array_equal(d.cut(v, rows), np.searchsorted(cuts, v) + 1)


@pytest.mark.parametrize(
    "order", [("mrmr", "cmim", "jmi"), ("jmi", "cmim", "mrmr"), ("jmi", "cmim")]
)
@pytest.mark.parametrize("variant", ["normalized", "mid"])
def test_forward_methods_share_work_without_changing_results(monkeypatch, order, variant):
    rng = np.random.default_rng(112)
    frame = pd.DataFrame(rng.normal(size=(1705, 13)), columns=list("abcdefghijklm"))
    frame["cat"] = rng.choice(["a", "b", "c", None], len(frame))
    frame.loc[::5, "i"] = np.nan
    frame["copy"] = frame["d"]
    y = (frame.b + frame.g * frame.h + frame.d**2 > 2).astype(int)
    cfg = ms.Config(feature_batch_size=4, mrmr_variant=variant, mrmr_trace=True)
    params = dict(conditional=["a", "cat"], config=cfg, device="cpu", top_k=5)
    calls = []
    real = information.tables

    def track(*args, **kwargs):
        calls.append(len(args[0]))
        return real(*args, **kwargs)

    monkeypatch.setattr(information, "tables", track)
    multi = ms.select(frame, y, method=list(order), **params)
    joint = sum(calls)
    calls.clear()
    for method in order:
        single = ms.select(frame, y, method=method, **params)
        part = multi.loc[multi.method == method, single.columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(part, single, check_exact=True, check_dtype=False)
    assert joint < sum(calls)


@pytest.mark.parametrize("size", [19, 92, 503, 6005])
def test_one_order_two_missing_conventions(size):
    rng = np.random.default_rng(size)
    flag = rng.integers(2, size=size).astype(bool)
    x = pd.DataFrame(
        dict(
            flag=flag,
            continuous=rng.normal(size=size),
            count=rng.integers(-2, 3, size=size).astype(float),
            empty=np.nan,
            category=rng.choice(["X", "Y"], size),
            grade=pd.Categorical(rng.choice(["one", "two", None], size), ordered=True),
        )
    )
    x.loc[::4, "count"] = np.nan
    x.loc[::5, "continuous"] = np.inf
    y = rng.binomial(1, 0.2, size=size)
    methods = ["raw_ap", "ks", "xi", "raw_pr_auc", "cvm", "raw_roc_auc"]
    combined = ms.select(x, y, method=methods, device="cpu")
    for name in methods:
        single = ms.select(x, y, method=name, device="cpu")
        cols = ["rank", "feature", "method", "metric", "score", "reason", "n_scored", "selected"]
        pd.testing.assert_frame_equal(
            single[cols],
            combined.loc[combined.method == name, cols].reset_index(drop=True),
            check_exact=True,
        )


@pytest.mark.parametrize("special", [np.nan, 3.25, 1e15, -3, 0, 3])
def test_short_grid_declines_fractional_tail(special):
    rng = np.random.default_rng(42)
    x = rng.integers(-4, 5, size=8193).astype(float)
    x[-1] = special
    y = rng.integers(0, 2, size=len(x))
    if np.isnan(special):
        x[-1] = np.median(x[:-1]) + 0.5
    p, n = grouped_scores(x, y)
    assert list(p) == [y[x == v].sum() for v in np.unique(x)]
    assert list(n) == [(1 - y[x == v]).sum() for v in np.unique(x)]


def test_single_order_per_column_on_cpu(monkeypatch):
    from mifsift import direct

    rng = np.random.default_rng(726)
    x = pd.DataFrame(rng.normal(size=(5000, 10)))
    x.loc[3::19, 0] = np.nan
    target = rng.integers(0, 2, size=len(x))
    original = direct.grouped_scores
    calls = []

    def count(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(direct, "grouped_scores", count)

    def forbid(*args):
        pytest.fail("the ordered family sorted a second time")

    monkeypatch.setattr("mifsift.api.ordered_scores", forbid)
    ms.select(x, target, method=["xi", "cvm", "ks", "raw_ap", "raw_roc_auc"], device="cpu")
    assert len(calls) == 10
