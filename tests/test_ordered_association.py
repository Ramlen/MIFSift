"""Definition-based references for the ordered and class-contrast screens."""

from itertools import permutations, product

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import jensenshannon

import mifsift as ms
from mifsift.association import effects
from mifsift.kolmogorov import _scores


def _exhaust(x, y):
    # Literal average over all random tie-breaks in the definition of xi.
    blocks = [tuple(permutations(np.flatnonzero(x == a))) for a in np.unique(x)]
    values = []
    for order in product(*blocks):
        ranks = (y[:, None] <= y[np.concatenate(order)]).sum(axis=0)
        upper = (y[:, None] >= y[None, :]).sum(axis=0)
        den = 2 * np.sum(upper * (len(y) - upper))
        values.append(1 - len(y) * np.abs(np.diff(ranks)).sum() / den)
    return np.mean(values)


@pytest.mark.parametrize("seed", range(6))
def test_xi_matches_all_within_tie_permutations_and_cvm_literal_cdf(seed):
    rng = np.random.default_rng(seed)
    x = rng.permutation([1, 1, 1, 3, 3, 4, 5, 5])
    y = rng.permutation([0, 1, 0, 1, 0, 0, 1, 0])
    table = ms.select(x[:, None], y, method=["xi", "cvm", "ks"]).set_index("method")
    assert table.loc["xi", "score"] == pytest.approx(_exhaust(x, y))
    gaps = []
    for a in x:
        for comparison in (np.less, np.less_equal):
            gaps.append((comparison(x[y == 1], a).mean() - comparison(x[y == 0], a).mean()) ** 2)
    assert table.loc["cvm", "score"] == pytest.approx(np.mean(gaps))
    reverse = ms.select(-x[:, None], y, method=["xi", "cvm", "ks"]).set_index("method")
    np.testing.assert_allclose(table.score, reverse.score, atol=1e-14)


def test_xi_can_be_negative_and_constant_is_zero():
    y = np.arange(60) % 2
    table = ms.select(
        pd.DataFrame({"n": np.arange(60), "c": 1}), y, method="xi", p_value=True, n_bootstrap=37
    ).set_index("feature")
    assert -1 < table.loc["n", "score"] < -0.95
    assert table.loc["c", "score"] == 0
    assert table.loc["c", "p_value"] == 1
    assert not table.selected.any()


@pytest.mark.parametrize("method", ["xi", "cvm"])
def test_ordered_scores_conditional_weights_and_missing(method):
    rng = np.random.default_rng(591)
    x = rng.normal(size=606)
    x[::13] = np.nan
    frame = pd.DataFrame(dict(x=x, z=np.repeat(["u", "v", "w"], [299, 201, 106])))
    frame["cat"] = np.where(x > 0, "up", "low")
    frame["ordered"] = pd.Categorical(frame.cat, ordered=True)
    y = (np.abs(x) > 1).astype(int)
    y[500:] = 0
    result = ms.select(
        frame, y, conditional=["z"], method=method, p_value=True, n_bootstrap=99, filter_by_q=True
    ).set_index("feature")
    a = frame.iloc[:500]
    reference = 0.0
    for name in ("u", "v"):
        sel = a.z == name
        reference += (
            sel.sum()
            / 500
            * ms.select(a.loc[sel, ["x"]], y[:500][sel], method=method).score.iloc[0]
        )
    assert result.loc["x", "score"] == pytest.approx(reference)
    assert result.loc["x", "n_scored"] == 500
    assert np.isfinite(result.loc["ordered", "score"])
    assert result.loc["cat", "reason"] == "unordered_category"
    assert np.isnan(result.loc["cat", "p_value"])
    assert result.loc["x", "ci_low"] <= reference <= result.loc["x", "ci_high"]


def test_ordered_and_nominal_fixed_margin_inference():
    rng = np.random.default_rng(731)
    x = rng.normal(size=2500)
    y = (np.abs(x) > 1.35).astype(int)
    args = dict(
        method=["xi", "ks", "cvm", "iv", "balanced_js"],
        p_value=True,
        filter_by_q=True,
        n_bootstrap=69,
    )
    report = ms.select(x[:, None], y, **args).set_index("method")
    assert report.selected.all()
    assert report.loc["xi", "score"] > 0.99
    assert report.loc["xi", "ci_method"] == "mcdiarmid_mean_sample_xi"
    assert (
        report.loc["iv", "score"] > 1 and report.loc["iv", "ci_high"] >= report.loc["iv", "score"]
    )
    assert report.loc["iv", "p_method"] == "fixed_margin_monte_carlo"
    for m in report.index:
        row = ms.select(x[:, None], y, **{**args, "method": m}).iloc[0]
        np.testing.assert_allclose(
            report.loc[m, ["score", "p_value", "ci_low", "ci_high"]].astype(float),
            row[["score", "p_value", "ci_low", "ci_high"]].astype(float),
        )


@pytest.mark.parametrize("method", ["xi", "cvm", "iv", "balanced_js"])
def test_effects_require_binary_y(method):
    with pytest.raises(ValueError, match="Multiclass"):
        ms.select(np.arange(90)[:, None], np.arange(90) % 3, method=method)
    if method in ("iv", "balanced_js"):
        with pytest.raises(ValueError, match="binary"):
            ms.select_stream(np.arange(90)[:, None], np.arange(90) % 3, method=method)


def test_iv_balanced_js_references_active_levels_and_pure_strata():
    table = np.array([[75, 0], [10, 25], [40, 70], [0, 9]])
    p, q = (table / table.sum(0)).T
    js = jensenshannon(p, q, base=2) ** 2
    pos, neg = ((table + 0.5) / (table.sum(0) + 2)).T
    iv = np.sum((pos - neg) * np.log(pos / neg))
    cube = np.zeros((1, 2, 23, 2), dtype=int)
    cube[0, 0, [1, 3, 10, 19]] = table
    cube[0, 1, 0, 0] = 30
    result = effects(cube, ["iv", "balanced_js"])
    w = table.sum() / (table.sum() + 30)
    assert result["iv"][1][0] == pytest.approx(w * iv)
    assert result["balanced_js"][1][0] == pytest.approx(w * js)
    cube[0, 1] = 0
    cube[..., 1] *= 17
    assert effects(cube, ["balanced_js"])["balanced_js"][1][0] == pytest.approx(js)


def test_batch_stream_agree_for_new_effects():
    rng = np.random.default_rng(19)
    frame = pd.DataFrame(
        {
            "x": rng.normal(size=1937),
            "c": rng.choice([None, "m", "f"], 1937),
            "z": rng.integers(3, size=1937),
        }
    )
    frame["target"] = ((frame.x > 1.3) | (frame.c == "m")).astype(int)
    options = dict(method=["iv", "balanced_js", "mi"], conditional=["z"], device="cpu")
    batch = ms.select(frame, "target", **options)
    stream = ms.select_stream(
        lambda: (frame.iloc[i : i + 127] for i in range(0, len(frame), 127)),
        "target",
        batch_size=61,
        **options,
    )
    batch = batch.set_index(["method", "feature"])
    stream = stream.set_index(["method", "feature"])
    np.testing.assert_allclose(batch.score.sort_index(), stream.score.sort_index(), atol=1e-12)


def test_change_one_score_lipschitz_xi_including_ties():
    rng = np.random.default_rng(117)
    for _ in range(100):
        x = rng.integers(4, size=31)
        y = rng.permutation(np.arange(31) < 6)

        def value(t, y=y):
            order = np.argsort(t)
            sizes = np.unique(t, return_counts=True)[1]
            return _scores(y[order], np.cumsum(sizes) - 1, sizes, 6, ["xi"])["xi"]

        old = value(x)
        x[rng.integers(len(x))] = rng.integers(-2, 6)
        assert abs(old - value(x)) <= 31 / (6 * 25) + 1e-13


@pytest.mark.parametrize(
    "dtype,offset", [("uint64", 2**63 + 32), ("Int64", -(2**60)), ("UInt64", 2**63 + 32)]
)
@pytest.mark.parametrize("with_ties", [True, False])
def test_large_integer_order_keeps_distinct_scores(dtype, offset, with_ties):
    raw = [0, 1, 1, 2, 2, 3] * 160 if with_ties else list(range(960))
    y = (np.asarray(raw) > np.mean(raw)).astype(int)
    a = pd.Series([offset + i for i in raw], dtype=dtype)
    b = pd.Series(raw, dtype=dtype)
    if dtype[0].isupper():
        a.iloc[::13] = pd.NA
        b.iloc[::13] = pd.NA
    methods = ["raw_roc_auc", "raw_ap", "ks", "xi", "cvm", "mi"]

    def rank(series):
        frame = pd.DataFrame({"n": series})
        return ms.select(frame, y, method=methods, device="cpu").set_index("method")

    expected = rank(b)
    got = rank(a)
    assert not got.constant.any()
    np.testing.assert_array_equal(got.score, expected.score)
    assert got.loc["raw_roc_auc", "score"] > 0.95


def test_direct_median_avoids_overflow_at_large_scales():
    x = pd.DataFrame({"x": [1e308, 1e308, 1.3e308, 1.3e308, np.nan, np.nan]})
    y = [0, 0, 1, 1, 0, 1]
    methods = ["raw_roc_auc", "ks", "xi", "cvm"]
    with np.errstate(over="raise"):
        actual = ms.select(x, y, method=methods)
    expected = ms.select(x / 1e308, y, method=methods)
    np.testing.assert_allclose(actual.score, expected.score)
