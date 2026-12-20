"""Statistical regression cases for the public selector and its shared reductions."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from mifsift import Config, select
from mifsift.data import Data
from mifsift.information import Screen


def test_categorical_correlations_in_uint8_risk_bins():
    frame = pd.DataFrame(
        dict(
            shop=["a", "a", "b", "b"] * 8,
            score=np.repeat([0.0, 1.0], 16),
            event=([1, 0, 0, 0] * 4 + [1, 1, 1, 0] * 4),
        )
    )
    out = select(
        frame,
        "event",
        baseline="score",
        method=["stats", "pearson", "spearman", "kendall"],
        config=Config(conditioning="risk"),
        p_value=True,
        n_bootstrap=7,
        device="cpu",
    )
    y = frame.event
    fitted = frame.groupby(["score", "shop"]).event.transform("mean")
    base = frame.groupby("score").event.transform("mean")
    ref = np.linalg.norm(fitted - base) / np.linalg.norm(y - base)
    assert out.conditioning.eq("external_risk_bins").all()
    np.testing.assert_allclose(out.eta, ref)
    np.testing.assert_allclose(out.loc[out.metric == "eta", "score"], ref)
    assert out.p_value.between(0, 1).all()


@pytest.mark.parametrize("scale,shift", [(1.0, 1e15), (1e-280, 0), (1e280, 0)])
def test_pearson_invariance_under_affine_scaling(scale, shift):
    x = np.arange(60, dtype=float)
    y = np.tile([0, 1, 0, 0, 0], 12)
    y[-8:] = 1
    r = select(
        np.column_stack((x, x * scale + shift)),
        y,
        method="pearson",
        device="cpu",
        p_value=True,
        n_bootstrap=13,
    ).set_index("feature")
    for field in ("pearson", "p_value", "ci_low", "ci_high"):
        assert r.loc[0, field] == pytest.approx(r.loc[1, field], abs=1e-12)


def test_one_informative_binary_stratum_uses_fisher():
    x = np.array([0, 0, 1, 1, 1, 1, 1, 1, 0, 0])
    y = np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 0])
    z = np.r_[np.zeros(8), np.ones(2)]
    r = select(
        np.column_stack([x, z]),
        y,
        conditional=[1],
        method=["mi", "chi2", "g_test"],
        p_value=True,
        n_bootstrap=9,
        device="cpu",
    )
    assert r.p_method.eq("fisher_exact").all()
    np.testing.assert_allclose(r.p_value, stats.fisher_exact([[1, 1], [0, 6]]).pvalue)


def test_single_validation_cluster_preserves_unavailable_reason():
    y = np.tile([0, 1], 100)
    split = [(np.arange(100), np.arange(100, 200))]
    r = select(
        y[:, None],
        y,
        method="tree",
        cv=split,
        groups=np.repeat([0, 1], 100),
        p_value=True,
        n_bootstrap=19,
        filter_by_q=True,
        device="cpu",
    ).iloc[0]
    assert r.p_method == "insufficient_resamples" and r.resamples == 0
    assert np.isnan(r.p_value) and np.isnan(r.q_value) and not r.selected
    assert r.reason == "no_test"


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("budget,calls", [(0, 6), (48, 5), (1024, 3)])
def test_shared_tables_are_bounded_and_order_independent(monkeypatch, reverse, budget, calls):
    rng = np.random.default_rng(42)
    x = rng.integers(0, 2, (120, 3))
    y = rng.integers(0, 2, 120)
    methods = ["mi", "chi2", "g_test", "hellinger"]
    if reverse:
        methods.reverse()
    options = dict(method=methods, device="cpu", config=Config(feature_batch_size=1))
    monkeypatch.setattr(Screen, "_cache_bytes", 0)
    expected = select(x, y, **options)
    used = []
    encode = Data.codes

    def track(self, col, **kwargs):
        used.append(col)
        return encode(self, col, **kwargs)

    monkeypatch.setattr(Data, "codes", track)
    monkeypatch.setattr(Screen, "_cache_bytes", budget)
    actual = select(x, y, **options)
    assert len(used) == calls
    pd.testing.assert_frame_equal(actual, expected)


def test_cached_counts_leave_permutations_and_intervals_unchanged(monkeypatch):
    y = np.tile([0, 1, 0, 0, 0, 1], 20)
    x = np.column_stack((y, np.arange(len(y)) % 3, np.arange(len(y)) % 4))
    options = dict(
        method=["chi2", "hellinger", "stats"],
        device="cpu",
        conditional=[2],
        n_permutations=13,
        p_value=True,
        n_bootstrap=13,
    )
    actual = select(x, y, **options)
    monkeypatch.setattr(Screen, "_cache_bytes", 0)
    expected = select(x, y, **options)
    pd.testing.assert_frame_equal(actual, expected)


def test_equal_category_rates_do_not_create_spurious_support():
    y = np.tile([1, 0, 0], 2)
    x = pd.DataFrame({"name": ["a"] * 3 + ["b"] * 3})
    r = select(x, y, method="pearson", p_value=True, n_bootstrap=9, device="cpu").iloc[0]
    assert r.score == 0.0 and not r.selected and r.p_value == 1


@pytest.mark.parametrize("levels", [2, 5, 8000])
def test_grouped_mann_whitney_reuses_ties_without_a_second_sort(monkeypatch, levels):
    rng = np.random.default_rng(413)
    x = rng.integers(0, levels, 8000)
    y = rng.binomial(1, 0.017, len(x))
    x[:4000] = 0
    ref = stats.mannwhitneyu(x[y == 1], x[y == 0], method="asymptotic")

    def unexpected_sort(*args, **kwargs):
        raise AssertionError("Mann-Whitney must reuse the scores already grouped for ROC")

    monkeypatch.setattr(stats, "mannwhitneyu", unexpected_sort)
    result = select(x[:, None], y, method="raw_roc_auc", p_value=True, device="cpu").iloc[0]
    assert result.p_value == pytest.approx(ref.pvalue, abs=1e-14)
    assert result.p_method == "mann_whitney_asymptotic_two_sided"
    assert result.null_score == 0.5
