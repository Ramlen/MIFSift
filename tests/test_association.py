import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.metrics import mutual_info_score

from mifsift import Config, select
from mifsift.association import _null_tables


def expand(table):
    x, y = np.indices(table.shape)
    return np.repeat(x.flatten(), table.flatten()), np.repeat(y.flatten(), table.flatten())


METHODS = ["chi2", "g_test", "hellinger"]


def test_dense_references_for_all_three():
    table = np.array([[75, 25], [40, 60], [55, 45]])
    x, y = expand(table)
    r = select(x[:, None], y, method=METHODS, p_value=True, n_bootstrap=49, device="cpu").set_index(
        "method"
    )
    stat, p, df, _ = stats.chi2_contingency(table, correction=False)
    g, pg, _, _ = stats.chi2_contingency(table, correction=False, lambda_="log-likelihood")
    assert r.loc["chi2", "chi2"] == pytest.approx(stat)
    assert r.loc["chi2", "p_value"] == pytest.approx(p)
    assert r.loc["chi2", "degrees_of_freedom"] == df
    assert r.loc["chi2", "cramers_v"] == pytest.approx(stats.contingency.association(table))
    n = table.sum()
    assert r.loc["chi2", "score"] == pytest.approx(
        np.sqrt((stat / n - 2 / (n - 1)) / (1 - 1 / (n - 1)))
    )
    assert r.loc["g_test", "g_statistic"] == pytest.approx(g)
    assert r.loc["g_test", "p_value"] == pytest.approx(pg)
    assert r.loc["g_test", "score"] == pytest.approx(
        mutual_info_score(x, y) / stats.entropy(table.sum(0))
    )
    a, b = np.sqrt(table / table.sum(0)).T
    assert r.loc["hellinger", "score"] == pytest.approx(np.linalg.norm(a - b) / np.sqrt(2))
    assert r.loc["hellinger", "p_method"] == "fixed_margin_monte_carlo"
    assert r.ci_low.between(0, 1).all() and (r.ci_high >= r.ci_low).all()
    assert r.q_value.between(0, 1).all()


def test_conditional_independence_and_missing_bucket():
    z = np.repeat([0, 1], 100)
    x = np.repeat(["a", "b"], 100).astype(object)
    x[:10] = None
    y = np.r_[np.tile([1] + 9 * [0], 10), np.tile([0] + 9 * [1], 10)]
    frame = pd.DataFrame({"x": x, "z": z})
    marginal = select(frame, y, ["x"], method=METHODS, device="cpu")
    cond = select(
        frame,
        y,
        ["x"],
        conditional=["z"],
        method=METHODS,
        p_value=True,
        n_bootstrap=39,
        device="cpu",
    )
    assert marginal.score.min() > 0.4 and cond.score.max() < 1e-10
    assert cond.strata.eq(2).all() and cond.missing_rate.eq(0.05).all()


def test_sparse_mc_with_inactive_levels_and_fixed_margins():
    a = np.array([[[0, 0], [90, 1], [0, 2], [9, 0]], [[1, 0], [0, 0], [9, 0], [9, 0]]])
    draws = next(_null_tables(a, np.random.default_rng(0), 11))
    for axis in (1, 2):
        np.testing.assert_array_equal(draws.sum(axis + 1), np.tile(a.sum(axis), (11, 1, 1)))
    xx, yy = expand(a[0])
    kw = dict(method=METHODS, p_value=True, n_bootstrap=39, device="cpu")
    r = select(xx[:, None], yy, **kw)
    assert r.sparse_table.all() and r.p_method.eq("fixed_margin_monte_carlo").all()
    assert r.p_value.ge(1 / 40).all()
    pd.testing.assert_frame_equal(r, select(xx[:, None], yy, **kw))


def test_exact_small_degenerate_and_alias():
    tab = np.array([[2, 1], [0, 6]])
    x, y = expand(tab)
    frame = pd.DataFrame({"a": x, "flat": 1})
    r = select(
        frame,
        y,
        method=["cramers_v", "g_test", "hellinger"],
        p_value=True,
        n_bootstrap=19,
        device="cpu",
    )
    assert np.allclose(r.loc[r.feature == "a", "p_value"], stats.fisher_exact(tab).pvalue)
    assert r.loc[r.feature == "flat", "p_value"].eq(1).all()
    assert r.loc[r.feature == "flat", "score"].eq(0).all()
    assert "chi2" in set(r.method)


def test_multiclass_and_no_inference():
    x, y = expand(np.array([[120, 10, 10], [10, 120, 10], [10, 10, 120]]))
    r = select(x[:, None], y, method=["chi2", "g_test"], device="cpu", config=Config(bins=4))
    assert np.isfinite(r.score).all() and "p_value" not in r
    with pytest.raises(ValueError, match="Multiclass"):
        select(x[:, None], y, method="hellinger", device="cpu")
