"""Public behavior and independent numerical references for the two CPU filters."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.metrics import mutual_info_score

from mifsift import Config, recommend, select

METHODS = ["sklearn_mi", "anova"]


def mixed(n=420):
    rng = np.random.default_rng(16)
    y = rng.binomial(1, 0.15, n)
    frame = pd.DataFrame(
        {
            "raw": rng.normal(size=n) + y,
            "tag": rng.choice(["low", "medium", "high"], n),
            "ties": np.round(rng.normal(size=n) + y, 1),
            "code": rng.integers(0, 5, n),
        }
    )
    return frame, y


def test_sklearn_equivalence_on_benchmark_representation():
    df, y = mixed()
    result = select(df, y, method=METHODS, device="cpu", categorical=["code"])
    assert set(result.device) == {"cpu"} and set(result.conditioning) == {"marginal"}
    discrete = np.array([False, True, False, True])
    x = np.column_stack(
        [pd.factorize(df[c])[0] if discrete[j] else df[c].values for j, c in enumerate(df)]
    )
    expected = mutual_info_classif(x, y, discrete_features=discrete, random_state=42)
    mi = result.query("method == 'sklearn_mi'").set_index("feature").loc[df.columns]
    np.testing.assert_allclose(mi.mi, expected, atol=1e-14)
    np.testing.assert_allclose(mi.score, expected / stats.entropy(np.bincount(y)), atol=1e-14)
    f = result.query("method == 'anova'").set_index("feature")
    for j, c in enumerate(df):
        matrix = pd.get_dummies(df[c], dtype=float) if discrete[j] else df[[c]]
        ref = max(f_classif(matrix, y)[0])
        assert f.loc[c, "f_statistic"] == pytest.approx(ref)
        assert f.loc[c, "score"] == pytest.approx(ref / (ref + len(y) - 2))


def test_conditional_anova_vs_nested_regressions_and_conditional_knn():
    rng = np.random.default_rng(20)
    z = np.repeat([0, 1, 2], [40, 100, 160])
    y = rng.binomial(1, 0.2 + z * 0.3)
    x = 2 * z + 0.75 * y + rng.normal(size=len(z))
    df = pd.DataFrame(dict(x=x, z=z, fixed=(z + 1) / 10))
    out = select(df, y, conditional="z", method=METHODS, p_value=True, n_bootstrap=9, device="cpu")
    assert out.conditioning.eq("joint_bins").all() and out.strata.eq(3).all()
    assert out.loc[out.feature == "fixed", "score"].eq(0).all()

    def rss(group):
        a = pd.get_dummies(group, dtype=float).values
        r = x - a @ np.linalg.lstsq(a, x, rcond=None)[0]
        return r @ r

    base, full = rss(z), rss(2 * z + y)
    ref = ((base - full) / 3) / (full / (len(y) - 6))
    row = out.query("method == 'anova' and feature == 'x'").iloc[0]
    assert row.f_statistic == pytest.approx(ref)
    assert row.p_value == pytest.approx(stats.f.sf(ref, 3, len(y) - 6))
    expected = 0.0
    hy = 0.0
    for level in range(3):
        g = z == level
        expected += g.mean() * mutual_info_classif(x[g, None], y[g], random_state=42)[0]
        hy += g.mean() * stats.entropy(np.bincount(y[g]))
    row = out.query("method == 'sklearn_mi' and feature == 'x'").iloc[0]
    assert row.score == pytest.approx(expected / hy)


def test_nominal_permutations_reselect_the_maximum_and_missing_is_a_level():
    df, y = mixed(160)
    df.loc[::7, "tag"] = None
    levels = pd.factorize(df.tag, use_na_sentinel=False)[0]
    indicators = pd.get_dummies(levels, dtype=float)
    kw = dict(method=METHODS, device="cpu", p_value=True, n_bootstrap=19, random_state=9)
    out = select(df, y, features=["tag"], **kw).set_index("method")
    rng = np.random.default_rng(9)
    f = max(f_classif(indicators, y)[0])
    exceed = 0
    for _ in range(19):
        exceed += max(f_classif(indicators, rng.permutation(y))[0]) >= f - 1e-10
        for label in (0, 1):
            ids = np.flatnonzero(y == label)
            rng.choice(ids, len(ids))
    assert out.loc["anova", "p_value"] == pytest.approx((exceed + 1) / 20)
    assert out.loc["anova", "p_method"] == "permutation_max_f"
    assert out.loc["sklearn_mi", "mi"] == pytest.approx(mutual_info_score(y, levels))


def test_multiclass_risk_bins_and_sparse_fallback():
    x = np.arange(60, dtype=float)
    x[1] = np.nan
    y = np.tile([0, 1, 2], 20)
    kw = dict(method=METHODS, device="cpu")
    a = select(x[:, None], y, **kw)
    assert a.score.notna().all() and "p_value" not in a
    assert a.query("method == 'anova'").df_between.item() == 2
    sparse = np.zeros_like(y)
    sparse[-1] = 1
    r = select(x[:, None], sparse, **kw, p_value=True, n_bootstrap=9)
    assert r.query("method == 'sklearn_mi'").mi_fallback_strata.item() == 1
    assert np.isfinite(r.p_value).all()
    risk = select(
        x[:, None], y > 0, baseline=np.arange(len(y)) % 2, config=Config(conditioning="risk"), **kw
    )
    assert risk.conditioning.eq("external_risk_bins").all()


def test_constant_perfect_null_and_fdr():
    df, y = mixed(300)
    df["blank"] = np.nan
    df["perfect"] = y
    kw = dict(method=METHODS, device="cpu", categorical=["code"], n_bootstrap=9)
    out = select(df, y, p_value=True, **kw)
    assert out.q_value.between(0, 1).all()
    assert (out.ci_low <= out.score).all() and (out.ci_high >= out.score).all()
    assert out[out.feature == "blank"].p_value.eq(1).all()
    assert out.query("method == 'anova' and feature == 'perfect'").score.item() == 1
    filtered = select(df, y, p_value=True, filter_by_q=True, **kw)
    assert filtered.loc[filtered.selected, "passes_fdr"].all()
    pd.testing.assert_series_equal(out.score, select(df, y, **kw).score)


def test_cpu_dispatch_and_actual_recommendation():
    frame, y = mixed(1000)
    frame["signal"] = 5 * y + np.random.default_rng(90).normal(size=len(y))
    kw = dict(method=METHODS, categorical=["code"])
    rows = select(frame, y, device="cuda:99", **kw)
    assert rows.device.eq("cpu").all() and rows.gpu_count.eq(0).all()
    rec = recommend(frame, y, final_model="boost", top_k=1, device="cpu", **kw)
    assert rec.selected_features == ["signal"]
    assert rec.audit.gain.item() > 0 and set(rec.report.method) == set(METHODS)


def test_anova_stable_tie_for_affine_binary_copies():
    y = np.tile([0, 0, 0, 1, 0, 1, 1], 120)
    flag = np.tile([0, 0, 0, 1, 1, 1, 1], 120)
    df = pd.DataFrame({"first": 1.1 + flag * 0.3, "second": 5191 + flag * 37.1})
    out = select(df, y, method="anova", top_k=1, device="cpu")
    assert out.score.nunique() == 1
    assert out.loc[out.selected, "feature"].tolist() == ["first"]
