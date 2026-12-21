"""Partial correlations against explicit least squares and signed rank residuals."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import mifsift as ms

METHODS = ["partial_pearson", "partial_spearman"]


def sample(n=480):
    rng = np.random.default_rng(42)
    z = rng.normal(size=n)
    c = rng.choice(["high", "low", None], size=n)
    y = (rng.normal(size=n) + z > 1).astype(int)
    x = 5 * z - 1.5 * y + 3 * (c == "high") + rng.normal(size=n)
    t = pd.DataFrame(dict(x=x, z=z, c=c, y=y, noise=rng.normal(size=n)))
    t.loc[::19, "x"] = None
    t.loc[::29, "z"] = np.inf
    t.index = np.arange(n) // 2
    return t


def expected(df, a, b, method):
    def column(name):
        x = df[name].to_numpy(dtype=float, copy=True)
        x[~np.isfinite(x)] = np.nan
        x = np.where(np.isnan(x), np.nanmedian(x), x)
        return stats.rankdata(x) if method == "partial_spearman" else x

    z = np.column_stack((np.ones(len(df)), column("z"), df.c.fillna("NA") == "low", df.c.isna()))
    xy = np.column_stack((column(a), column(b)))
    residual = xy - z @ np.linalg.lstsq(z, xy, rcond=None)[0]
    return np.corrcoef(residual.T)[0, 1]


@pytest.mark.parametrize("method", METHODS)
def test_projection_matches_residual_regressions_with_mixed_and_redundant_controls(method):
    t = sample()
    t["copy"] = t.z
    t["constant"] = 1
    original = t.copy(deep=True)
    opt = dict(method=method, conditional=["z", "copy", "constant", "c"], features=["x", "noise"])
    report = ms.select(t, "y", device="cpu", p_value=True, n_bootstrap=37, **opt)
    for _, row in report.iterrows():
        ref = expected(t, row.feature, "y", method)
        assert row[method] == pytest.approx(ref)
        assert row.score == pytest.approx(abs(ref))
        assert row.partial_rank == 3 and row.partial_df == len(t) - 5
        assert row.n_scored == len(t)
        assert 0 <= row.p_value <= row.q_value <= 1
        assert 0 <= row.ci_low <= row.ci_high <= 1
        assert -1 <= row.signed_ci_low <= row.signed_ci_high <= 1
        if method == "partial_pearson":
            stat = abs(ref) * np.sqrt(row.partial_df / (1 - ref * ref))
            assert row.p_value == pytest.approx(2 * stats.t.sf(stat, row.partial_df))
        else:
            assert row.p_value * 38 == pytest.approx(round(row.p_value * 38))
    assert report.iloc[0][method] < 0
    repeat = ms.select(t, "y", device="cpu", p_value=True, n_bootstrap=37, **opt)
    pd.testing.assert_frame_equal(report, repeat)
    edges = ms.dependence_report(t, threshold=0, **opt)
    assert edges.value.item() == pytest.approx(expected(t, "x", "noise", method))
    assert edges.strength.item() == abs(edges.value.item())
    pd.testing.assert_frame_equal(t, original)


@pytest.mark.parametrize("method", METHODS)
def test_no_controls_matches_ordinary_numeric_method(method):
    kw = dict(
        method=[method, method.removeprefix("partial_")],
        features="x",
        p_value=True,
        n_bootstrap=19,
        device="cpu",
    )
    scores = ms.select(sample(), "y", **kw)
    for name in ("score", "p_value", "q_value", "ci_low", "ci_high"):
        assert scores.iloc[0][name] == pytest.approx(scores.iloc[1][name])
    assert scores.iloc[0].partial_rank == 0


def test_controls_can_explain_feature_or_target_and_nominal_candidate_abstains():
    t = sample()
    t["alias"] = -2 * t.z
    t["constant"] = 1
    report = ms.select(
        t, "y", conditional="z", method=METHODS, p_value=True, n_bootstrap=9, device="cpu"
    )
    for col, reason in [
        ("alias", "redundant"),
        ("c", "unordered_category"),
        ("constant", "constant"),
    ]:
        rows = report[report.feature == col]
        assert rows.reason.eq(reason).all()
        assert not rows.selected.any() and rows.q_value.isna().all()
    t["target_copy"] = t.y
    rows = ms.select(t, "y", ["x"], conditional=["target_copy"], method=METHODS, device="cpu")
    assert rows.reason.eq("no_residual_target").all()
    assert rows.score.isna().all()


def test_nearly_saturated_controls_not_scored():
    x = np.arange(3)
    df = pd.DataFrame({"x": x * x, "z": x, "y": [0, 1, 1]})
    r = ms.select(df, "y", conditional="z", method=METHODS, device="cpu")
    assert r.reason.eq("insufficient_df").all()
    assert ms.dependence_report(df, conditional="z", method=METHODS, threshold=0).empty


def test_frozen_margin_is_a_control_only_without_explicit_columns():
    df = sample()
    options = dict(method=METHODS, features=["x"], device="cpu")
    margin = ms.select(df, "y", baseline="noise", **options)
    column = ms.select(df, "y", conditional=["noise"], **options)
    both = ms.select(df, "y", conditional=["noise"], baseline=df.x.fillna(df.x.median()), **options)
    for other in (column, both):
        np.testing.assert_allclose(margin.score, other.score)
        assert other.partial_rank.eq(1).all()


def test_singular_bootstrap_samples_preserve_analytic_test(monkeypatch):
    t = pd.DataFrame(dict(x=[0, 0, 0, 1, 2, 1], z=[0, 1, 0, 0, 0, 1], y=[1, 0, 1, 0, 1, 0]))
    repeated = np.array([0, 0, 0, 1, 1, 1])
    monkeypatch.setattr("mifsift.partial.stratified", lambda y, seed, n: [repeated] * n)
    r = ms.select(t, "y", "x", conditional="z", method=METHODS, p_value=True, n_bootstrap=4)
    assert r.ci_method.eq("insufficient_resamples").all()
    assert r.ci_low.isna().all() and r.resamples.eq(0).all()
    assert np.isfinite(r.iloc[0].p_value) and np.isnan(r.iloc[1].p_value)


def test_pair_controls_do_not_enter_diagnostics_or_hide_marginal_results():
    t = sample().drop(columns="y")
    r = ms.dependence_report(t, conditional=["z", "c"], threshold=0)
    assert set(r.method) == {"pearson", "spearman", "nmi", *METHODS}
    assert set(r.attrs["vif"]) == {"x", "noise"}
    assert r.attrs["conditional"] == ("z", "c")
    assert set(r.left) == {"x"} and set(r.right) == {"noise"}
    with pytest.raises(ValueError, match="conditional"):
        ms.dependence_report(t, method="pearson", conditional="z")
    with pytest.raises(ValueError, match="disjoint"):
        ms.dependence_report(t, features=["z", "x"], conditional=["z"])
    with pytest.raises(MemoryError, match="projection"):
        ms.dependence_report(
            sample(10000),
            conditional=["z", "c"],
            method=METHODS,
            config=ms.Config(pair_memory_mb=1),
        )


def test_pruning_residual_pair_and_protected_columns():
    rng = np.random.default_rng(7)
    a, z = rng.normal(size=(2, 2000))
    df = pd.DataFrame({"x": a + 5 * z, "u": a - 5 * z, "z": z, "y": (a > 0).astype(int)})
    r = ms.prune_redundancy(df, "y", conditional="z", method="partial_pearson")
    assert list(r.feature) == ["x", "u"]
    assert len(r.attrs["edges"]) == 1
    edge = r.attrs["edges"][0]
    assert (edge["left"], edge["right"]) == ("x", "u")
    assert edge["value"] == pytest.approx(1.0)
    assert r.attrs["conditional"] == ("z",)


def test_partial_methods_respect_arrays_order_rare_levels_and_positive_label():
    d = sample().drop(columns="c")
    d["categories"] = np.arange(len(d)) % 100
    opts = dict(
        method=METHODS,
        features=[0],
        conditional=[1, 4],
        categorical=[4],
        config=ms.Config(max_categories=3),
        device="cpu",
        columns="compact",
    )
    normal = ms.select(d.values, 2, **opts)
    flipped = ms.select(d.values, 2, positive_label=0, **opts)
    assert normal.partial_rank.eq(3).all()
    for i, method in enumerate(METHODS):
        assert normal.iloc[i][method] == pytest.approx(-flipped.iloc[i][method])
        assert normal.iloc[i].score == pytest.approx(flipped.iloc[i].score)
