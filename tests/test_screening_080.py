"""Independent references for the 0.8 selectors and budgets."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from mifsift import Config, quick_select, select
from mifsift.data import sample_rows


def problem():
    rng = np.random.default_rng(312)
    x = pd.DataFrame(rng.normal(size=(900, 4)), columns=list("abcd"))
    y = (x.a**2 + 0.3 * x.b + rng.normal(size=900) > 2.0).to_numpy(dtype=int)
    return x, y


def test_ks_matches_scipy_and_is_symmetric():
    x, y = problem()
    x["neg"] = -x.a
    table = select(x, y, method="ks", p_value=True, n_bootstrap=19).set_index("feature")
    expected = ks_2samp(x.a[y == 0], x.a[y == 1], method="exact")
    for col in ["a", "neg"]:
        row = table.loc[col]
        assert row.score == pytest.approx(expected.statistic)
        assert row.p_value == pytest.approx(expected.pvalue, abs=1e-20)
        assert row.ci_low <= row.score <= row.ci_high
        assert row.p_method == "ks_2samp_exact" and row.resamples == 0


def test_ks_tied_missing_nominal_and_conditioned():
    x, y = problem()
    x["z"] = np.repeat(["p", "q", "pure"], [350, 450, 100])
    y[-100:] = 0
    x.loc[::4, "a"] = np.nan
    x["o"] = pd.Categorical(np.where(x.b > 0, "h", "l"), categories=["l", "h"], ordered=True)
    x["unordered"] = x.o.astype(object)
    opt = dict(conditional=["z"], method="ks", p_value=True, n_bootstrap=39)
    t = select(x, y, **opt).set_index("feature")
    row = t.loc["a"]
    a = x.a.fillna(-np.inf).to_numpy()
    expected = 0
    for level in ["p", "q"]:
        idx = (x.z == level).to_numpy()
        expected += idx.sum() / 800 * ks_2samp(a[idx & (y == 0)], a[idx & (y == 1)]).statistic
    assert row.score == pytest.approx(expected)
    assert row.strata == 2 and row.n_scored == 800 and row.resamples == 39
    assert row.p_method == "within_stratum_ks_permutation"
    assert 0 < row.p_value <= row.q_value <= 1
    assert np.isfinite(t.loc["o", "score"])
    assert t.loc["unordered", "reason"] == "unordered_category"
    pd.testing.assert_frame_equal(t, select(x, y, **opt).set_index("feature"))
    x["z"] = y.astype(str)
    out = select(x, y, **opt)
    assert not out.selected.any() and out.score.isna().all()


def test_permutation_matches_independent_refit_and_metric_average():
    x, y = problem()
    tr = np.arange(600)
    va = np.arange(600, 900)
    res = select(
        x, y, method="permutation", cv=[(tr, va)], metric="ap", p_value=True, n_bootstrap=19
    )
    arr = x.to_numpy(dtype=np.float32)
    clf = HistGradientBoostingClassifier(
        max_depth=3,
        max_iter=24,
        learning_rate=0.12,
        l2_regularization=5,
        min_samples_leaf=20,
        categorical_features=[False] * 4,
        early_stopping=False,
        random_state=42,
    )
    with threadpool_limits(limits=2):
        clf.fit(arr[tr], y[tr])

        def score(a):
            return average_precision_score(y[va], clf.predict_proba(a)[:, 1])

        rng = np.random.default_rng(42)
        full = score(arr[va])
        for j, c in enumerate(x):
            values = []
            for _ in range(3):
                valid = arr[va]
                valid[:, j] = valid[rng.permutation(len(va)), j]
                values.append(score(valid))
            row = res.set_index("feature").loc[c]
            assert row.score == pytest.approx(full - np.mean(values), abs=1e-12)
            assert row.batch_delta_ap == pytest.approx(full - y[va].mean())
            assert row.permutation_std == pytest.approx(np.std(values))
            assert row.n_scored == 300 and 0 <= row.p_value <= row.q_value <= 1
    assert res.feature.iloc[0] == "a" and res.selected.iloc[0]


def test_permutation_groups_category_block_and_preserves_input():
    x, y = problem()
    x["category"] = pd.cut(x.pop("a"), [-np.inf, -1, 1, np.inf], labels=["l", "m", "h"])
    x.loc[::15, "category"] = np.nan
    original = x.copy(deep=True)
    out = select(
        x,
        y,
        method="permutation",
        baseline=x.b.to_numpy(),
        features=["c", "category"],
        config=Config(cat_encoding="onehot", cat_order="random", repeats=1),
        cv=2,
    )
    assert out.feature.iloc[0] == "category" and out.encoded_columns.iloc[0] >= 3
    assert out.conditioning.eq("external_calibrated").all()
    assert out.permutation_std.eq(0.0).all()
    assert out.encoder.iloc[0] == "onehot" and out.n_scored.eq(len(x)).all()
    pd.testing.assert_frame_equal(x, original)


def test_multiclass_limits():
    x, y = problem()
    labels = y + (x.b > 0).to_numpy(dtype=int)
    t = select(x, labels, method="permutation")
    assert np.isfinite(t.score).all() and t.metric.eq("delta_logloss").all()
    for name in ["ks", "permutation"]:
        with pytest.raises(ValueError, match="Multiclass"):
            select(x, labels, method=name, metric="ap")
    with pytest.raises(ValueError, match="class"):
        select(x, labels, method="sklearn_mi", config=Config(classic_max_rows=2))


@pytest.mark.parametrize("counts,limit", [([1, 1000, 2, 1], 4), ([20, 1], 10), ([9, 7, 5], 16)])
def test_sampling_is_ordered_and_does_not_drop_rare_classes(counts, limit):
    y = np.repeat(np.arange(len(counts)), counts)
    rows = sample_rows(y, limit, np.random.default_rng(42))
    assert np.all(np.diff(rows) > 0) and len(rows) == limit
    assert set(y[rows]) == set(y)


def test_auto_defaults_and_strict_budget():
    x, y = problem()
    auto = quick_select(x, y, classic_max_rows=150, return_report=True, device="cpu")
    assert auto.audit.strategy.item() == "auto" and auto.audit.budget.item() == 7
    sizes = auto.report.groupby("method").n_scored.first().to_dict()
    assert sizes == dict(
        mi=540, anova=540, sklearn_mi=150, extra_trees=150, jmi=540, mrmr=540, hellinger=540
    )
    assert auto.audit.n_subsets_evaluated.item() <= 8
    for mode, count in [("tournament", 5), ("auto", 4)]:
        r = quick_select(
            x,
            y,
            device="cpu",
            return_report=True,
            strategy=mode,
            budget=4 if mode == "auto" else None,
            classic_max_rows=None,
        )
        assert r.report.n_scored.eq(540).all()
        assert r.report.method.nunique() == count == r.audit.budget.item()
    with pytest.raises(ValueError, match="classic_max_rows"):
        quick_select(x, y, classic_max_rows=True)


def test_cache_no_cross_talk_and_validation_targets_locked():
    x, y = problem()
    x["z"] = np.where(x.b > 0, "p", "q")
    methods = ["anova", "mi", "jmi", "mrmr", "extra_trees", "sklearn_mi", "ks"]
    kw = dict(conditional=["z"], device="cpu", top_k=3, config=Config(classic_max_rows=193))
    many = select(x, y, method=methods, **kw)
    for name in methods:
        one = select(x, y, method=name, **kw)
        t = many[many.method == name]
        assert one.feature.tolist() == t.feature.tolist()
        np.testing.assert_allclose(one.score, t.score, atol=1e-12)
    opts = dict(return_report=True, device="cpu", classic_max_rows=193, on_failure="reject")
    a = quick_select(x, y, **opts)
    y[-180:] = y[-180:][::-1]
    b = quick_select(x, y, **opts)
    assert a.selected_features == b.selected_features
    pd.testing.assert_frame_equal(a.report, b.report)


@pytest.mark.parametrize("events", [1, 2])
def test_perfect_separation_with_rare_class_does_not_get_zero_p(events):
    from math import comb

    n = 10001
    x = np.arange(n)
    row = select(x[:, None], (x >= n - events).astype(int), method="ks", p_value=True).iloc[0]
    assert row.score == 1.0 and row.p_value == pytest.approx(2 / comb(n, events), rel=1e-8)
    assert row.p_method == "ks_2samp_exact"


def test_risk_bins_never_fit_unused_rows():
    x = np.tile(np.linspace(0, 1, 100), 50)
    df = pd.DataFrame(dict(x=x, z=0, c=np.where(x < 0.5, "l", "h")))
    y = (x > 0.5).astype(int)
    opts = dict(
        method=["mi", "chi2", "hellinger", "pair_mi"],
        features=["x", "c"],
        conditional=["z"],
        cv=[(np.arange(500), np.arange(500, 1000))],
        config=Config(conditioning="risk", bins=4, max_categories=3),
        device="cpu",
    )
    a = select(df, y, **opts)
    df.loc[1000:, "x"] = np.arange(4000) + 100
    df.loc[1000:, "c"] = np.tile(["outside1", "outside2"], 2000)
    b = select(df, y, **opts)
    assert a.n_scored.eq(500).all()
    assert a.loc[a.method == "mi", "score"].min() > 0.99
    np.testing.assert_allclose(a.score, b.score, equal_nan=True)


def test_paired_switch_cost_on_tune_only():
    x, y = problem()
    opts = dict(return_report=True, device="cpu", on_failure="reject")
    r = quick_select(x, y, **opts)
    t = r.overview
    assert t.reference_method.nunique() == 1
    assert t.switch_blocks.between(2, 5).all()
    assert t.switch_se.ge(0).all()
    assert t.loc[~t.method.isin(["extra_trees", "sklearn_mi"]), "switch_se"].eq(0.0).all()
    np.testing.assert_allclose(t.gain - t.switch_se, t.penalized_gain)
    assert t.winner.sum() == 1
    assert t.loc[t.winner, "penalized_gain"].item() == pytest.approx(
        t.loc[t.switch_allowed, "penalized_gain"].max()
    )


def test_one_window_cannot_replace_the_reference_when_replication_requested():
    x, y = problem()
    y[540:720] = 0
    y[545:551] = 1
    opts = dict(return_report=True, device="cpu", on_failure="reject")
    report = quick_select(x, y, **opts)
    assert report.audit.winner.item() == report.overview.reference_method.iloc[0]
    assert set(report.overview.loc[~report.overview.switch_allowed, "method"]) == {
        "extra_trees",
        "sklearn_mi",
    }
    assert quick_select(x, y, **opts, time_windows=1).overview.switch_allowed.all()


def test_only_confirmed_switches_on_ordered_data():
    x, y = problem()
    t = quick_select(x, y, return_report=True, device="cpu", on_failure="reject").overview
    core = t[t.method == t.reference_method].window_gains.item()
    assert len(core) > 1
    for _, r in t[t.method.isin(["extra_trees", "sklearn_mi"])].iterrows():
        assert r.switch_allowed == all(new >= old - 1e-12 for new, old in zip(r.window_gains, core))


@pytest.mark.parametrize("ties", [True, False])
def test_fast_ap_is_identical_including_ties(ties):
    from mifsift.metrics import ap_only, ranking

    x, y = problem()
    s = x.a.round().to_numpy() if ties else x.a.to_numpy()
    assert ap_only(y, s) == ranking(y, s, Config())["ap"]
    assert ap_only(y, s) == pytest.approx(average_precision_score(y, s))


def test_empty_core_still_has_complete_audit_columns():
    x, y = problem()
    x[:] = 0
    r = quick_select(x, y, device="cpu", return_report=True, on_failure="reject")
    assert r.features_to_add == []
    for table in (r.search, r.overview):
        assert table.reference_method.isna().all()
        assert table.switch_allowed.all() and table.switch_se.eq(0.0).all()
