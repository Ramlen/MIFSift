"""Acceptance checks with exact finite-sample reference calculations."""

import itertools
from math import comb

import numpy as np
import pandas as pd
import pytest
from scipy.stats import hypergeom
from sklearn.metrics import average_precision_score

import mifsift as ms


def test_pooled_and_product_null():
    assert ms.nearest_positive_tail(10, 2, 1) == pytest.approx(0.2)
    assert ms.nearest_positive_tail(10, 2, 5) == pytest.approx(7 / 9)
    assert ms.nearest_positive_tail([10, 10], [2, 2], [1, 5]) == pytest.approx(1 - 0.8 * 2 / 9)
    assert ms.nearest_positive_tail(10, 0, 1) == 0
    assert np.isnan(ms.nearest_positive_tail(0, 0, 0))
    assert ms.nearest_positive_tail(1000000000, 1, 1) == pytest.approx(1e-9, abs=1e-19)
    for n in range(1, 12):
        for m, j in itertools.product(range(1, n + 1), range(n + 1)):
            assert ms.nearest_positive_tail(n, j, m) == pytest.approx(hypergeom.sf(0, n, m, j))
    assert ms.nearest_positive_tail(1000000000, 5000, 8000) == pytest.approx(0.03921, abs=1e-5)
    with pytest.raises(ValueError):
        ms.nearest_positive_tail(4, 5, 1)


def test_event_null_duplicate_states_and_methods():
    y = np.repeat([0, 1], 3)
    x = pd.DataFrame(dict(id=np.arange(6), y=y, x=y, z=y))
    many = x.loc[x.index.repeat(2)]

    def test(df, **kwargs):
        return ms.event_tests(df, "y", ["x", "z"], exchangeable=True, n_permutations=1000, **kwargs)

    a = test(x, event_id="id", adjustment="bonferroni")
    b = test(many, event_id="id", adjustment="bonferroni")
    pd.testing.assert_frame_equal(a, b)
    np.testing.assert_allclose(a.p_value, 0.10)
    np.testing.assert_allclose(a.adjusted_p, 0.4)
    assert a.exact.all() and a.permutations.eq(20).all()
    np.testing.assert_allclose(test(many).p_value, 2 / comb(12, 6))
    many = many.reset_index(drop=True)
    many["t"] = np.arange(12)
    many.loc[1, "x"] = 4
    with pytest.raises(ValueError, match="variation"):
        test(many, event_id="id")
    np.testing.assert_allclose(test(many, event_id="id", event_order="t").p_value, 0.1)
    d = ms.event_tests(x, "y", "x", n_permutations=3)
    assert d.p_value.isna().all() and (d["tail"] >= 0.25).all()
    assert d.reject.isna().all()


def test_product_strata_and_unequal_multiplicity():
    df = pd.DataFrame(dict(id=np.arange(8), x=[0, 0, 1, 1] * 2, block=np.repeat([1, 2], 4)))
    df["y"] = df.x
    df = df.loc[df.index.repeat(np.arange(1, 9))]
    r = ms.event_tests(df, "y", "x", strata="block", event_id="id", exchangeable=True)
    np.testing.assert_allclose(r.p_value, 2 / 36)
    assert r.permutations.eq(36).all()
    assert r.adjusted_p.ge(r.p_value).all()
    with pytest.raises(ValueError):
        ms.event_tests(df, "y", "y")


def fixture():
    return pd.DataFrame(
        dict(
            y=np.repeat([0, 1], 20),
            a=[0] * 20 + [1] * 10 + [0] * 10,
            b=[1] * 3 + [0] * 17 + [1] * 20,
        )
    )


@pytest.mark.parametrize(
    "prior,expected", [(0.01, [0.497487437, 0.05362776]), (0.5, [1 / 3, 0.73913043478])]
)
def test_rank_flip(prior, expected):
    a = fixture()
    z = ms.prior_information(a, "y", target_prior=prior, n_bootstrap=80)
    vals = z[z.method == "pearson"].set_index("feature")
    np.testing.assert_allclose(vals.loc[["a", "b"], "score"], expected, atol=1.0e-6)
    assert vals.score.idxmax() == ("a" if prior == 0.01 else "b")
    assert set(vals.class_sizes) == {(20, 20)} and set(vals.raw_prevalence) == {(0.5, 0.5)}
    direct = pd.concat([a.iloc[:20]] * (99 if prior == 0.01 else 1) + [a.iloc[20:]])
    ref = ms.prior_information(direct, "y")
    np.testing.assert_allclose(z.score, ref.score)
    assert (z.ci_low <= z.ci_high).all()


@pytest.mark.parametrize(
    "mode", ["none", "target", "feature", "min", "max", "geometric", "arithmetic"]
)
def test_multi_prior_fixed_conditionals(mode):
    rng = np.random.default_rng(433)
    x = pd.DataFrame(dict(y=np.repeat(["a", "b", "c"], 24), x=rng.integers(0, 4, 72)))
    x.loc[4, "x"] = np.nan
    w = np.repeat([1.0, 2.0, 3.0], 24)
    options = dict(
        target_prior={"a": 0.25, "b": 0.75, "c": 0.0},
        methods=("mi", "pearson", "hellinger", "js", "tv"),
        normalization=mode,
    )
    a = ms.prior_information(x, "y", **options)
    b = ms.prior_information(x, "y", sample_weight=w, **options)
    assert (a.score >= -1e-12).all() and (a.levels == 5).all()
    np.testing.assert_allclose(a.score, b.score)
    with pytest.raises(ValueError):
        ms.prior_information(x, "y", target_prior=[0.0, 1.0])
    assert np.allclose(ms.prior_information(x, "y", target_prior=[0.0, 1.0, 0.0]).score, 0)


def test_information_bound_and_unmatched():
    y = np.tile([0, 1, 0, 1, 0], 500)
    g = y.copy()
    z = np.repeat(np.arange(2500), 1)
    r = ms.information_loss(y, g, z, independent_audit=True).iloc[0]
    assert r.pairs == 0 and r.unmatched == 2500 and r.brier_lower == 0
    z = np.repeat(np.arange(500), 5)
    r = ms.information_loss(y, g, z, independent_audit=True).iloc[0]
    assert r.unmatched == 500 and r.matched_mass == pytest.approx(0.8)
    q = ms.information_loss(
        y, g, z, population_weights=dict.fromkeys(range(500), 0.002), independent_audit=True
    ).iloc[0]
    assert q.matched_mass == pytest.approx(1)
    assert r.observed == pytest.approx(q.observed * 0.8)
    assert ms.information_loss(y, g).brier_lower.isna().all()
    assert ms.information_loss(y, 1 - g, z, independent_audit=True).brier_lower.item() == 0
    with pytest.raises(ValueError):
        ms.information_loss(y, g, z, continuous=True)


def test_matching_bias_and_oracle():
    rng = np.random.default_rng(91)
    x = rng.integers(0, 2, (4000, 2))
    y = x[:, 0] ^ x[:, 1]
    result = ms.information_loss(y, y, x[:, 0], independent_audit=True, prior=0.5).iloc[0]
    assert 0.05 < result.brier_lower < 0.25
    assert result.pearson_lower == pytest.approx(4 * result.brier_lower)
    y = np.arange(10) % 2
    z = np.arange(10) / 10
    q = ms.information_loss(y, y, z, continuous=True, lipschitz=1, independent_audit=True).iloc[0]
    assert q.matching_penalty == pytest.approx(0.005)
    assert q.observed == pytest.approx(0.5)
    exact = ms.information_loss(
        [0, 1], [0.0, 1.0], [0, 0], population_weights={0: 0.1, 1: 0.9}, independent_audit=True
    )
    assert exact.observed.item() == pytest.approx(0.05)
    assert exact.matched_mass.item() == pytest.approx(0.1)


def test_low_fpr_tied_scores_and_frozen_cutoff():
    y = np.array([0, 0, 0, 0, 1, 1, 1])
    s = np.array([1.0, 1.0, 0.0, 0.0, 2.0, 1.0, 0.0])
    a = ms.low_fpr(y, s, grid=[0, 0.25, 0.5, 1], target_prior=0.5)
    np.testing.assert_allclose(a.tpr, [1 / 3, 1 / 3, 2 / 3, 1])
    np.testing.assert_allclose(a.fpr, [0, 0, 0.5, 1])
    np.testing.assert_allclose(
        a.common_ap, average_precision_score(y, s, sample_weight=np.where(y, 4.0, 3.0))
    )
    assert ms.low_fpr(y, s, blocks=y).tpr.isna().all()
    days = pd.date_range("2020", periods=4)
    t = ms.calibrate_cutoff(s[:4], 0.25, available_at=days, cutoff=days[-1])
    assert 1 < t <= 2
    r = ms.audit_cutoff(y, s, t, reference_score=s, reference_threshold=1, independent=True).iloc[0]
    assert r.fpr == 0 and r.fpr_high > 0 and r.paired_gain == pytest.approx(-1 / 3)
    assert ms.audit_cutoff(y, s, t).fpr_low.isna().all()
    with pytest.raises(ValueError):
        ms.calibrate_cutoff([], 1)


def test_paired_contributions():
    y = np.arange(5000) % 2
    alt = pd.DataFrame(dict(a=1 - y, b=y))
    q = ms.audit_contributions(y, y, alt, independent=True)
    assert q.low.iloc[0] > 0.90 and q.brier_gain.iloc[1] == 0
    assert ms.audit_contributions(y, y, alt).low.isna().all()


def test_prior_case_control_and_score_shift():
    rows = fixture()
    target = rows.iloc[np.repeat(np.arange(len(rows)), np.where(rows["y"], 1, 99))]
    for method in ["mi", "pearson", "hellinger", "js", "tv"]:
        a = ms.prior_information(rows, "y", target_prior=0.01, methods=[method])
        b = ms.prior_information(target, "y", methods=[method])
        assert a.feature.tolist() == b.feature.tolist()
        np.testing.assert_allclose(a.score, b.score)

    def evaluate(x):
        return ms.low_fpr(x.y, x["a"], target_prior=0.25, grid=[0.03]).iloc[0]

    a, b = evaluate(rows), evaluate(target)
    assert a.ap != b.ap and a.common_ap == pytest.approx(b.common_ap)


def test_sampling_assumptions_and_alignment():
    x = pd.Series([0, 1, 1, 0])
    with pytest.raises(ValueError):
        ms.audit_cutoff(x, x, 0.5, reference_score=x[::-1], reference_threshold=0.5)
    with pytest.raises(ValueError):
        ms.low_fpr(x, x, blocks=x[::-1])
    with pytest.raises(ValueError):
        ms.information_loss(x, x, independent_audit="false")
    with pytest.raises(ValueError):
        ms.event_tests(fixture(), "y", ["a"], exchangeable="false")
    with pytest.raises(ValueError):
        ms.audit_contributions(x, x, pd.DataFrame({"a": x}), independent="false")
    scores = ms.low_fpr([0, 0, 1, 1], [0.2, 0.2, 0.3, 0.2], grid=[0, 0.5])
    assert scores.tpr.tolist() == [0.5, 0.5]


def test_frozen_operating_point_future_drift():
    c = ms.calibrate_cutoff(np.linspace(0, 1, 1000), 0.01)
    assert (np.linspace(0, 1, 1000) >= c).sum() == 10
    y = np.r_[np.zeros(1000), np.ones(100)]
    p = np.r_[np.linspace(0.1, 1.1, 1000), np.ones(100)]
    r = ms.audit_cutoff(
        y, p, c, reference_score=p, reference_threshold=1.01, independent=True
    ).iloc[0]
    assert r.fpr_low > 0.01 and r.paired_gain == 1 and r.gain_low > 0
    assert r.fpr_low < r.fpr < r.fpr_high and r.recall_high == 1
