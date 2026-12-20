"""Independent references for the conditional information game, including its nulls."""

from itertools import permutations, product
from math import factorial

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.metrics import mutual_info_score

from mifsift import Config, MIFSiftSelector, recommend, select

METHODS = ["unique_mi", "shapley_mi"]


def test_pure_parity_beats_pairwise_and_preserves_signal_in_a_joint_call():
    a, b, c, w = np.tile(list(product([0, 1], repeat=4)), (100, 1)).T
    x = pd.DataFrame(dict(noise=w, a=a, b=b, c=c))
    y = a ^ b ^ c
    report = select(
        x,
        y,
        method=["mi", "pair_mi", *METHODS],
        device="cpu",
        top_k=3,
        p_value=True,
        n_bootstrap=49,
        filter_by_q=True,
        config=Config(bias_correction=False),
    )
    assert not report[report.method.isin(["mi", "pair_mi"])].selected.any()
    for method, expected in zip(METHODS, [1, 1 / 3]):
        table = report[report.method == method].set_index("feature")
        assert set(table.index[table.selected]) == {"a", "b", "c"}
        np.testing.assert_allclose(table.loc[["a", "b", "c"], "score"], expected)
        assert table.loc["noise", "score"] == 0 and table.loc["noise", "p_value"] == 1
        np.testing.assert_allclose(table.joint_mi, np.log(2))
        assert (table.ci_low <= table.score + 1e-14).all() and (
            table.score <= table.ci_high + 1e-14
        ).all()
        assert table.joint_states.eq(16).all() and table.singleton_fraction.eq(0).all()


def reference(x, y, z):
    # Direct chain rule over all m! permutations, independent of the bit-mask implementation.
    def mi(cols):
        if not cols:
            return 0.0
        ids = np.unique(x[:, cols], axis=0, return_inverse=True)[1].ravel()
        return sum(
            (z == i).mean() * mutual_info_score(ids[z == i], y[z == i]) for i in np.unique(z)
        )

    m = x.shape[1]
    full = mi(list(range(m)))
    unique = [full - mi([i for i in range(m) if i != j]) for j in range(m)]
    phi = np.zeros(m)
    for order in permutations(range(m)):
        for t, j in enumerate(order):
            phi[j] += (mi(list(order[: t + 1])) - mi(list(order[:t]))) / factorial(m)
    return full, unique, phi


def test_conditional_three_classes_and_missing_codes_against_all_orders():
    rng = np.random.default_rng(133)
    x = rng.integers(3, size=(420, 4))
    z = rng.integers(2, size=len(x))
    y = (x[:, 0] + x[:, 1] * x[:, 2] + z) % 3
    frame = pd.DataFrame(x)
    frame[0] = pd.Series(x[:, 0]).astype("string").mask(x[:, 0] == 1)
    frame["z"] = z
    true, unique, phi = reference(x, y, z)
    report = select(
        frame,
        y,
        conditional=["z"],
        method=METHODS,
        device="cpu",
        config=Config(bias_correction=False, mi_normalization="none"),
    )
    np.testing.assert_allclose(report.joint_mi, true, atol=1e-12)
    assert report.conditioning.eq("joint_bins").all()
    for method, ref in zip(METHODS, [unique, phi]):
        t = report[report.method == method].sort_values("feature")
        np.testing.assert_allclose(t[method], ref, atol=1e-12)
        np.testing.assert_allclose(t.score, ref, atol=1e-12)
        if method == "unique_mi":
            np.testing.assert_allclose(t.without_mi + t.unique_mi, true)


def test_fixed_margin_chance_uses_distinct_conditioning_for_unique_and_shapley():
    x = np.array([[0, 0], [1, 1], [0, 1], [1, 0], [1, 1], [0, 0], [0, 1], [1, 0]])
    z = np.repeat([0, 1], 4)
    y = np.array([0, 1, 1, 0, 1, 1, 0, 0])
    perms = list(product(*(set(permutations(y[z == i])) for i in [0, 1])))

    def expected(code):
        return np.mean([mutual_info_score(2 * z + code, np.ravel(p)) for p in perms])

    joint = np.mean([mutual_info_score(4 * z + 2 * x[:, 0] + x[:, 1], np.ravel(p)) for p in perms])
    t = select(np.column_stack([x, z]), y, conditional=[2], method=METHODS, device="cpu")
    np.testing.assert_allclose(t.joint_null_mi, joint)
    s = t[t.method == "shapley_mi"].set_index("feature")
    assert s.null_mi[0] == pytest.approx((expected(x[:, 0]) + joint - expected(x[:, 1])) / 2)
    assert s.criterion_nats.sum() == pytest.approx(0, abs=1e-12)
    for row in t[t.method == "unique_mi"].itertuples():
        groups = 2 * z + x[:, 1 - row.feature]
        value = np.mean([np.log(2) * int(len(set(y[groups == g])) > 1) for g in np.unique(groups)])
        assert row.null_mi == pytest.approx(value)
        assert row.score == pytest.approx(0)


@pytest.mark.parametrize(
    "scale", ["target", "feature", "min", "max", "geometric", "arithmetic", "none"]
)
def test_scales_single_column_reduces_to_ordinary_conditional_mi(scale):
    rng = np.random.default_rng(1)
    x = rng.integers(3, size=(507, 2))
    y = (x[:, 0] == 0) ^ (x[:, 1] == 0) ^ (rng.random(len(x)) < 0.1)
    r = select(
        x,
        y,
        conditional=[1],
        method=["mi", *METHODS],
        device="cpu",
        p_value=True,
        n_bootstrap=15,
        config=Config(mi_report_all=True, mi_normalization=scale),
    )
    for col in ["feature_entropy", "target_entropy", "score", "null_mi", "mi_denominator"]:
        np.testing.assert_allclose(r[col], r[col][0], atol=1e-12)
    np.testing.assert_allclose(r.score, r["score_" + scale])
    np.testing.assert_allclose(r.joint_score[1:], r.score[0])
    assert np.isfinite(r[["ci_low", "ci_high", "p_value", "q_value"]]).all().all()


@pytest.mark.parametrize("exact_max", [0, 8])
def test_conditional_aliases_exchangeable_even_at_one_sampled_order(exact_max):
    a, z = np.tile(list(product(range(2), repeat=2)), (250, 1)).T
    frame = pd.DataFrame(dict(a=a, b=a ^ z, z=z))
    cfg = Config(shapley_permutations=1, shapley_exact_max=exact_max)
    t = select(frame, a, conditional="z", method=METHODS, config=cfg, device="cpu")
    u = t[t.method == "unique_mi"]
    assert u.reason.eq("redundant").all() and u.unique_mi.eq(0).all()
    s = t[t.method == "shapley_mi"].set_index("feature")
    np.testing.assert_allclose(s.shapley_mi, np.log(2) / 2)
    assert s.loc["a", "selected"] and s.loc["b", "vector_duplicate_of"] == "a"
    assert s.loc["b", "reason"] == "redundant"
    assert s.shapley_se.isna().all() if not exact_max else s.shapley_se.eq(0).all()


def test_aliases_share_sparse_monte_carlo_p_values():
    a = np.arange(100) < 14
    y = np.arange(100) < 2
    table = select(
        np.column_stack([a, ~a]),
        y,
        method="shapley_mi",
        device="cpu",
        p_value=True,
        n_bootstrap=199,
        filter_by_q=True,
        random_state=40,
    )
    assert table.p_value.nunique() == table.q_value.nunique() == 1
    assert table.p_method.str.contains("fixed_margins").all()


def test_sampled_shapley_exact_sum_reproducibility_and_monte_carlo_se():
    x = np.tile(list(product(range(2), repeat=3)), (100, 1))
    y = x.sum(1) % 2
    draws = 51
    options = dict(
        config=Config(shapley_exact_max=2, shapley_permutations=draws, bias_correction=False),
        method="shapley_mi",
        random_state=21,
        device="cpu",
    )
    t = select(x, y, **options).sort_values("feature")
    rng = np.random.default_rng(21)
    last = np.array([rng.permutation(3)[-1] for _ in range(draws)])
    observed = (last[:, None] == np.arange(3)) * np.log(2)
    np.testing.assert_allclose(t.shapley_mi, observed.mean(0))
    np.testing.assert_allclose(t.shapley_se, observed.std(0, ddof=1) / np.sqrt(draws))
    assert not t.shapley_exact.any() and t.shapley_permutations.eq(draws).all()
    assert t.score.sum() == pytest.approx(1.0)
    pd.testing.assert_frame_equal(t, select(x, y, **options).sort_values("feature"))


def test_wide_sampled_with_fixed_seed_and_bias_corrected_efficiency():
    rng = np.random.default_rng(99)
    x = rng.integers(2, size=(1200, 9))
    y = x[:, 0] ^ x[:, 1] ^ x[:, 2]
    opts = dict(method="shapley_mi", config=Config(shapley_permutations=21), device="cpu")
    t = select(x, y, **opts)
    assert not t.shapley_exact.any()
    assert t.score.sum() == pytest.approx(t.joint_score.iloc[0])
    assert t.shapley_mi.sum() == pytest.approx(t.joint_mi.iloc[0])
    assert t.null_mi.sum() == pytest.approx(t.joint_null_mi.iloc[0])
    assert (t.shapley_se >= 0).all()


def test_conditional_likelihood_ratio_and_necessary_shapley_tests():
    table = np.array([[[35, 12], [50, 32]], [[40, 44], [29, 55]]])
    a, b, y = np.repeat(np.indices(table.shape).reshape(3, -1), table.ravel(), axis=1)
    data = np.column_stack([a, b])
    t = select(data, y, method=METHODS, p_value=True, n_bootstrap=21, device="cpu")

    def g(tab):
        return stats.chi2_contingency(tab, correction=False, lambda_="log-likelihood")

    p = stats.chi2.sf(sum(g(block)[0] for block in table), 2)
    marginal = g(table.sum(axis=0))[1]
    sub = t[t.feature == 1].set_index("method")
    assert sub.loc["unique_mi", "p_value"] == pytest.approx(p)
    assert sub.loc["shapley_mi", "p_value"] == pytest.approx(min(1, 2 * min(marginal, p)))


@pytest.mark.parametrize("method", METHODS)
def test_sparse_inference_invariant_to_joint_call_and_class_scale(method):
    rng = np.random.default_rng(10)
    x = rng.integers(0, 3, size=(220, 4))
    y = x.sum(axis=1) % 3
    opts = dict(device="cpu", p_value=True, n_bootstrap=22, config=Config(mi_normalization="none"))
    single = select(x, y, method=method, **opts)
    combined = select(x, y, method=METHODS, **opts)
    t = combined[combined.method == method]
    for key in ["p_value", "q_value", "score", "ci_low", "ci_high"]:
        np.testing.assert_allclose(single[key], t[key])
    assert (t.ci_low <= t.score).all() and (t.ci_high + 1e-12 >= t.score).all()


def test_saturated_table_and_bounded_states():
    x = np.array(list(product([0, 1], repeat=7)))
    y = x.sum(1) % 2
    t = select(x, y, method=METHODS, device="cpu")
    assert t.singleton_fraction.eq(1).all()
    assert t.joint_score.eq(0).all()
    assert not t.selected.any()
    with pytest.raises(ValueError, match="joint_max_states"):
        select(x, y, method=METHODS, config=Config(joint_max_states=127), device="cpu")


def test_no_residual_uncertainty_external_risk_and_tiny_perfect_data():
    y = np.tile([0, 1, 1, 0], 100)
    x = np.column_stack([y, np.ones(len(y)), np.arange(len(y)) % 3])
    t = select(
        x,
        y,
        method=METHODS,
        baseline=y,
        config=Config(conditioning="risk"),
        p_value=True,
        n_bootstrap=4,
        device="cpu",
    )
    assert (t.score == 0).all() and (t.p_value == 1).all() and not t.selected.any()
    assert t.conditioning.eq("external_risk_bins").all()
    pure = select(
        (np.arange(240) % 3)[:, None],
        np.arange(240) % 3,
        method=METHODS,
        device="cpu",
        config=Config(mi_normalization="none", bias_correction=False),
        p_value=True,
        n_bootstrap=4,
    )
    np.testing.assert_allclose(pure.ci_high, np.log(3))
    assert pure.score.min() > 1


@pytest.mark.parametrize(
    "args",
    [
        dict(joint_max_states=-1),
        dict(shapley_exact_max=13),
        dict(shapley_exact_max=-1),
        dict(shapley_exact_max=True),
        dict(shapley_permutations=0),
        dict(shapley_permutations=2.5),
    ],
)
def test_bad_budgets(args):
    with pytest.raises(ValueError):
        Config(**args)


def test_selector_and_recommend_support_joint_methods():
    rng = np.random.default_rng(38)
    x = pd.DataFrame(rng.integers(0, 2, size=(2000, 3)), columns=list("abc"))
    y = x.a ^ (rng.random(len(x)) < 0.1)
    selector = MIFSiftSelector(method=METHODS, top_k=1, device="cpu")
    assert selector.fit_transform(x, y).columns.tolist() == ["a"]
    r = recommend(x, y, method=METHODS, top_k=1, device="cpu", final_model="boost", time_windows=1)
    assert r.features_to_add == ["a"] and set(r.report.method) == set(METHODS)


def test_compact_report_keeps_joint_diagnostics_and_leaves_existing_mi_schema_alone():
    x = np.tile(list(product([0, 1], repeat=3)), (16, 1))
    y = x.sum(1) % 2
    r = select(x, y, method=METHODS, device="cpu", columns="compact")
    assert {"joint_mi", "joint_score", "singleton_fraction", "joint_states", *METHODS} <= set(r)
    old = select(x, y, device="cpu", columns="compact")
    assert not {"joint_states", "mi_normalization", *METHODS}.intersection(old)
