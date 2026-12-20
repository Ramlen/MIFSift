"""Public pair rankings, inference and conditioning, including pure interaction signals."""

from itertools import permutations, product

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.metrics import mutual_info_score

from mifsift import Config, select


def pairs(x, y, **kwargs):
    return select(x, y, method="pair_mi", device="cpu", **kwargs)


def test_xor_without_marginal_information_survives_noise_and_aliases():
    a, b, noise = np.tile(list(product(range(2), repeat=3)), (50, 1)).T
    y = a ^ b
    x = pd.DataFrame(
        dict(noise=noise, a=a, inverse=1 - a, constant=0, alias=np.where(a, "yes", "no"), b=b)
    )
    assert select(x, y, method="mi", device="cpu").mi.max() < 1e-12
    table = pairs(x, y, top_k=2, config=Config(bias_correction=False))
    assert table.loc[table.selected, "feature"].tolist() == ["a", "b"]
    assert table.pair_partner.iloc[:2].tolist() == ["b", "a"]
    np.testing.assert_allclose(table.score[:2], 1.0, atol=1e-12)
    np.testing.assert_allclose(table.pair_gain[:2], np.log(2), atol=1e-12)
    indexed = table.set_index("feature")
    assert indexed.loc["constant", "reason"] == "constant"
    for alias in ("alias", "inverse"):
        assert indexed.loc[alias, "reason"] == "redundant"
        assert indexed.loc[alias, "pair_duplicate_of"] == "a"
    assert indexed.loc["a", "partners_tested"] == 2


def test_tied_xors_preserve_an_actual_pair_instead_of_two_unrelated_endpoints():
    a, c, y = np.tile(list(product(range(2), repeat=3)), (80, 1)).T
    frame = pd.DataFrame({"a": a, "c": c, "b": a ^ y, "d": c ^ y})
    for order, expected in ((["a", "c", "b", "d"], ["a", "b"]), (["d", "a", "b", "c"], ["d", "c"])):
        table = pairs(frame[order], y, top_k=2, selected_only=True)
        assert table.feature.tolist() == expected
        assert table.pair_partner.tolist() == expected[::-1]


def test_finite_null_by_enumerating_fixed_margin_shuffles():
    x = np.array([0, 1, 0, 1, 0, 0])
    w = np.array([1, 0, 0, 1, 0, 1])
    y = x ^ w

    def gain(v):
        return mutual_info_score(2 * x + w, v) - mutual_info_score(x, v) - mutual_info_score(w, v)

    null = np.mean([gain(v) for v in set(permutations(y))])
    row = pairs(np.column_stack((x, w)), y).iloc[0]
    assert row.pair_gain == pytest.approx(gain(y))
    assert row.pair_expected_gain == pytest.approx(null, abs=1e-12)
    assert row.score == pytest.approx(
        max(gain(y) - max(0, null), 0) / stats.entropy(np.bincount(y))
    )


def test_conditioning_recovers_a_hidden_pair_marginally_independent_of_target():
    a, b, z = np.tile(list(product(range(2), repeat=3)), (128, 1)).T
    y = a ^ b ^ z
    x = pd.DataFrame(dict(left=np.where(a, np.nan, 0.0), right=b, z=z, same_z=1 - z))
    assert not pairs(x[["left", "right"]], y).selected.any()
    table = pairs(x, y, conditional=["z"], config=Config(bias_correction=False, row_batch_size=7))
    assert table.feature[:2].tolist() == ["left", "right"]
    assert table.conditioning.eq("joint_bins").all()
    np.testing.assert_allclose(table.score[:2], 1)
    assert table.iloc[-1].reason == "redundant"
    risk = pairs(
        x[["left", "right"]], y, baseline=z * 2.0 - 1.0, config=Config(conditioning="risk")
    )
    assert risk.conditioning.eq("external_risk_bins").all()
    assert risk.score.min() > 0.99


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_rare_sign_interaction_conditioned_on_a_binary_group(seed):
    rng = np.random.default_rng(seed)
    n = 16000
    x = rng.normal(size=(n, 13))
    z = x[:, -1] = rng.integers(2, size=n)
    y = ((x[:, 3] > 0) ^ (x[:, 9] > 0) ^ z.astype(bool)) & (rng.random(n) < 0.02)
    assert 0 < y.mean() < 0.015
    table = pairs(x, y, conditional=[12], top_k=2, config=Config(bins=4))
    assert set(table.loc[table.selected, "feature"]) == {3, 9}
    assert table.score.min() >= 0 and table.score.max() <= 1


def test_multiclass_pair_and_missing_categories():
    a, b = np.tile(list(product(range(3), repeat=2)), (60, 1)).T
    category = pd.Series(a).astype("string").mask(a == 2)
    x = pd.DataFrame(dict(a=category, b=b))
    table = pairs(x, (a + b) % 3, config=Config(bias_correction=False))
    np.testing.assert_allclose(table.score, 1)
    assert table.pair_partner.tolist() == ["b", "a"]


def test_conditional_g_tests_match_two_unequal_cardinalities_in_both_orders():
    # Axes (Z, A, B, Y). Both directional null laws are checked independently.
    tab = np.array(
        [
            [[[43, 38], [38, 43], [46, 35]], [[37, 44], [45, 36], [40, 41]]],
            [[[39, 42], [44, 37], [34, 47]], [[43, 38], [36, 45], [48, 33]]],
        ]
    )
    z, a, b, y = np.repeat(np.indices(tab.shape).reshape(4, -1), tab.ravel(), axis=1)
    frame = pd.DataFrame(dict(a=a, b=b, z=z, constant=0))

    def ref(tables):
        pieces = [
            stats.chi2_contingency(t, correction=False, lambda_="log-likelihood") for t in tables
        ]
        return stats.chi2.sf(sum(r.statistic for r in pieces), sum(r.dof for r in pieces))

    p_a = ref(tab.swapaxes(1, 2).reshape(-1, 2, 2))
    p_b = ref(tab.reshape(-1, 3, 2))
    assert not np.isclose(p_a, p_b)
    for order in (["a", "b", "constant"], ["b", "a", "constant"]):
        out = pairs(frame, y, conditional=["z"], features=order, p_value=True, n_bootstrap=199)
        edge = out[~out.constant]
        np.testing.assert_allclose(edge.pair_p_raw, max(p_a, p_b), atol=1e-12)
        np.testing.assert_allclose(edge.p_value, min(1, 2 * max(p_a, p_b)), atol=1e-12)
        assert edge.p_method.eq("pair_iut_g_bonferroni").all()
        assert edge.partner_correction.eq(2).all()
        assert (edge.ci_low <= edge.score).all() and (edge.ci_high >= edge.score).all()
        assert edge.ci_low.nunique() == edge.ci_high.nunique() == 1
        np.testing.assert_allclose(out.q_value, stats.false_discovery_control(out.p_value))


def test_sparse_fixed_margin_test_preserves_strong_rare_pair_and_multiple_testing():
    # 8 positives among 800 examples. Conditioned on either input the
    # expected event count is below five, requiring conditional randomization.
    y = np.zeros(800, dtype=int)
    y[:8] = 1
    a = np.arange(800) % 2
    x = np.column_stack([a, a ^ y, np.arange(800) // 2 % 2, np.ones(800)])
    opts = dict(top_k=2, p_value=True, n_bootstrap=199, filter_by_q=True, random_state=515)
    table = pairs(x, y, **opts)
    assert table.feature[table.selected].tolist() == [0, 1]
    assert table.p_method.iloc[0] == "pair_iut_fixed_margins_bonferroni"
    assert table.p_value.iloc[0] == pytest.approx(3 / 200)
    assert table.q_value.iloc[0] == pytest.approx(6 / 200)
    assert table.ci_low.iloc[0] > 0.5
    assert table.ci_high.iloc[0] <= 1
    pd.testing.assert_frame_equal(table, pairs(x, y, **opts))
    few = pairs(x, y, p_value=True, n_bootstrap=9)
    assert few.iloc[0].ci_method == "insufficient_partner_resolution"
    assert (few.iloc[0].ci_low, few.iloc[0].ci_high) == (0.0, 1.0)


def test_no_extra_signal_for_deterministic_target_copy_or_constant():
    y = np.arange(128) % 2
    x = np.column_stack([y, np.arange(128) // 2 % 2, np.ones(128)])
    table = pairs(x, y, p_value=True, n_bootstrap=99)
    assert not table.selected.any()
    assert table.p_value.eq(1).all()
    constant = pairs(x[:, [2]], y, p_value=True, n_bootstrap=9).iloc[0]
    assert constant.target_entropy == pytest.approx(np.log(2))
    assert not constant.selected and constant.p_value == 1
    fixed = pairs(x, y, conditional=[0], p_value=True, n_bootstrap=9)
    assert fixed.score.eq(0).all() and fixed.target_entropy.eq(0).all()


def test_explicit_pair_and_memory_limits_after_deduplication():
    rng = np.random.default_rng(42)
    x = rng.integers(0, 2, (900, 4))
    y = x[:, 0] ^ x[:, 1]
    with pytest.raises(ValueError, match="pair_max_pairs"):
        pairs(x, y, config=Config(pair_max_pairs=5))
    x[:, 3] = x[:, 1]
    assert pairs(x, y, config=Config(pair_max_pairs=3)).partners_tested.max() == 2
    dense = rng.integers(0, 150, (5000, 2))
    with pytest.raises(ValueError, match="pair_memory_mb"):
        pairs(dense, np.arange(5000) % 2, config=Config(bins=200, pair_memory_mb=1))
    with pytest.raises(ValueError, match="pair_memory_mb"):
        pairs(x, y, p_value=True, n_bootstrap=100_000, config=Config(pair_memory_mb=1))


def test_method_composes_with_a_regular_screen_and_does_not_mutate_input():
    a, b = np.tile(list(product(range(2), repeat=2)), (64, 1)).T
    frame = pd.DataFrame(dict(a=a, b=b))
    original = frame.copy()
    report = select(frame, a ^ b, method=["mi", "pair_mi"], device="cpu", top_k=2)
    assert report.groupby("method").selected.sum().to_dict() == {"mi": 0, "pair_mi": 2}
    pd.testing.assert_frame_equal(frame, original)


def test_sparse_xor_p_agrees_with_exhaustive_conditional_randomization():
    # In each of two blocks, a 2 by 2 table with all margins 2 is maximally
    # dependent on two out of six label assignments. Both must be extreme.
    a, b = np.tile(list(product(range(2), repeat=2)), (2, 1)).T
    table = pairs(np.column_stack((a, b)), a ^ b, p_value=True, n_bootstrap=4095)
    assert table.p_method.eq("pair_iut_fixed_margins_bonferroni").all()
    assert table.p_value.iloc[0] == pytest.approx((2 / 6) ** 2, abs=0.025)
    assert table.p_value.nunique() == 1


def test_held_out_risk_screen_counts_only_its_validation_rows():
    a, b, noise = np.tile(list(product(range(2), repeat=3)), (100, 1)).T
    n = len(a) // 2
    y = a ^ b
    y[:n] = noise[:n]
    x = pd.DataFrame(dict(a=a, b=b, baseline=noise))
    out = pairs(
        x,
        y,
        conditional=["baseline"],
        cv=[(np.arange(n), np.arange(n, 2 * n))],
        config=Config(conditioning="risk", bias_correction=False),
    )
    assert out.n_scored.eq(n).all()
    assert out.conditioning.eq("holdout_risk_bins").all()
    np.testing.assert_allclose(out.score, 1)
