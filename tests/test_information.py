from itertools import permutations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import false_discovery_control
from sklearn.metrics import mutual_info_score

from mifsift import Config, select

RAW = Config(bias_correction=False)


def test_discrete_mi_and_exact_null():
    x = np.array([0, 0, 1, 1, 2, 2])
    y = np.array([0, 0, 0, 1, 1, 1])
    row = select(x[:, None], y, device="cpu").iloc[0]
    null = np.mean([mutual_info_score(x, p) for p in set(permutations(y))])
    assert np.isclose(row.mi, mutual_info_score(x, y))
    assert np.isclose(row.nmi, row.mi / np.log(2))
    assert np.isclose(row.null_mi, null)
    assert np.isclose(row.score, (row.mi - null) / np.log(2))


def test_exact_conditional_against_stratified_reference():
    rng = np.random.default_rng(42)
    a = rng.integers(0, 4, (250, 3))
    y = (rng.random(250) < 0.2).astype(int)
    row = select(a, y, conditional=[1, 2], device="cpu").iloc[0]
    z = a[:, 1] * 4 + a[:, 2]
    targets = []
    for value in np.unique(z):
        i = z == value
        targets.append(
            i.mean() * np.array([mutual_info_score(a[i, 0], y[i]), mutual_info_score(y[i], y[i])])
        )
    np.testing.assert_allclose([row.mi, row.target_entropy], np.sum(targets, axis=0), atol=1e-12)
    assert row.conditioning == "joint_bins"


def test_xor_mrmr_omitted_term_and_true_gain():
    x = np.array([[0, 0], [1, 1], [0, 1], [1, 0]] * 200)
    y = x[:, 0] ^ x[:, 1]
    assert select(x, y, device="cpu").mi.max() == 0
    table = select(
        x, y, conditional=[0], method=["mi", "mrmr", "cmim", "jmi"], device="cpu", config=RAW
    ).set_index("method")
    np.testing.assert_allclose(table.score, [1, 0, 1, 1], atol=1e-12)
    assert np.isclose(table.loc["mrmr", "omitted_term"], np.log(2))
    assert np.isclose(table.loc["mrmr", "mean_cmi"], table.loc["jmi", "criterion_nats"])


def test_permutations_and_fdr_use_all_candidates():
    y = np.tile([0, 1, 0, 1], 60)
    x = np.column_stack((y, np.tile([0, 0, 1, 1], 60), np.ones(len(y))))
    kwargs = dict(n_permutations=99, alpha=0.05, device="cpu", random_state=5)
    t = select(x, y, **kwargs)
    assert np.isclose(t.iloc[0].p_value, 0.01)
    np.testing.assert_allclose(t.q_value, false_discovery_control(t.p_value))
    u = select(x, y, selected_only=True, config=Config(feature_batch_size=1), **kwargs)
    pd.testing.assert_frame_equal(u, t[t.selected].reset_index(drop=True))
    assert u.feature.tolist() == [0]


def test_permute_within_strata_and_no_residual_uncertainty():
    z = np.repeat([0, 1], 50)
    x = np.column_stack([z, z, np.arange(100)])
    t = select(x, z, conditional=[0], n_permutations=11, device="cpu")
    assert (t.p_value == 1).all() and (t.score == 0).all() and not t.selected.any()


@pytest.mark.parametrize("method", ["mrmr", "jmi", "cmim"])
def test_forward_excludes_copies_and_scores_tail_at_cutoff(method):
    rng = np.random.default_rng(501)
    y = rng.binomial(1, 0.15, 1000)
    x = np.column_stack([y, y, rng.normal(size=len(y))])
    out = select(x, y, top_k=1, method=method, device="cpu")
    assert len(out) == 3 and out.selected.sum() == 1
    assert out.iloc[0].feature == 0 and out.iloc[0].reference_count == 0
    assert out.set_index("feature").loc[1, "redundant"]
    assert out.reference_count.tolist() == [0, 1, 1]


def test_missingness_and_rare_binary_have_information():
    y = np.zeros(2000, dtype=int)
    y[-3:] = 1
    x = pd.DataFrame(
        {
            "n": np.where(y, np.nan, 8.0),
            "flag": y,
            "s": pd.Series(np.where(y, None, "a"), dtype="category"),
        }
    )
    t = select(x, y, device="cpu")
    np.testing.assert_allclose(t.nmi, 1.0, atol=1e-10)
    assert t.selected.all()


def test_risk_fallback_is_visible_and_held_out():
    rng = np.random.default_rng(73)
    x = rng.normal(size=(500, 3))
    y = (x[:, 1] + x[:, 2] > 0).astype(int)
    kw = dict(conditional=[1, 2], cv=2, device="cpu")
    with pytest.warns(UserWarning, match="proxy"):
        r = select(x, y, config=Config(max_strata=4), **kw).iloc[0]
    assert r.n_scored == 250 and r.conditioning == "holdout_risk_bins"
    with pytest.raises(ValueError, match="strata"):
        select(x, y, config=Config(max_strata=4, conditioning="joint"), **kw)


def test_discretized_multiclass():
    y = np.arange(360) % 3
    x = np.column_stack([y, y // 2])
    t = select(x, y, method=["mi", "mrmr", "tree", "boost"], top_k=1, device="cpu")
    assert set(t[t.selected].feature) == {0} and t.selected.sum() == 4
    with pytest.raises(ValueError, match="Multiclass"):
        select(x, y, method="ap")


@pytest.mark.parametrize("rare", [0.0, 1.0])
def test_subsampling_does_not_destroy_rare_indicator(rare):
    x = np.full(2000, 1.0 - rare)
    x[-1] = rare
    r = select(x[:, None], x, device="cpu", config=Config(bin_sample=20))
    assert np.isclose(r.iloc[0].nmi, 1.0)
