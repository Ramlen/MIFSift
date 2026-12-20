"""Entropy normalization, fixed scales and intervals for discrete information filters."""

from itertools import product
from math import ceil

import numpy as np
import pandas as pd
import pytest
from scipy.stats import entropy
from sklearn.metrics import mutual_info_score
from sklearn.metrics.cluster import expected_mutual_information

from mifsift import Config, select
from mifsift.normalization import MODES, denominator


def scales(hx, hy):
    return dict(
        target=hy,
        feature=hx,
        geometric=(hx * hy) ** 0.5,
        arithmetic=(hx + hy) / 2,
        min=min(hx, hy),
        max=max(hx, hy),
        none=1.0,
    )


def test_scale_scalar_and_broadcasting():
    assert tuple(scales(3.0, 7.0)) == MODES
    for mode, value in scales(3.0, 7.0).items():
        assert denominator(mode, 3.0, 7.0) == pytest.approx(value)
        expect = [value, scales(8.0, 7.0)[mode]]
        np.testing.assert_allclose(denominator(mode, np.array([3.0, 8.0]), 7.0), expect)
    with pytest.raises(ValueError, match="mi_normalization"):
        Config(mi_normalization="median")
    with pytest.raises(ValueError, match="mi_report_all"):
        Config(mi_report_all=1)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("correct", [False, True])
def test_conditional_scales_and_raw_fields(mode, correct):
    # Different class proportions and different feature entropies in each stratum.
    counts = np.array([[[51, 6], [10, 4], [3, 10]], [[7, 7], [5, 33], [8, 24]]])
    z, x, y = np.repeat(np.indices(counts.shape).reshape(3, -1), counts.ravel(), axis=1)
    cfg = Config(mi_normalization=mode, mi_report_all=True, bias_correction=correct)
    result = select(
        pd.DataFrame(dict(x=x, z=z)),
        y,
        conditional=["z"],
        method=["stats", "mi"],
        config=cfg,
        device="cpu",
        p_value=True,
        n_bootstrap=19,
    )
    weights = counts.sum(axis=(1, 2)) / len(y)
    hx = sum(w * entropy(t.sum(1)) for t, w in zip(counts, weights))
    hy = sum(w * entropy(t.sum(0)) for t, w in zip(counts, weights))
    raw = sum(w * mutual_info_score(None, None, contingency=t) for t, w in zip(counts, weights))
    bias = sum(w * expected_mutual_information(t, int(t.sum())) for t, w in zip(counts, weights))
    value = raw - bias if correct else raw
    assert result.mi_normalization.eq(mode).all()
    np.testing.assert_allclose(result.mi, raw)
    np.testing.assert_allclose(result.nmi, raw / hy)
    np.testing.assert_allclose(result.mi_denominator, scales(hx, hy)[mode])
    np.testing.assert_allclose(result.score, value / scales(hx, hy)[mode])
    for key, scale in scales(hx, hy).items():
        np.testing.assert_allclose(result["score_" + key], value / scale)
    assert result.p_value.nunique() == result.ci_low.nunique() == 1
    assert result.metric.str.startswith("corrected_").eq(correct).all()


def test_defaults_and_unchanged_scales_for_other_methods_with_inference():
    rng = np.random.default_rng(128)
    x = rng.integers(3, size=(500, 3))
    y = (x[:, 0] == 1).astype(int) ^ (rng.random(len(x)) < 0.1)
    for method in (["mi", "stats", "pair_mi"], ["mrmr", "jmi", "cmim", "entropy", "pearson"]):
        options = dict(method=method, p_value=True, n_bootstrap=19, device="cpu", top_k=2)
        default = select(x, y, **options)
        assert not {"pair_entropy", "mi_normalization", "mi_denominator", "score_target"} & set(
            default
        )
        if "mi" in method:
            expanded = select(x, y, **options, config=Config(mi_report_all=True))
            pd.testing.assert_frame_equal(default, expanded[default.columns])
        else:
            changed = select(
                x, y, **options, config=Config(mi_normalization="feature", mi_report_all=True)
            )
            pd.testing.assert_frame_equal(default, changed)


@pytest.mark.parametrize("mode", MODES)
def test_degenerate_conditional_entropy(mode):
    a, b = np.tile(list(product(range(2), repeat=2)), (20, 1)).T
    cfg = Config(mi_normalization=mode, mi_report_all=True)
    table = select(
        np.column_stack((a, b, a ^ b)),
        a,
        conditional=[0],
        method=["mi", "pair_mi"],
        config=cfg,
        p_value=True,
        n_bootstrap=9,
        device="cpu",
    )
    assert table.score.eq(0).all() and table.p_value.eq(1).all()
    assert table[[f"score_{k}" for k in MODES]].eq(0).all().all()
    constant = select(np.ones((len(a), 1)), a, config=cfg, device="cpu").iloc[0]
    assert constant.score_feature == constant.score_geometric == constant.score_min == 0


def test_disabling_normalization_keeps_nats_above_one_for_multiclass():
    a, b = np.tile(list(product(range(4), repeat=2)), (50, 1)).T
    y = (a + b) % 4
    cfg = Config(mi_normalization="none", bias_correction=False)
    for data, method in ((y[:, None], "mi"), (np.column_stack((a, b)), "pair_mi")):
        result = select(
            data, y, method=method, config=cfg, p_value=True, n_bootstrap=99, device="cpu"
        )
        np.testing.assert_allclose(result.score, np.log(4))
        assert result.ci_low.gt(1).all() and result.ci_high.ge(result.score - 1e-12).all()
        assert result.metric.str.endswith("_nats").all() and result.mi_denominator.eq(1).all()
        assert "score_none" not in result


def test_pair_scales_use_joint_entropy_and_keep_the_selected_partner():
    # A perfectly predictive but wider pair vs a slightly noisy binary pair.
    a, y, bit, r = np.array(list(product(range(2), range(2), range(2), range(20)))).T
    df = pd.DataFrame(dict(a=a, rich=2 * (a ^ y) + bit, small=a ^ y ^ (r == 0)))
    for mode, partner, levels in (("target", "rich", 8), ("feature", "small", 4)):
        row = (
            select(
                df,
                y,
                method="pair_mi",
                device="cpu",
                config=Config(mi_normalization=mode, mi_report_all=True, bias_correction=False),
            )
            .set_index("feature")
            .loc["a"]
        )
        assert row.pair_partner == partner
        assert row.pair_entropy == pytest.approx(np.log(levels))
        for key, scale in scales(np.log(levels), np.log(2)).items():
            assert row["score_" + key] == pytest.approx(row.pair_gain / scale)
        assert row.score == row["score_" + mode]


def test_dense_delta_uses_correct_units_and_feature_scale_recomputes_each_draw():
    counts = np.array([[7900, 400], [500, 840], [550, 630]])
    x, y = np.repeat(np.indices(counts.shape).reshape(2, -1), counts.ravel(), axis=1)
    rows = {}
    for mode in ("none", "target", "feature"):
        rows[mode] = select(
            x[:, None],
            y,
            config=Config(mi_normalization=mode),
            p_value=True,
            n_bootstrap=79,
            device="cpu",
        ).iloc[0]
    nats, target, feature = rows.values()
    assert nats.p_value == target.p_value == feature.p_value
    assert nats.std_error == pytest.approx(target.std_error * target.target_entropy)
    assert feature.ci_method == "fixed_strata_absolute_bootstrap"

    # Explicit multinomial samples include the reserved missing code at position 0.
    rng = np.random.default_rng(42)
    draws = np.stack(
        [rng.multinomial(col.sum(), np.r_[0, col / col.sum()], 79)[:, 1:] for col in counts.T],
        axis=-1,
    )
    estimates = [
        (mutual_info_score(None, None, contingency=t) - expected_mutual_information(t, len(y)))
        / entropy(t.sum(1))
        for t in draws
    ]
    radius = np.quantile(np.abs(estimates - feature.score), 0.95)
    assert feature.ci_high == pytest.approx(feature.score + radius)


def test_pair_bootstrap_recomputes_joint_entropy_and_uses_observed_offset():
    counts = np.array([[[52, 7], [12, 75]], [[15, 45], [80, 11]]])
    a, b, y = np.repeat(np.indices(counts.shape).reshape(3, -1), counts.ravel(), axis=1)
    row = select(
        np.column_stack((a, b)),
        y,
        method="pair_mi",
        device="cpu",
        p_value=True,
        config=Config(mi_normalization="feature"),
        n_bootstrap=49,
        confidence_level=0.90,
    ).iloc[0]
    assert row.p_method == "pair_iut_g_bonferroni"
    rng = np.random.default_rng(42)
    samples = np.stack(
        [rng.multinomial(t.sum(), t / t.sum(), 49) for t in counts.reshape(-1, 2).T], axis=-1
    )

    def mi(t):
        return mutual_info_score(None, None, contingency=t)

    def gain(t):
        cube = t.reshape(2, 2, 2)
        return mi(t) - mi(cube.sum(0)) - mi(cube.sum(1)) - max(0, row.pair_expected_gain)

    estimates = [gain(t) / entropy(t.sum(1)) for t in samples]
    radius = np.sort(np.abs(estimates - row.score))[ceil(50 * 0.9) - 1]
    assert row.ci_high == pytest.approx(row.score + radius)


def test_conditional_pair_uses_within_stratum_entropy_of_both_columns():
    a, b, z = np.tile(list(product(range(2), repeat=3)), (40, 1)).T
    # The second column also encodes the condition. Its extra bit contributes
    # to marginal entropy, but cannot dilute the normalized conditional gain.
    result = select(
        np.column_stack((a, b + 2 * z, z)),
        a ^ b,
        conditional=[2],
        method="pair_mi",
        config=Config(mi_normalization="geometric", mi_report_all=True),
        device="cpu",
    )
    np.testing.assert_allclose(result.pair_entropy, np.log(4))
    np.testing.assert_allclose(result.mi_denominator, np.sqrt(np.log(4) * np.log(2)))
    value = result.pair_gain - result.pair_expected_gain.clip(lower=0)
    np.testing.assert_allclose(result.score, value / result.mi_denominator)
    np.testing.assert_allclose(result.score_none, value)
