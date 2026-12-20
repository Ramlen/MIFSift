"""Check the score, fixed-reference inference and the original MID path independently."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import entropy
from sklearn.metrics import mutual_info_score
from sklearn.metrics.cluster import expected_mutual_information

from mifsift import Config, select
from mifsift.inference import _criterion


def rare():
    # A and B share one independent bit, but flag disjoint sets of rare events.
    i = np.arange(10_000)
    z = i % 2
    y = (i < 40).astype(int)
    a = 2 * z + (i < 24)
    b = 2 * z + ((i >= 24) & (i < 40))
    return pd.DataFrame(dict(a=a, b=b, reverse=10 - a, const=1, z=z)), y


def test_negative_mid_does_not_veto_a_second_rare_event_signal():
    frame, y = rare()
    out = select(frame, y, method="mrmr", device="cpu")
    assert out.loc[out.selected, "feature"].tolist() == ["a", "b"]
    assert out.metric.eq("normalized_mrmr").all() and out.score.between(0, 1).all()
    r = out.set_index("feature")
    assert r.loc["b", "mid_nats"] < 0 < r.loc["b", "score"]
    assert r.loc["b", "most_redundant_with"] == "a"
    assert r.loc["reverse", "redundancy_fraction"] < 1  # mean diluted by b
    assert r.loc["reverse", "score"] == 0 and r.loc["reverse", "reason"] == "redundant"
    assert r.loc["z", "redundant"] and r.loc["const", "reason"] == "constant"
    assert "mrmr_trace" not in out
    np.testing.assert_allclose(out.criterion_nats, out.score * out.target_entropy)


@pytest.mark.parametrize("adjust", [False, True])
@pytest.mark.parametrize("variant", ["normalized", "mid"])
def test_reference_formula_and_legacy_path(variant, adjust):
    frame, y = rare()
    cfg = Config(bias_correction=adjust, mrmr_variant=variant, mrmr_trace=True)
    r = select(frame, y, ["b"], ["a"], method="mrmr", device="cpu", config=cfg).iloc[0]
    a, b = frame.a.to_numpy(), frame.b.to_numpy()
    hy, hx = entropy(np.bincount(y)), entropy(np.bincount(b))
    rel = mutual_info_score(b, y)
    correction = 0.0
    if adjust and variant == "normalized":
        counts = pd.crosstab(b, y).to_numpy()
        correction = expected_mutual_information(np.ascontiguousarray(counts), len(y))
        assert r.null_mi == pytest.approx(correction)
    else:
        assert np.isnan(r.null_mi)
    red = mutual_info_score(b, a)
    cmi = sum(
        (a == level).mean() * mutual_info_score(b[a == level], y[a == level])
        for level in np.unique(a)
    )
    np.testing.assert_allclose(
        [
            r.mi,
            r.relevance,
            r.mid_nats,
            r.redundancy,
            r.redundancy_fraction,
            r.mean_cmi,
            r.omitted_term,
        ],
        [rel, (rel - correction) / hy, rel - red, red, red / hx, cmi, cmi - rel + red],
    )
    expected = (rel - red) / hy if variant == "mid" else (rel - correction) / hy * (1 - red / hx)
    assert r.score == pytest.approx(expected)
    assert r.criterion_nats == pytest.approx(expected * hy)
    assert r.selected == (variant == "normalized")
    assert r.mrmr_trace[-1]["source"] == "conditional"
    assert r.mrmr_trace[-1]["reference"] == "a"
    assert r.mrmr_trace[-1]["score"] == pytest.approx(r.score)
    # The bootstrap and screening code must evaluate the same statistic.
    assert _criterion(b, y, [a], 2, hy, "mrmr", cfg) == pytest.approx(r.score)


def test_trace_reproduces_each_prefix_with_multiple_references_and_top_k():
    rng = np.random.default_rng(42)
    frame, y = rare()
    frame["given"] = rng.integers(0, 2, len(y))
    cols = ["a", "b", "reverse"]
    options = dict(method="mrmr", device="cpu", config=Config(mrmr_trace=True))
    out = select(frame, y, cols, ["given"], top_k=1, **options)
    winner = out.feature.iloc[0]
    assert out.selected.sum() == 1
    for row in out.itertuples():
        path = row.mrmr_trace
        assert path[0]["source"] == "marginal" and path[0]["reference"] is None
        assert len(path) == row.reference_count + 1
        assert path[-1]["score"] == pytest.approx(row.score)
        assert path[-1]["redundant"] == row.redundant
        if row.feature == winner:
            continue
        assert [d["reference"] for d in path[1:]] == ["given", winner]
        assert [d["source"] for d in path[1:]] == ["conditional", "selected"]
        for i in range(len(path)):
            refs = [step["reference"] for step in path[1 : i + 1]]
            fixed = select(frame, y, [row.feature], refs, **options).iloc[0]
            assert path[i]["score"] == pytest.approx(fixed.score)
            assert path[i]["mid_nats"] == pytest.approx(fixed.mid_nats)
            assert path[i]["redundancy_fraction"] == pytest.approx(fixed.redundancy_fraction)


@pytest.mark.parametrize("variant", ["normalized", "mid"])
def test_fixed_reference_inference_and_low_cardinality_multiclass(variant):
    rng = np.random.default_rng(53)
    x = rng.integers(0, 3, size=(500, 4))
    y = (x[:, 0] + (rng.random(len(x)) < 0.18)) % 3
    x[:, 3] = 2 - x[:, 1]
    opts = dict(conditional=[1], method="mrmr", device="cpu", config=Config(mrmr_variant=variant))
    plain = select(x, y, **opts)
    inference = select(x, y, **opts, p_value=True, n_bootstrap=19)
    fields = ["score", "selected", "rank", "reason", "feature"]
    pd.testing.assert_frame_equal(inference[fields], plain[fields])
    assert inference.p_value.between(0, 1).all() and inference.q_value.between(0, 1).all()
    assert inference.eval("ci_low <= score <= ci_high", engine="python").all()
    assert not inference.set_index("feature").loc[3, "selected"]
    if variant == "normalized":
        assert inference.ci_low.ge(0).all() and inference.ci_high.le(1).all()


def test_first_step_projects_corrected_mi_and_its_interval_to_nonnegative_scores():
    x = np.tile([[0, 0], [1, 0], [0, 1], [1, 1]], (200, 1))
    out = select(
        x[:, :1], x[:, 1], method=["mi", "mrmr"], device="cpu", p_value=True, n_bootstrap=13
    ).set_index("method")
    assert out.loc["mi", "score"] < 0
    for col in ("score", "ci_low", "ci_high"):
        assert out.loc["mrmr", col] == pytest.approx(max(0, out.loc["mi", col]))
    assert out.loc["mrmr", "p_value"] == out.loc["mi", "p_value"]
    assert not out.loc["mrmr", "selected"]


def test_minimum_score_and_legacy_config():
    frame, y = rare()
    kw = dict(method="mrmr", device="cpu")
    old = select(frame, y, config=Config(mrmr_variant="mid"), **kw)
    assert old.loc[old.selected, "feature"].tolist() == ["a"]
    assert old.metric.eq("mid_over_hy").all()
    np.testing.assert_allclose(old.score, old.mid_nats / old.target_entropy)
    filtered = select(frame, y, min_score=0.01, **kw)
    assert filtered.loc[filtered.selected, "feature"].tolist() == ["a"]
    for bad in ({"mrmr_variant": "unknown"}, {"mrmr_trace": "yes"}):
        with pytest.raises(ValueError, match="mrmr"):
            Config(**bad)
