"""Automatic pruning uses discovery for diagnostics, tuning for decisions, never the audit."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata

import mifsift as ms
from mifsift.auto_search import Tournament
from mifsift.redundancy import _auto_prune, _partial_edges, _same_order, _unique


def _search(frame, y):
    return Tournament(dict(frame.items()), y, 3 * len(y) // 5, 4 * len(y) // 5, 128 << 20)


@pytest.mark.parametrize("effort", ["light", "medium", "heavy"])
def test_known_monotone_transforms_do_not_manufacture_useful_contrasts(effort):
    rng = np.random.default_rng(42)
    x = rng.lognormal(size=4000)
    y = rng.binomial(1, np.where(x > 4, 0.7, 0.01))
    frame = pd.DataFrame(dict(amount=x))
    generator = ms.FeatureGenerator(operations=["square", "log"])
    z = generator.fit_transform(frame)
    frame = pd.concat([frame, z.add_prefix("tabular_light__")], axis=1)
    report = _auto_prune(
        _search(frame, y),
        list(frame),
        effort,
        generated={"tabular_light": generator.report_},
    )
    assert report.selected.tolist() == [True, False, False]
    assert report.monotonic.tolist() == [False, True, True]
    assert report.contrast.isna().all()
    assert report.loc[report.dropped, "loss"].max() <= 0
    assert "spearman" in report.attrs["methods"]
    assert bool(report.attrs["partial_rows"]) == (effort != "light")
    if effort == "heavy":
        np.testing.assert_array_equal(report.unique_mi, 0.0)


def test_same_ranks_require_provenance_and_preserved_ties_and_missingness():
    x = np.arange(100, dtype=float)
    frame = pd.DataFrame(dict(a=x, b=x**2, c=-x, d=np.round(x, -1), e=x + (-1) ** x * 1e-4))
    frame.loc[75, "b"] = np.nan
    frame.loc[90, "c"] = np.nan
    p = _search(frame, (x % 2).astype(int)).probe
    assert not _same_order(p, {}, "e", "a")
    assert not _same_order(p, {"b": "a"}, "b", "a")  # missing in tuning
    assert _same_order(p, {"c": "a"}, "c", "a")  # only missing in audit
    assert not _same_order(p, {"d": "a"}, "d", "a")


def test_final_partial_correlations_match_ols_on_mixed_rank_deficient_controls():
    rng = np.random.default_rng(902)
    z, x, e = rng.normal(size=(3, 1000))
    c = rng.choice(["one", "two", None], size=len(z))
    t = pd.DataFrame(dict(a=x + z, b=x - z + e * 0.1 + (c == "one"), z=z, copy=z, category=c))
    t.loc[::19, "a"] = np.nan
    edges, n = _partial_edges(t, {"category"}, dict(memory_mb=4, threshold=0))
    assert n == len(t)
    for method in ("partial_pearson", "partial_spearman"):

        def column(name, method=method):
            v = t[name].fillna(t[name].median()).to_numpy()
            return rankdata(v) if method == "partial_spearman" else v

        xy = np.column_stack((column("a"), column("b")))
        controls = np.column_stack((np.ones(n), column("z"), c == "one", c == "two"))
        residual = xy - controls @ np.linalg.lstsq(controls, xy, rcond=None)[0]
        hits = [
            r for r in edges if r["left"] == "a" and r["right"] == "b" and r["method"] == method
        ]
        assert len(hits) == 1
        assert hits[0]["value"] == pytest.approx(np.corrcoef(residual.T)[0, 1])
        assert all(r["left"] != "a" or r["right"] != "copy" for r in edges)


def test_conditional_pair_discovered_and_future_values_do_not_change_edges():
    rng = np.random.default_rng(202)
    a, b, e = rng.normal(size=(3, 4000))
    x = pd.DataFrame(dict(a=a + b, b=a - b + 0.1 * e, z=b))
    y = (a > 0).astype(int)
    original = _auto_prune(_search(x, y), list(x), "medium")
    pair = [r for r in original.attrs["edges"] if (r["left"], r["right"]) == ("a", "b")]
    assert "partial_pearson" in {r["method"] for r in pair}
    assert "pearson" not in {r["method"] for r in pair}
    assert original.attrs["partial_rows"] == 2048
    x.loc[2400:, "a"] = 0
    other = _auto_prune(_search(x, y), list(x), "medium")
    assert original.attrs["edges"] == other.attrs["edges"]


def test_unique_score_uses_entire_vector_and_only_discovery_target():
    rng = np.random.default_rng(421)
    x = pd.DataFrame(rng.integers(0, 2, (2400, 3)), columns=["a", "b", "c"])
    y = x.sum(axis=1).to_numpy() % 2
    report = _auto_prune(_search(x, y), list(x), "heavy")
    assert report.attrs["singleton_fraction"] == 0
    assert report.attrs["unique_bins"] == 4
    reference = ms.select(
        x.iloc[:1440],
        y[:1440],
        method="unique_mi",
        device="cpu",
        config=ms.Config(bins=4, max_categories=4),
    )
    np.testing.assert_allclose(
        report.unique_mi, reference.set_index("feature").loc[list(x), "score"]
    )
    assert report.unique_mi.min() > 0.99
    y[1440:] = 0
    changed = _auto_prune(_search(x, y), list(x), "heavy")
    np.testing.assert_array_equal(changed.unique_mi, report.unique_mi)


def test_sparse_or_missing_class_estimates_do_not_bias_priorities():
    rng = np.random.default_rng(202)
    x = pd.DataFrame(rng.normal(size=(512, 12)))
    y = np.arange(len(x)) % 2
    scores, bins, fraction = _unique(x, y, set(), 2)
    assert not scores and fraction > 0.1 and bins == 2
    assert _unique(x, y, set(), 3) == ({}, None, None)
