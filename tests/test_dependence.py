"""Numerical and workspace contracts of the target-free dependence scan."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.metrics import normalized_mutual_info_score

from mifsift.dependence import scan

ALL = ("pearson", "spearman", "kendall", "nmi", "cramers_v", "eta", "vif")


def _scan(frame, methods=ALL, categorical=(), threshold=0, **kwargs):
    edges, vif = scan(
        frame,
        methods=methods,
        categorical=set(categorical),
        threshold=threshold,
        vif_threshold=5,
        **kwargs,
    )
    scores = {(e["left"], e["right"], e["method"]): e["value"] for e in edges}
    assert len(scores) == len(edges)
    assert all(0 <= e["strength"] == abs(e["value"]) <= 1 for e in edges)
    return scores, vif


def test_correlations_match_scipy_with_ties_nonfinite_and_nullable_dtypes():
    frame = pd.DataFrame(
        {3: pd.array([1, 3, 5, None, 6, 8, 8], dtype="Int64"), "b": [9, 8, 1, 4, np.inf, 3, 1]}
    )
    before = frame.copy(deep=True)
    scores, _ = _scan(frame, ("pearson", "spearman", "kendall"))
    x, y = [1, 3, 5, 5.5, 6, 8, 8], [9, 8, 1, 4, 3.5, 3, 1]
    assert scores == pytest.approx(
        {
            (3, "b", "pearson"): stats.pearsonr(x, y).statistic,
            (3, "b", "spearman"): stats.spearmanr(x, y).statistic,
            (3, "b", "kendall"): stats.kendalltau(x, y).statistic,
        }
    )
    pd.testing.assert_frame_equal(frame, before)


def test_methods_only_score_compatible_types_and_preserve_column_order():
    x = np.arange(60) % 3
    frame = pd.DataFrame({"n": x, "z": x.astype(str), "b": -x, "q": pd.Categorical(-x)})
    nominal = {"z", "q"}
    scores, vif = _scan(frame, categorical=nominal, threshold=1)
    assert vif == {"n": np.inf, "b": np.inf}
    for i, a in enumerate(frame):
        for b in frame.columns[i + 1 :]:
            expected = {"nmi": 1.0}
            if a in nominal and b in nominal:
                expected["cramers_v"] = 1.0
            elif a in nominal or b in nominal:
                expected["eta"] = 1.0
            else:
                expected.update(pearson=-1.0, spearman=-1.0, kendall=-1.0)
            assert {
                k: v for (left, right, k), v in scores.items() if (left, right) == (a, b)
            } == expected


def test_rare_discrete_levels_missingness_and_constant_columns():
    x = np.zeros(1000)
    x[0], x[1] = -1, np.nan
    frame = pd.DataFrame(
        {"x": x, "copy": x, "empty": np.nan, "constant": 1, "cat": None, "label": "a"}
    )
    scores, vif = _scan(frame, categorical={"cat", "label"}, threshold=1)
    assert scores == {("x", "copy", k): 1.0 for k in ("pearson", "kendall", "spearman", "nmi")}
    assert np.isnan(vif["empty"]) and np.isnan(vif["constant"])
    assert np.isinf(vif["copy"])
    frame.loc[0, "x"] = 0
    frame["missing"] = frame["x"].isna()
    scores, _ = _scan(frame[["x", "missing"]], categorical={"missing"}, threshold=0)
    assert scores == {("x", "missing", "nmi"): 1.0}


def test_nmi_geometric_and_bias_corrected_cramers_v():
    a = [None, "x", None, "y", "x", "x", "x", "y", "x", "y"] * 3
    b = [0, 0, 0, 1, 1, 1, 0, 1, 1, 1] * 3
    frame = pd.DataFrame({"c1": a, "c2": b})
    scores, vif = _scan(frame, categorical=frame.columns)
    assert not vif
    nmi = normalized_mutual_info_score(pd.factorize(frame.c1)[0], b, average_method="geometric")
    assert scores["c1", "c2", "nmi"] == pytest.approx(nmi)
    table = pd.crosstab(frame.c1.fillna("missing"), frame.c2)
    chi2 = stats.chi2_contingency(table, correction=False).statistic
    n = len(frame)
    v = np.sqrt((chi2 / n - 2 / (n - 1)) / (1 - 1 / (n - 1)))
    assert scores["c1", "c2", "cramers_v"] == pytest.approx(v)


def test_rare_levels_are_pooled_without_absorbing_missing_or_breaking_relabels():
    frame = pd.DataFrame({"a": ["x", "x", "x", None, "y", "z"] * 10})
    frame["b"] = frame.a.map({"x": 1, "y": 2, "z": 3})
    frame["pooled"] = frame.a.map({"x": 1, "y": 2, "z": 2})
    frame["together"] = frame.pooled.fillna(2)
    scores, _ = _scan(frame, ("nmi",), categorical=frame.columns, threshold=1, max_categories=2)
    assert set(scores) == {("a", "b", "nmi"), ("b", "pooled", "nmi"), ("a", "pooled", "nmi")}


def test_vif_agrees_with_inverse_and_detects_only_dependent_subspace():
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.normal(size=(4096, 3)), columns=list("abc"))
    frame["a"] += 2 * frame["b"]
    edges, vif = _scan(frame, ("vif",))
    assert not edges
    assert list(vif.values()) == pytest.approx(np.diag(np.linalg.inv(frame.corr())))
    frame["sum"] = frame.a + frame.b
    edges, singular = _scan(frame, ("vif",))
    assert not edges and all(np.isinf(singular[name]) for name in ("sum", "a", "b"))
    assert singular["c"] == pytest.approx(vif["c"])


def test_memory_limited_scan_matches_unblocked_and_guards_unbounded_results():
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(rng.normal(size=(4096, 20)))
    frame[19] = frame[0]
    methods = ("pearson", "spearman", "nmi", "vif")
    large = _scan(frame, methods, threshold=0.8)
    small = _scan(frame, methods, threshold=0.8, memory_mb=1)
    assert large == small
    wide = pd.DataFrame(np.ones((8, 200)))
    with pytest.raises(MemoryError, match="Dependence scan"):
        _scan(wide, ("vif",), memory_mb=1)
    with pytest.raises(MemoryError, match="edges"):
        _scan(wide.mul(np.arange(8), axis=0), ("pearson",), memory_mb=1)


def test_eta_variance_fraction_and_guard_near_perfect_pearson_threshold():
    frame = pd.DataFrame({"cat": ["a", "a", "b", "b"], "num": [0.0, 2.0, 4.0, 6.0]})
    frame["near"] = frame.num + [1e-6, -1e-6, 1e-6, -1e-6]
    scores, _ = _scan(frame, ("eta", "pearson"), {"cat"})
    assert scores["cat", "num", "eta"] == pytest.approx(np.sqrt(4 / 5))
    assert 0.99 < scores["num", "near", "pearson"] < 1
    assert _scan(frame, ("eta", "pearson"), {"cat"}, threshold=1)[0] == {}


def test_quantile_ties_at_max_do_not_obscure_a_rare_continuous_tail():
    signal = np.r_[np.arange(-30, 0), np.zeros(1000)]
    frame = pd.DataFrame({"x": signal, "copy": signal})
    assert _scan(frame, ("nmi",), threshold=1)[0] == {("x", "copy", "nmi"): 1}
