"""Parity of the classical forest and its explicitly global permutation reference."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.ensemble import ExtraTreesClassifier

from mifsift import Config, forest, recommend, select


def _sample():
    rng = np.random.default_rng(99)
    y = rng.binomial(1, 0.19, 400)
    frame = pd.DataFrame(
        dict(
            signal=y * 4 + rng.normal(size=len(y)),
            category=rng.choice(["web", "app", "branch"], len(y)),
            noise=rng.normal(size=len(y)),
        )
    )
    frame.loc[::13, "noise"] = np.nan
    return frame, y


def test_matches_independent_forest_on_encoded_columns():
    frame, y = _sample()
    matrix = np.column_stack(
        [
            frame.signal,
            pd.get_dummies(frame.category, dtype=float),
            frame.noise.fillna(frame.noise.median()),
        ]
    )
    reference = ExtraTreesClassifier(
        n_estimators=64, min_samples_leaf=5, class_weight="balanced", n_jobs=2, random_state=42
    ).fit(matrix, y)
    expected = np.bincount([0, 1, 1, 1, 2], weights=reference.feature_importances_)
    report = select(frame, y, method="extra_trees", device="cuda:99").set_index("feature")
    np.testing.assert_allclose(report.loc[frame.columns, "score"], expected, atol=1e-14)
    assert report.device.eq("cpu").all() and report.metric.eq("mdi").all()
    assert report.loc["category", "encoded_columns"] == 3
    assert "p_value" not in report and "ci_low" not in report


def test_joint_protected_importance_and_refits(monkeypatch):
    x, y = _sample()
    x = x[["noise", "signal"]]
    history = []
    fit = ExtraTreesClassifier.fit

    def track(self, features, labels):
        estimator = fit(self, features, labels)
        history.append((estimator.feature_importances_.copy(), labels.copy()))
        return estimator

    monkeypatch.setattr(ExtraTreesClassifier, "fit", track)
    out = select(
        x,
        y,
        conditional="signal",
        method="extra_trees",
        device="cpu",
        config=Config(threads=1),
        p_value=True,
        n_bootstrap=3,
        filter_by_q=True,
    )
    row = out.iloc[0]
    assert len(history) == 7
    assert row.conditioning == "joint_impurity" and row.p_scope == "global_independence"
    assert row.p_method == "global_null_permutation_refit"
    assert row.ci_method == "stratified_bootstrap_refit"
    assert row.score == pytest.approx(history[0][0][0]) and row.score < 1
    assert row.p_value == (1 + sum(v[0] >= row.score - 1e-12 for v, _ in history[1::2])) / 4
    assert row.q_value == row.p_value and not row.selected
    assert row.ci_low <= row.score <= row.ci_high
    for _, labels in history:
        np.testing.assert_array_equal(np.bincount(labels), np.bincount(y))


def test_sparse_high_cardinality_and_missing_categories(monkeypatch):
    frame, y = _sample()
    frame["code"] = np.arange(len(y)) % 15
    frame.loc[::11, "code"] = np.nan
    frame["blank"] = np.nan
    monkeypatch.setattr(forest, "_DENSE_CELLS", 1)
    original = forest._matrix

    def check_matrix(data):
        matrix, owners, widths, pooled = original(data)
        assert sparse.isspmatrix_csc(matrix)
        assert np.isfinite(matrix.data).all()
        cols = np.flatnonzero(owners == 3)
        assert len(cols) == 9
        np.testing.assert_array_equal(matrix[:, cols].sum(axis=1).A.ravel(), np.ones(len(y)))
        return matrix, owners, widths, pooled

    monkeypatch.setattr(forest, "_matrix", check_matrix)
    labels = y.copy()
    labels[::19] = 2
    table = select(
        frame,
        labels,
        categorical=["code"],
        method="extra_trees",
        device="cpu",
        config=Config(max_categories=8, threads=1),
    ).set_index("feature")
    assert table.loc["code", "pooled_categories"]
    assert table.loc["blank", "score"] == 0
    assert table.loc["blank", "reason"] == "constant"
    assert table.score.sum() == pytest.approx(1.0)


def test_forest_in_multi_method_recommendation():
    frame, y = _sample()
    result = recommend(
        frame,
        y,
        method=["extra_trees", "anova"],
        final_model="boost",
        top_k=1,
        device="cpu",
        config=Config(threads=1, iterations=4),
    )
    assert result.selected_features == ["signal"]
    assert set(result.overview.family).issuperset({"trees", "correlation"})
