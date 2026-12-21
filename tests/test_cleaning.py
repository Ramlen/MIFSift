"""Exact removal is deliberately stricter than model-based redundancy control."""

import numpy as np
import pandas as pd
import pytest

from mifsift import cleaning
from mifsift.cleaning import clean_features, screen_columns


def test_removals_keep_schema_and_missingness_signal():
    frame = pd.DataFrame(
        {
            "empty": [None, np.nan, pd.NA, pd.NaT],
            "fixed": pd.array([None] * 4, dtype="Int64"),
            "constant": pd.Categorical(["a"] * 4),
            "has_missing": pd.array([1, None, 1, 1], dtype="Int64"),
            "copy": [1.0, np.nan, 1, 1],
            "different_missing": [1.0, 1, np.nan, 1],
            "negation": [-1.0, np.nan, -1, -1],
            "cat": pd.Categorical(["web", "app", "app", None]),
            "string": pd.array(["web", "app", "app", np.nan], dtype="string"),
        },
        index=[1, 5, 5, 7],
    )
    before = frame.copy()
    clean, report = clean_features(frame, conditional="fixed", return_report=True)
    pd.testing.assert_frame_equal(frame, before)
    pd.testing.assert_frame_equal(
        clean, before[["fixed", "has_missing", "different_missing", "negation", "cat"]]
    )
    assert report.feature.tolist() == [c for c in frame if c != "fixed"]
    rows = report.set_index("feature")
    assert rows.loc["empty", "reason"] == "empty"
    assert rows.loc["constant", "reason"] == "constant"
    assert rows.loc["copy", "duplicate_of"] == "has_missing"
    assert rows.loc["string", "duplicate_of"] == "cat"
    assert report.selected.equals(report.reason == "selected")
    assert report.duplicate_of.notna().equals(report.reason == "duplicate")


def test_fixed_and_explicit_priority_do_not_reorder_or_filter_metadata():
    frame = pd.DataFrame(
        dict(earlier=[1, 2], later=[1.0, 2.0], meta=0, duplicate=[3, 4], base=[3, 4])
    )
    result, report = clean_features(
        frame, ["later", "duplicate", "earlier"], "base", return_report=True
    )
    assert list(result) == ["later", "meta", "base"]
    assert report.duplicate_of.tolist() == [None, "base", "later"]
    assert clean_features(frame, features=[], conditional=["base"]).equals(frame)


def test_late_sparse_signal_and_check_every_value_even_on_hash_collision(monkeypatch):
    x = np.arange(211)
    y = x.copy()
    y[182] += 1
    sparse = np.zeros(len(y))
    sparse[12] = 1
    sparse2 = sparse.copy()
    sparse2[177] = 2
    frame = pd.DataFrame(dict(x=x, y=y, sparse=sparse, sparse2=sparse2, duplicate=sparse2))
    monkeypatch.setattr(cleaning, "_BLOCK", 17)
    monkeypatch.setattr(cleaning, "_token", lambda value: 0)
    result = clean_features(frame)
    assert list(result) == ["x", "y", "sparse", "sparse2"]


def test_exact_large_integers_and_signed_zero():
    x = np.arange(1024, dtype=np.uint64)
    x[801] = 2**53 + 1
    frame = pd.DataFrame({"n": x, "lossy": x.astype(float), "same": x.astype(np.int64)})
    frame["signed"] = frame.lossy.copy()
    frame.loc[0, "signed"] = -0.0
    result, report = clean_features(frame, return_report=True)
    assert list(result) == ["n", "lossy"]
    assert report.duplicate_of.tolist() == [None, None, "n", "lossy"]


def test_histories_compare_contents_and_aligned_nested_missing():
    x = [[], [1, 2], [np.nan, 2], [8, 7]]
    frame = pd.DataFrame(
        dict(
            x=x,
            copy=[np.asarray(z) for z in x],
            other=[[], [2, 1], [np.nan, 2], [8, 7]],
            constant=[[np.nan]] * 4,
        )
    )
    result, report = clean_features(frame, return_report=True)
    assert list(result) == ["x", "other"]
    assert report.reason.tolist() == ["selected", "duplicate", "selected", "constant"]


def test_array_names_and_all_removed_cases():
    result, report = clean_features(np.array([[0, 0, 1], [1, 1, 1]]), return_report=True)
    assert list(result) == [0]
    assert report.duplicate_of.iloc[1] == 0 and isinstance(report.duplicate_of.iloc[1], int)
    assert clean_features(np.ones((8, 2))).shape == (8, 0)


def test_only_use_eligible_discovery_rows():
    df = pd.DataFrame(dict(x=[1, 2, 3, 4, 5], copy=[1, 4, 3, 4, 8], empty=[None, 1, None, None, 1]))
    report = screen_columns(df, ["copy", "empty"], ["x"], rows=np.array([0, 2, 3]))
    assert report.reason.tolist() == ["duplicate", "empty"]
    assert list(clean_features(df)) == list(df)
    assert screen_columns(df, [], rows=slice(2)).selected.dtype == bool


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(return_report=1),
        dict(features=["x", "x"]),
        dict(conditional="unknown"),
        dict(features="x", conditional=["x"]),
    ],
)
def test_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        clean_features(pd.DataFrame({"x": [1, 2]}), **kwargs)


def test_reject_ambiguous_or_empty_input():
    with pytest.raises(ValueError, match="unique"):
        clean_features(pd.DataFrame([[1, 2]], columns=["x", "x"]))
    with pytest.raises(ValueError, match="row"):
        clean_features(np.empty((0, 3)))
    with pytest.raises(ValueError, match="two-dimensional"):
        clean_features(np.arange(4))
