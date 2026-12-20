"""Chronological discovery folds must not split a repeated group."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import TimeSeriesSplit

from mifsift import Config, recommend
from mifsift.temporal import ForwardCV


def _folds(groups, cv=3, y=None):
    if y is None:
        y = np.arange(len(groups)) % 2
    return list(ForwardCV(cv).split(np.zeros(len(y)), y, groups))


def _assert_disjoint(folds, groups):
    last = -1
    for tr, va in folds:
        np.testing.assert_array_equal(tr, np.arange(va[0]))
        np.testing.assert_array_equal(va, np.arange(va[0], va[-1] + 1))
        assert last < va[0]
        assert not np.intersect1d(groups[tr], groups[va]).size
        last = va[-1]


@pytest.mark.parametrize("groups", [None, np.arange(53)])
def test_forward_matches_time_series_split_when_all_cuts_are_legal(groups):
    y = np.arange(53) % 2
    expected = list(TimeSeriesSplit(n_splits=4).split(y))
    actual = _folds(groups, cv=4, y=y)
    assert len(actual) == len(expected)
    for (tr, va), (train, test) in zip(actual, expected):
        np.testing.assert_array_equal(tr, train)
        np.testing.assert_array_equal(va, test)


def test_nearest_group_cut_prefers_earlier_on_ties():
    groups = np.arange(1800) // 20
    folds = _folds(groups)
    assert [va[0] for _, va in folds] == [440, 900, 1340]
    assert folds[-1][1][-1] == len(groups) - 1
    _assert_disjoint(folds, groups)


def test_repeated_non_adjacent_groups_and_fewer_available_folds():
    groups = np.array(list("ABABCCDD"))
    folds = _folds(groups)
    assert [va[0] for _, va in folds] == [4, 6]
    _assert_disjoint(folds, groups)
    groups = np.array([3, 10**12, 3, 10**12, 8, 8])
    folds = _folds(groups)
    assert [va[0] for _, va in folds] == [4]
    _assert_disjoint(folds, groups)


def test_oversized_group_cannot_consume_other_validation_windows():
    groups = np.repeat(np.arange(4), [2, 80, 2, 2])
    folds = _folds(groups)
    assert [va[0] for _, va in folds] == [2, 82, 84]
    _assert_disjoint(folds, groups)


def test_classless_windows_are_pooled_without_crossing_groups():
    groups = np.repeat(np.arange(5), 4)
    y = np.zeros(20, dtype=int)
    y[[6, 13, 18]] = 1
    folds = _folds(groups, cv=4, y=y)
    assert [(va[0], va[-1]) for _, va in folds] == [(8, 15), (16, 19)]
    _assert_disjoint(folds, groups)


def test_no_legal_chronological_boundary_fails_closed():
    with pytest.raises(ValueError, match="Groups overlap"):
        _folds(np.tile(np.arange(6), 10))


def test_valid_group_boundaries_but_no_class_complete_fold():
    groups = np.repeat(np.arange(4), 4)
    y = np.zeros(16, dtype=int)
    y[[5, 6]] = 1
    with pytest.raises(ValueError, match="no folds with both classes"):
        _folds(groups, y=y)


def _recommend(cv):
    n = 3000
    rng = np.random.default_rng(42)
    event = rng.binomial(1, 0.1, n)
    frame = pd.DataFrame(dict(x=event + rng.normal(0, 0.15, n), event=event))
    return recommend(
        frame,
        "event",
        ["x"],
        method="newton",
        groups=np.arange(n) // 20,
        chronological=True,
        cv=cv,
        device="cpu",
        final_model="boost",
        config=Config(iterations=12, depth=2, min_leaf=8),
    )


def test_recommend_aligns_discovery_cuts_inside_the_screen_only():
    result = _recommend(cv=3)
    np.testing.assert_array_equal(result._screen, np.arange(1800))
    assert result.selected_features == ["x"]


@pytest.mark.parametrize(
    "cv", [TimeSeriesSplit(n_splits=3), [(np.arange(450), np.arange(450, 900))]]
)
def test_explicit_splits_that_cross_a_group_are_rejected_not_moved(cv):
    with pytest.raises(ValueError, match="Groups overlap"):
        _recommend(cv)
