"""Empirical operating budgets, fixed decisions and per-row business costs."""

import numpy as np
import pandas as pd
import pytest

from mifsift.costs import decision_cost, optimize_cutoff


def test_frozen_decision_and_monetary_recall():
    out = decision_cost(
        [1, 0, 0, 1],
        [0.8, 0.6, 0.4, 0.3],
        0.6,
        review_cost=[1, 2, 0, 0],
        fn_cost=[4, 0, 0, 8],
        fp_cost=10,
        sample_weight=[2, 3, 4, 1],
    )
    assert len(out) == 1 and "feasible" not in out
    row = out.iloc[0]
    assert (row.tp, row.fp, row.tn, row.fn) == (2, 3, 4, 1)
    assert row.monetary_recall == 0.5 and row.recall == 2 / 3 and row.fpr == 3 / 7
    assert row.total_cost == 46 and row.mean_cost == 4.6
    assert row.cost_if_silent == 16 and row.savings == -30


def test_ties_cap_and_fallback_even_when_silence_is_cheaper():
    y = [1, 0, 1, 0, 0]
    score = [0.9, 0.8, 0.8, 0.3, 0.2]
    kwargs = dict(min_recall=1, review_cost=100, objective="cost")
    just_under = np.nextafter(1 / 3, 0.0)
    under = optimize_cutoff(y, score, max_fpr=just_under, **kwargs).iloc[0]
    assert under.status == "infeasible" and not under.feasible
    assert under.threshold == 0.9 and under.recall == 0.5 and under.fpr == 0
    exact = optimize_cutoff(y, score, max_fpr=1 / 3, **kwargs).iloc[0]
    assert exact.status == "ok" and exact.feasible
    assert exact.threshold == 0.8 and exact.recall == 1 and exact.fpr == 1 / 3


def test_silent_policy_zero_cost_and_priority():
    y, s = [0, 1, 0], [1, 1, 0]
    silent = optimize_cutoff(y, s, max_fpr=0).iloc[0]
    assert np.isposinf(silent.threshold) and silent.total_cost == 1
    zero = optimize_cutoff(y, s, objective="cost", fn_cost=0).iloc[0]
    assert zero.threshold == 1 and np.isnan(zero.monetary_recall)
    avoid = optimize_cutoff(y, s, objective="cost", review_cost=1).iloc[0]
    assert np.isposinf(avoid.threshold)
    expensive = optimize_cutoff(y, s, review_cost=1).iloc[0]
    assert expensive.threshold == 1


@pytest.mark.parametrize("weight", [[1, 0], [0, 1]])
def test_absent_weighted_class(weight):
    kwargs = dict(sample_weight=weight, review_cost=2)
    fixed = decision_cost([0, 1], [1, 2], -np.inf, **kwargs).iloc[0]
    assert fixed.status == "insufficient" and fixed.total_cost == 2
    assert np.isnan(fixed.recall if weight[0] else fixed.fpr)
    tune = optimize_cutoff([0, 1], [1, 2], **kwargs).iloc[0]
    assert tune.status == "insufficient" and not tune.feasible
    assert np.isnan(tune.threshold) and np.isnan(tune.total_cost)


@pytest.mark.parametrize("objective", ["recall", "cost"])
def test_matches_exhaustive_search(objective):
    rng = np.random.default_rng(1081)
    for _ in range(60):
        n = 30
        y = rng.integers(0, 2, n)
        score = rng.integers(-9, 10, n)
        fp, fn, review, w = rng.integers(0, 8, (4, n)) / 4
        max_fpr, min_recall = rng.integers(0, 5, 2) / 4
        opts = dict(fn_cost=fn, fp_cost=fp, review_cost=review, sample_weight=w)
        actual = optimize_cutoff(
            y, score, max_fpr=max_fpr, min_recall=min_recall, objective=objective, **opts
        ).iloc[0]
        candidates = []
        for threshold in np.r_[np.inf, np.unique(score)]:
            fire = score >= threshold
            fpr = np.sum(w * fire * (1 - y)) / np.sum(w * (1 - y))
            recall = np.sum(w * fire * y) / np.sum(w * y)
            total = np.sum(w * np.where(fire, review + (1 - y) * fp, y * fn))
            if fpr <= max_fpr:
                candidates.append((total, -recall, fpr, -threshold))
        eligible = [r for r in candidates if -r[1] >= min_recall]
        if objective == "cost" and eligible:
            expected = min(eligible)
        else:
            expected = min(eligible or candidates, key=lambda r: (r[1], r[0], *r[2:]))
        assert actual.feasible == bool(eligible)
        assert (actual.total_cost, -actual.recall, actual.fpr, -actual.threshold) == expected
        audit = decision_cost(y, score, actual.threshold, **opts).iloc[0]
        assert audit.total_cost == actual.total_cost


@pytest.mark.parametrize(
    "key, value",
    [
        ("fp_cost", -1),
        ("fn_cost", [1]),
        ("review_cost", np.inf),
        ("fn_cost", np.nan),
        ("review_cost", "1"),
        ("fp_cost", True),
        ("sample_weight", [0, 0]),
        ("sample_weight", [-1, 1]),
        ("sample_weight", 1),
        ("max_fpr", True),
        ("max_fpr", 1.01),
        ("min_recall", -0.1),
        ("objective", "accuracy"),
    ],
)
def test_invalid_arguments(key, value):
    with pytest.raises(ValueError):
        optimize_cutoff([1, 0], [2, 1], **{key: value})


def test_misalignment_nan_and_overflow():
    with pytest.raises(ValueError, match="Misaligned"):
        optimize_cutoff(pd.Series([0, 1]), [1, 2], fn_cost=pd.Series([1, 2], index=[1, 0]))
    with pytest.raises(ValueError, match="threshold"):
        decision_cost([0, 1], [1, 2], np.nan)
    with pytest.raises(ValueError, match="costs"):
        optimize_cutoff([1, 0], [1, 2], fn_cost=1e308, sample_weight=[4, 1])


def test_fractional_weights_obey_cap_without_tolerance():
    n = 10000
    y = np.r_[1, np.zeros(n)]
    score = np.r_[np.ones(n // 10 + 1), np.zeros(n - n // 10)]
    kwargs = dict(sample_weight=np.full(len(y), 0.1), min_recall=1)
    exact = optimize_cutoff(y, score, max_fpr=0.1, **kwargs).iloc[0]
    assert exact.fpr == 0.1 and exact.feasible
    below = optimize_cutoff(y, score, max_fpr=np.nextafter(0.1, 0), **kwargs).iloc[0]
    assert below.fpr == 0 and not below.feasible


def test_unavoidable_decimal_expenses_preserve_recall_tiebreak():
    y = np.r_[np.ones(10000), 0]
    scores = np.arange(10000, -1, -1)
    expense = pd.Series(np.full(len(y), 0.1), dtype="Float64")
    row = optimize_cutoff(y, scores, objective="cost", fn_cost=expense, review_cost=0.1).iloc[0]
    assert row.recall == 1 and row.fpr == 0
