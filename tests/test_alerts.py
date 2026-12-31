"""Queue allocation and threshold calibration are separate operations."""

from math import fsum

import numpy as np
import pandas as pd
import pytest

import mifsift as ms


def test_blocked_tie_is_never_backfilled_with_a_lower_score():
    s = pd.Series([0.4, 0.7, 0.7, 0.8, 0.2], index=[6, 2, 2, 4, 9])
    z = ms.allocate_alerts(s, max_alerts=2, threshold=0.3)
    assert z.index.equals(s.index)
    assert z.alert.tolist() == [False, False, False, True, False]
    assert z["rank"].tolist() == [4, 2, 2, 1, 5]
    assert z.reason.tolist() == [
        "capacity",
        "boundary_tie",
        "boundary_tie",
        "selected",
        "below_threshold",
    ]
    assert z.tie_size.tolist() == [1, 2, 2, 1, 1]
    assert ms.allocate_alerts(s, max_alerts=0).alert.sum() == 0
    assert ms.allocate_alerts([], max_alerts=5).empty


def test_precommitted_keys_are_permutation_equivariant():
    x = pd.DataFrame(
        {
            "team": list("aababbab"),
            "s": [1, 0.7, 0.7, 0.5, 0.5, 0.6, 0.7, 0.6],
            "id": [2, 1, 1, 8, 4, 7, 0, 9],
        }
    )

    def choose(frame):
        return ms.allocate_alerts(
            frame.s, max_alerts={"a": 2, "b": 2}, groups=frame.team, tie_breaker=frame.id
        )

    a = choose(x)
    pd.testing.assert_frame_equal(a, choose(x.sample(frac=1, random_state=42)).sort_index())
    assert a.index[a.alert].tolist() == [0, 2, 5, 6]
    assert (
        ms.allocate_alerts(x.s, max_alerts=2, max_alert_rate=0.25, groups=x.team).alert.sum() == 2
    )


def test_alert_rate_uses_the_achieved_fraction_with_ulp_boundaries():
    score = np.arange(100)
    for k in range(1, 101):
        rate = k / 100
        assert ms.allocate_alerts(score, max_alert_rate=rate).alert.sum() == k
        assert ms.allocate_alerts(score, max_alert_rate=np.nextafter(rate, 0)).alert.sum() == k - 1


@pytest.mark.parametrize(
    "opts",
    [
        {},
        dict(max_alerts=True),
        dict(max_alerts=-1),
        dict(max_alerts=2.5),
        dict(max_alerts={"x": 3}),
        dict(max_alerts={"x": 1}, groups=["x", "y"]),
        dict(max_alerts=1, groups=[None, "z"]),
        dict(max_alert_rate=1.1),
        dict(max_alert_rate=-0.01),
        dict(max_alert_rate=np.nan),
        dict(max_alerts=1, tie_breaker=[7, 7]),
        dict(max_alerts=1, tie_breaker=["x"]),
        dict(max_alerts=2, threshold=np.nan),
    ],
)
def test_bad_cap_or_group_schema(opts):
    with pytest.raises(ValueError):
        ms.allocate_alerts([1.0, 1.0], **opts)


def test_keys_and_groups_must_be_aligned():
    with pytest.raises(ValueError, match="Misaligned"):
        ms.allocate_alerts(pd.Series([2, 4]), max_alerts=1, groups=pd.Series([1, 1], index=[1, 0]))


def test_weighted_share_is_not_a_raw_count_limit():
    y = np.array([1, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.2])
    w = np.array([1, 1, 4, 4])
    a = ms.optimize_cutoff(y, s, sample_weight=w, max_alert_rate=0.2, feature_cost=0.1).iloc[0]
    assert a.alerts == 2 and a.alert_mass == 2 and a.alert_rate == 0.2 and a.feature_cost == 0.1
    assert a.total_feature_cost == 1 and a.action_cost == 0 and a.total_cost == 1
    b = ms.optimize_cutoff(y, s, sample_weight=w, max_alerts=1, min_recall=0.9).iloc[0]
    assert b.status == "infeasible" and b.alerts == 1 and b.alert_rate == 0.1
    c = ms.optimize_cutoff(y, s, sample_weight=w, max_alert_rate=np.nextafter(0.2, 0.0)).iloc[0]
    assert c.threshold == 0.9 and c.alert_rate == 0.1


@pytest.mark.parametrize("objective", ["cost", "monetary_recall", "recall"])
def test_joint_calibration_matches_exhaustive_prefixes(objective):
    rng = np.random.default_rng(550)
    for _ in range(32):
        n = 47
        y = rng.integers(2, size=n)
        s = rng.integers(13, size=n)
        w = rng.integers(1, 6, size=n)
        loss = rng.integers(0, 20, size=n)
        a, b, rate, min_money = rng.random(4)
        capacity = int(rng.integers(0, n + 1))
        opts = dict(fp_cost=1, fn_cost=loss, review_cost=1.5, sample_weight=w, feature_cost=0.25)
        actual = ms.optimize_cutoff(
            y,
            s,
            max_fpr=a,
            min_recall=b,
            min_monetary_recall=min_money,
            max_alerts=capacity,
            max_alert_rate=rate,
            objective=objective,
            **opts,
        ).iloc[0]
        all_rows = [ms.decision_cost(y, s, t, **opts).iloc[0] for t in [np.inf, *np.unique(s)]]
        budget = [
            v for v in all_rows if v.fpr <= a and v.alerts <= capacity and v.alert_rate <= rate
        ]
        valid = [v for v in budget if v.recall >= b and v.monetary_recall >= min_money]
        assert bool(actual.feasible) == bool(valid)
        if objective == "cost" and valid:
            best = max(valid, key=lambda v: (-v.total_cost, v.recall, -v.fp, v.threshold))
        else:
            best = max(valid or budget, key=lambda v: (v.recall, -v.total_cost, -v.fp, v.threshold))
        assert actual.threshold == best.threshold
        assert actual.total_cost == best.total_cost
        assert actual.total_feature_cost == 0.25 * fsum(w)


def test_unpriced_positive_mass_or_missing_class():
    out = ms.optimize_cutoff([0, 1], [0.5, 0.9], fn_cost=0, min_monetary_recall=0.5).iloc[0]
    assert out.status == "insufficient" and np.isnan(out.threshold) and not out.feasible
    out = ms.optimize_cutoff([1, 1], [0.5, 0.9], max_alerts=1).iloc[0]
    assert out.status == "insufficient" and np.isnan(out.alerts)
    with pytest.raises(ValueError):
        ms.decision_cost([0, 1], [0.1, 0.2], 0.1, feature_cost=[0, 1])
    with pytest.raises(ValueError):
        ms.optimize_cutoff([0, 1], [0.1, 0.2], feature_cost=-1)


@pytest.mark.parametrize("with_groups", [False, True])
@pytest.mark.parametrize("with_key", [False, True])
def test_mask_is_identical_to_full_report_including_ties(with_groups, with_key):
    rng = np.random.default_rng(42)
    for n in (0, 1, 7, 100, 3321):
        for limit in (0, 1, n // 3, n, n + 1):
            scores = pd.Series(rng.integers(-7, 13, n), index=rng.permutation(n))
            groups = rng.integers(0, 3, n) if with_groups else None
            key = rng.permutation(n) if with_key else None
            opts = dict(
                max_alerts=limit,
                max_alert_rate=0.58,
                groups=groups,
                tie_breaker=key,
                threshold=rng.integers(-9, 16),
            )
            expected = ms.allocate_alerts(scores, **opts).alert
            got = ms.allocate_alerts(scores, return_mask=True, **opts)
            pd.testing.assert_series_equal(got, expected)


def test_mask_avoids_sort_for_a_single_pool(monkeypatch):
    x = np.arange(128, dtype=float)
    x.flags.writeable = False

    def forbidden(*args, **kwargs):
        pytest.fail("Simple mask should not allocate a rank vector")

    monkeypatch.setattr(np, "lexsort", forbidden)
    mask = ms.allocate_alerts(x, max_alerts=3, threshold=126, return_mask=True)
    assert np.flatnonzero(mask).tolist() == [126, 127]
    with pytest.raises(ValueError, match="return_mask"):
        ms.allocate_alerts(x, max_alerts=2, return_mask=1)
    with pytest.raises(ValueError, match="max_alerts"):
        ms.allocate_alerts([], max_alerts=-1, return_mask=True)


@pytest.mark.parametrize("dtype", ["uint64", "UInt64", "int64", "Int64"])
def test_alerts_keep_exact_priorities_at_integer_extremes(dtype):
    lo, hi = (0, 2**64 - 1) if dtype.lower() == "uint64" else (-(2**63), 2**63 - 1)
    s = pd.Series([hi - 1, hi, lo, lo + 1, hi - 2], dtype=dtype)
    for cutoff, choices in [
        (hi, [1]),
        (hi - 1, [0, 1]),
        (hi + 1, []),
        (lo, [0, 1, 4]),
        (lo - 1, [0, 1, 4]),
    ]:
        z = ms.allocate_alerts(s, max_alerts=3, threshold=cutoff)
        assert np.flatnonzero(z.alert).tolist() == choices
        assert z["rank"].tolist() == [2, 1, 5, 4, 3]
        pd.testing.assert_series_equal(
            z.alert, ms.allocate_alerts(s, max_alerts=3, threshold=cutoff, return_mask=True)
        )
    assert ms.allocate_alerts(s, max_alerts=1).alert.tolist() == [False, True, False, False, False]
    with pytest.raises(ValueError):
        ms.allocate_alerts(pd.Series([hi, None], dtype="UInt64"), max_alerts=1)


@pytest.mark.parametrize(
    "options",
    [
        dict(max_fpr=0.1),
        dict(max_prevalence=0.1),
        dict(max_prevalence=1, max_fpr=0.1),
        dict(max_fpr=-1, max_prevalence=0.1),
        dict(max_fpr=True, max_prevalence=0),
        dict(max_fpr=0.1, max_prevalence=np.nan),
    ],
)
def test_conditional_queue_requires_explicit_premise(options):
    with pytest.raises(ValueError):
        ms.allocate_alerts([0.0, 1.0], max_alerts=1, **options)


def test_fpr_bound_for_every_admissible_labeling_including_tied_scores():
    # The rule only uses the scores. Enumerate every admissible binary
    # labelling afterwards, including perfectly reversed scores.
    for n in range(1, 11):
        y = (np.arange(2**n)[:, None] >> np.arange(n)) % 2
        scores = (np.arange(n) ** 2) % 5
        for pi in [0, 0.3, 0.58, 0.9]:
            eligible = y[y.mean(axis=1) <= pi]
            negatives = 1 - eligible
            for rate in [0, 0.15, 0.5, 1.0]:
                kw = dict(max_prevalence=pi, max_fpr=rate)
                r = ms.allocate_alerts(scores, **kw)
                expected = ms.allocate_alerts(scores, return_mask=True, **kw)
                pd.testing.assert_series_equal(expected, r.alert)
                assert r.min_negatives.eq(negatives.sum(axis=1).min()).all()
                fprs = negatives @ r.alert.to_numpy(dtype=int) / negatives.sum(axis=1)
                assert np.all(fprs <= r.fpr_bound.iloc[0]) and r.fpr_bound.iloc[0] <= rate
                assert r.fpr_bound.eq(r.fpr_bound.iloc[0]).all()
                assert r.fpr_bound.iloc[0] == pytest.approx(fprs.max())


def test_python_priority_list_across_signed_boundary():
    v = [2**64 - 1, 2**64 - 2, 0]
    for priorities in [v, np.asarray(v, dtype=object)]:
        assert ms.allocate_alerts(priorities, max_alerts=1).alert.tolist() == [True, False, False]
    with pytest.raises(ValueError, match="64-bit"):
        ms.allocate_alerts([-1, 2**64 - 1], max_alerts=1)


def test_each_group_has_its_own_floor_and_capacity():
    opts = dict(
        max_alerts={"a": 12, "b": 1},
        max_fpr=0.1,
        max_prevalence=0.1,
        max_alert_rate=0.2,
        groups=["a"] * 100 + ["b"] * 42,
    )
    scores = np.arange(142)
    r = ms.allocate_alerts(scores, **opts)
    assert r.limit.unique().tolist() == [9, 1]
    assert r.min_negatives.unique().tolist() == [90, 38]
    assert r.fpr_bound.unique().tolist() == [0.1, 1 / 38]
    pd.testing.assert_series_equal(r.alert, ms.allocate_alerts(scores, return_mask=True, **opts))
    z = ms.allocate_alerts(scores, threshold=140, max_prevalence=0.1, max_fpr=0.1)
    assert z.fpr_bound.unique().tolist() == [2 / 128]
    assert ms.allocate_alerts([], max_prevalence=0.9, max_fpr=0.1).empty
    # Below the assumed negative floor the bound can fail.
    positive = np.r_[np.ones(70), np.zeros(30)]
    fp = r.alert.iloc[:100].to_numpy() @ (1 - positive)
    assert fp / 30 > 0.1
