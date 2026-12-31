"""Independent enumeration of every binary completion of small fixed decision cohorts."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

import mifsift as ms

METRICS = ("total_cost", "recall", "fpr", "monetary_recall")


def _enumerate(
    y,
    baseline,
    candidate,
    *,
    fp_cost,
    fn_cost,
    review_cost,
    sample_weight,
    baseline_feature_cost,
    candidate_feature_cost,
):
    missing = np.isnan(y)
    truth = np.tile(y, (1 << missing.sum(), 1))
    truth[:, missing] = list(product([0, 1], repeat=missing.sum()))
    pos, neg = truth * sample_weight, (1 - truth) * sample_weight

    def summary(decision, price):
        def ratio(mass):
            with np.errstate(invalid="ignore"):
                return (mass * decision).sum(axis=1) / mass.sum(axis=1)

        total = (
            neg * decision * fp_cost
            + pos * (1 - decision) * fn_cost
            + sample_weight * (decision * review_cost + price)
        )
        return {
            "total_cost": total.sum(axis=1),
            "fpr": ratio(neg),
            "recall": ratio(pos),
            "monetary_recall": ratio(pos * fn_cost),
        }

    a, b = summary(baseline, baseline_feature_cost), summary(candidate, candidate_feature_cost)
    return {k: (a[k], b[k], b[k] - a[k]) for k in a}


@pytest.mark.parametrize("seed", range(24))
def test_paired_bounds_match_enumeration(seed):
    rng = np.random.default_rng(seed)
    n = 8
    a, b = rng.integers(2, size=(2, n))
    y = rng.integers(2, size=n).astype(float)
    y[rng.permutation(n)[: seed % (n + 1)]] = np.nan
    w = rng.integers(0, 4, size=n) / 3
    w[0] = 1.0
    kw = dict(
        fp_cost=rng.uniform(size=n),
        fn_cost=rng.integers(10, size=n),
        review_cost=rng.uniform(size=n),
        sample_weight=w,
        baseline_feature_cost=0.07,
        candidate_feature_cost=0.03,
    )
    table = ms.compare_alerts(y, a, b, **kw).set_index("metric")
    assert set(table.index) == set(METRICS)
    assert table.changed_pending.eq((np.isnan(y) & (a != b)).sum()).all()
    for metric, arrays in _enumerate(y, a, b, **kw).items():
        r = table.loc[metric]
        for tag, series in zip(("baseline", "candidate", "delta"), arrays, strict=True):
            valid = series[np.isfinite(series)]
            expected = (valid.min(), valid.max()) if len(valid) else (np.nan, np.nan)
            np.testing.assert_allclose([r[tag + "_lower"], r[tag + "_upper"]], expected, atol=1e-12)
            if not len(valid):
                assert r.status == "undefined"
            elif len(valid) < len(series):
                assert r.status == "may_be_undefined"


def test_observed_queue_matches_decision_cost_and_own_price():
    y = np.array([0, 1, 0, 1, 1])
    s = np.array([0.88, 0.2, 0.14, 0.2, 0.92])
    a = s >= 0.2
    b = ms.allocate_alerts(s, max_alerts=3, return_mask=True)
    kw = dict(fp_cost=3, fn_cost=[5, 50, 75, 4, 8], review_cost=0.1)
    report = ms.compare_alerts(
        y, a, b, baseline_feature_cost=0.04, candidate_feature_cost=0.05, **kw
    )
    assert report.status.eq("observed").all()
    first = ms.decision_cost(y, s, 0.2, feature_cost=0.04, **kw).iloc[0]
    second = ms.decision_cost(y, b, 0.5, feature_cost=0.05, **kw).iloc[0]
    for r in report.itertuples():
        assert r.baseline_lower == pytest.approx(first[r.metric])
        assert r.candidate_lower == pytest.approx(second[r.metric])
        assert r.delta_lower == r.delta_upper == pytest.approx(second[r.metric] - first[r.metric])


def test_pending_on_shared_decisions_cancels_even_with_large_amounts():
    y = [1, 0, None, None]
    a = [0, 1, 0, 1]
    b = [0, 0, 0, 1]
    table = ms.compare_alerts(y, a, b, fn_cost=[1e25, 1, 1e28, 1], fp_cost=2, review_cost=0.5)
    assert table.known.eq(2).all() and table.pending.eq(2).all()
    assert table.changed_pending.eq(0).all()
    r = table.set_index("metric").loc["total_cost"]
    assert r.candidate_lower < r.candidate_upper
    assert r.delta_lower == r.delta_upper == -2.5


def test_identical_queues_point_identify_every_defined_delta():
    q = [True, False, True, False]
    table = ms.compare_alerts([np.nan] * 4, q, q, fp_cost=5)
    assert table.delta_lower.eq(0).all() and table.delta_upper.eq(0).all()
    assert len(table[table.status == "may_be_undefined"]) == 3
    assert table.baseline_lower.lt(table.baseline_upper).all()


def test_future_labels_hidden_before_validation_including_cutoff_and_nat():
    base = pd.Timestamp("2026", tz="UTC")
    times = pd.to_datetime([base, base + pd.Timedelta("1h"), pd.NaT, base])
    kw = dict(available_at=times, cutoff=times[1].tz_convert("Asia/Shanghai"))
    a, b = [1, 1, 0, 0], [1, 0, 0, 1]
    x = ms.compare_alerts([1, 0, 1, 0], a, b, **kw)
    z = ms.compare_alerts([1, "pending", pd.NA, 0], a, b, **kw)
    assert x.known.eq(2).all() and x.changed_pending.eq(1).all()
    pd.testing.assert_frame_equal(x, z)
    with pytest.raises(ValueError, match="timezones"):
        ms.compare_alerts([1, 1, 1, 0], a, b, available_at=times, cutoff=base.tz_localize(None))


def test_blocks_retain_source_order_and_handle_zero_exposure():
    report = ms.compare_alerts(
        pd.Series([pd.NA, 0, 1, 1], dtype="Int8"),
        [0, 1, 0, 1],
        [1, 0, 1, 0],
        fn_cost=[0, 5, 0, 1],
        blocks=["b", "b", "a", "a"],
    )
    assert report.block.tolist() == ["b"] * 4 + ["a"] * 4
    stats = report.set_index(["block", "metric"])
    assert stats.loc[("a", "fpr"), "status"] == "undefined"
    assert stats.loc[("b", "monetary_recall"), "status"] == "undefined"
    assert stats.loc[("b", "recall"), "status"] == "may_be_undefined"
    assert stats.loc[("b", "recall"), "delta_lower"] == 1
    assert stats.loc[("a", "monetary_recall"), "delta_upper"] == -1


@pytest.mark.parametrize(
    "extra",
    [
        {"y": [0, 1, 2]},
        {"baseline": [0, 0.7, 1]},
        {"candidate": [1, None, 0]},
        {"baseline": [0, 1]},
        {"y": [0, 1, complex(1)]},
        {"blocks": [0, np.nan, 0]},
        {"available_at": [pd.NaT] * 3},
        {"cutoff": "2026"},
        {"review_cost": -1},
        {"sample_weight": [0, 0, 1], "blocks": [0, 0, 1]},
        {"fn_cost": [0, 2, np.inf]},
        {"candidate_feature_cost": [0, 1, 0]},
        {"baseline_feature_cost": -0.1},
        {"sample_weight": [1e308, 1, 0], "fn_cost": 2.0},
        {"sample_weight": 1.0},
        {"candidate": pd.Series([1, 1, 1], index=[1, 0, 2])},
    ],
)
def test_bad_input(extra):
    args = dict(y=pd.Series([0, 0, 1]), baseline=[0, 1, 0], candidate=[1, 0, 1])
    with pytest.raises(ValueError):
        ms.compare_alerts(**dict(args, **extra))
    with pytest.raises(ValueError):
        ms.compare_alerts([], [], [])


def test_memory_before_converting_inputs(monkeypatch):
    monkeypatch.setattr("mifsift.memory_guard.resources.memory_budget", lambda: 1024)
    with pytest.raises(MemoryError, match="compare_alerts"):
        ms.compare_alerts(np.zeros(50), np.ones(50), np.zeros(50))
