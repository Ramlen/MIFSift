"""Audit isolation, shared prices, capacity and time-local operating constraints."""

import pickle
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

import mifsift as ms
from mifsift.decision import _Contest
from mifsift.pricing import ProductionPrices


def _data(n=5200):
    rng = np.random.default_rng(42)
    v = rng.normal(size=n)
    x = pd.DataFrame(
        dict(
            cheap=v + rng.normal(0, 0.35, n),
            dear=v,
            other=rng.normal(size=n),
            loss=rng.uniform(30, 300, n),
        )
    )
    y = (v + rng.normal(0, 0.15, n) > 1.1).astype(int)
    return x, y


def _policy():
    return ms.OperatingPolicy(
        0.2,
        0.2,
        objective="cost",
        max_alert_rate=0.25,
        review_cost=3,
        fp_cost=4,
        fn_cost="loss",
        feature_costs={"cheap": 0.1, "dear": 3.0, "other": 0.05},
        feature_resources={"cheap": "shared", "other": "shared"},
        resource_costs={"shared": 0.2},
        max_feature_cost=0.30,
        validation_periods=3,
    )


def _fit(x, y, p, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
        return ms.auto_select(x, y, effort="light", policy=p, **kwargs)


def test_downgrade_to_affordable_model_charge_all_rows_and_lock_before_audit():
    x, y = _data()
    p = _policy()
    op = _fit(x, y, p)
    assert op.feature_cost_ == 0.3
    assert op.required_features_ == op.selected_features_ == ["cheap"]
    assert "over_budget" in set(op.pricing_.status)
    assert op.pricing_.iloc[-1].source == "winner"
    assert op.operating_trials_.feature_cost.max() <= 0.30
    assert op.operating_audit_.iloc[0].total_feature_cost == pytest.approx(
        0.3 * op.operating_audit_.rows.item()
    )
    blocks = op.operating_periods_
    assert set(blocks.phase) == {"validation", "audit"} and len(blocks) == 6
    assert all(blocks.alert_rate <= p.max_alert_rate)
    q = op.operating_trials_.query("winner").iloc[0]
    assert q.pass_fraction == 1 and q.feasible
    assert clone(op).policy == p
    assert list(pickle.loads(pickle.dumps(op)).transform(x[["cheap"]])) == ["cheap"]
    html = op.to_html()
    assert "Стоимость расчёта признаков" in html and "Устойчивость порога" in html
    n = int(op.operating_audit_.rows.item())
    y[-n:] = 1 - y[-n:]
    x.loc[len(x) - n :, "loss"] = 1e9
    alt = _fit(x, y, p)
    assert alt.operating_threshold_ == op.operating_threshold_
    pd.testing.assert_frame_equal(alt.operating_trials_, op.operating_trials_)
    pd.testing.assert_frame_equal(alt.pricing_, op.pricing_)
    assert not alt.operating_audit_.feasible.item() and not alt.confirmed_features_


def test_unpriced_or_prohibitively_expensive_inputs_never_leak_into_fallback():
    x, y = _data()
    p = ms.OperatingPolicy(0.0, 1.0, feature_costs={"cheap": 0.1}, max_feature_cost=0.1)
    op = _fit(x, y, p)
    assert op.selected_features_ == ["cheap"] and op.feature_cost_ == 0.1
    assert not op.confirmed_features_ and "unpriced" in set(op.pricing_.status)
    assert not op.operating_trials_.feasible.any()
    with pytest.raises(ValueError, match="No priced candidate"):
        _fit(x, y, replace(p, max_feature_cost=0.01))
    with pytest.raises(ValueError, match="original input"):
        _fit(x, y, replace(p, feature_costs={"typo": 1}))
    y[int(len(y) * 0.55) : int(len(y) * 0.8)] = 0
    op = _fit(x, y, p)
    assert op.feature_cost_ <= p.max_feature_cost and set(op.required_features_) <= {"cheap"}


def test_derived_features_and_resources_are_debited_once_with_decimal_thresholds():
    p = replace(_policy(), generation_cost=0.05, max_feature_cost=0.45)
    recipes = [
        dict(feature="ratio", sources=("cheap", "other")),
        dict(feature="square", sources=("cheap",)),
    ]
    op = SimpleNamespace(family="tabular_light", operator=SimpleNamespace(_recipes_=recipes))
    fields = ["tabular_light__ratio", "tabular_light__square"]
    origins = {c: "tabular_light" for c in fields}
    origins["cheap"] = "input"
    prices = ProductionPrices(p, ["cheap", "dear", "other"], origins, {op.family: op}, {})
    assert prices.quote(["cheap", *fields], "trial") == 0.45
    assert prices.records[-1]["inputs"] == ("cheap", "other")
    assert set(prices.records[-1]["computed"]) == set(fields)
    lower = ProductionPrices(
        replace(p, max_feature_cost=np.nextafter(0.45, 0)),
        ["cheap", "dear", "other"],
        origins,
        {op.family: op},
        {},
    )
    assert lower.quote(fields) is None


def test_builder_charges_the_original_input_columns():
    n = 3800
    rng = np.random.default_rng(567)
    x = pd.DataFrame(
        {
            "t": pd.date_range("2022", periods=n, freq="min"),
            "group": np.arange(n) % 5,
            "v": rng.normal(size=n),
        }
    )
    builder = ms.DecayFeatures("group", "t", "v", half_lives="5min", statistics="mean")
    y = (builder.fit_transform(x).iloc[:, 0] > 0).to_numpy(dtype=int, copy=True)
    y[::39] = 1 - y[::39]
    p = ms.OperatingPolicy(
        0.25,
        0.3,
        feature_costs={"t": 0, "group": 0.1, "v": 0.2},
        generation_cost=0.1,
        max_feature_cost=0.4,
    )
    op = _fit(x, y, p, builders=[builder])
    assert op.feature_cost_ == 0.4
    assert set(op.pricing_.iloc[-1].inputs) == set(x) == set(op.required_features_)
    with pytest.raises(ValueError, match="No priced candidate"):
        _fit(x, y, replace(p, feature_costs={"t": 0.0, "v": 0.1}), builders=[builder])


def _contest(p, n):
    sample = SimpleNamespace(a=0, b=n, rows=np.arange(n), positions=np.arange(n), weights=None)
    return _Contest(p, {}, sample)


def test_rate_can_pass_pooled_but_fail_late_period_and_missing_class_counts():
    y = np.tile([0, 1], 60)
    s = y.astype(float)
    s[-40::2] = 1.0
    p = ms.OperatingPolicy(0.4, 0.8, validation_periods=3)

    def check(policy, stamps=None):
        return _contest(policy, len(y))._check(
            y, s, 0.5, np.arange(len(y)), stamps, 0, "validation"
        )

    pooled = check(p)
    assert pooled.fpr < 0.4 and pooled.recall == 1 and not pooled.feasible
    assert pooled.periods_passed == 2
    assert check(replace(p, min_pass_fraction=2 / 3)).feasible
    short = check(replace(p, min_pass_fraction=0.25), np.zeros(len(y)))
    assert not short.feasible and short.periods_checked == 1
    y[-40:] = 1
    without_negatives = check(p)
    assert not without_negatives.feasible and without_negatives.periods_passed == 2
    assert without_negatives.attrs["periods"][-1]["status"] == "insufficient"


def test_recall_in_money_prefers_larger_loss_before_ap():
    # Calibrated to the same allowance of one actual alert.
    y = np.tile([0, 1, 1, 1, 0, 0], 2)
    s1 = np.tile([0.1, 0.9, 0.7, 0.5, 0.5, 0.2], 2)
    s2 = np.tile([0.1, 0.7, 0.5, 0.9, 0.5, 0.2], 2)
    sample = SimpleNamespace(a=0, b=12, rows=np.arange(12), positions=np.arange(12), weights=None)
    p = ms.OperatingPolicy(0.5, objective="monetary_recall", max_alerts=1, fn_cost="loss")
    source = {"loss": pd.Series(np.tile([0.0, 5.0, 1.0, 90.0, 0.0, 0.0], 2))}

    def compare(score, policy):
        c = _Contest(policy, source, sample)
        return c._compare(y, score, np.arange(6), np.arange(6, 12), 2)

    cheap, expensive = compare(s1, p), compare(s2, p)
    assert expensive[0] > cheap[0]
    assert expensive[2].alerts == cheap[2].alerts == 1
    assert not compare(s1, replace(p, min_monetary_recall=0.5))[0][0]
    assert compare(s2, replace(p, min_monetary_recall=0.5))[0][0]


@pytest.mark.parametrize(
    "kw",
    [
        dict(max_alerts=True),
        dict(max_alert_rate=1.1),
        dict(min_monetary_recall=-1),
        dict(validation_periods=0),
        dict(validation_periods=1.5),
        dict(validation_periods=33),
        dict(min_pass_fraction=0),
        dict(generation_cost=-0.1),
        dict(max_feature_cost=-0.1),
        dict(max_feature_cost=2.0),
        dict(feature_costs={"x": np.nan}),
        dict(resource_costs={"extra": 1}),
        dict(feature_costs={"a": 0}, feature_resources={"b": "k"}, resource_costs={"k": 0.1}),
    ],
)
def test_bad_production_policies(kw):
    with pytest.raises(ValueError):
        ms.OperatingPolicy(0.1, **kw)
