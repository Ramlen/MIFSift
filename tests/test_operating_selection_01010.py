"""Acceptance checks for an optional operating-point tournament."""

import pickle
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

import mifsift as ms
from mifsift.decision import _Contest, _protect_ranking


def data(n=3200):
    rng = np.random.default_rng(515)
    x = rng.normal(size=n)
    y = (x + 0.4 * rng.normal(size=n) > 1.15).astype(int)
    return pd.DataFrame(dict(signal=x, extra=rng.normal(size=n), loss=rng.uniform(3, 30, n))), y


def model(**kwargs):
    return ms.AutoSelector(effort="light", generation="off", **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(min_recall=-0.1),
        dict(fp_cost=True),
        dict(fn_cost=[1, 2]),
        dict(review_cost=-1),
        dict(max_candidates=0),
        dict(max_candidates=True),
        dict(objective="AP"),
        dict(max_candidates=65),
        dict(protect_ap="yes"),
        dict(fp_cost=np.nan),
    ],
)
def test_bad_policy(kwargs):
    with pytest.raises(ValueError):
        ms.OperatingPolicy(0.05, **kwargs)


def test_invalid_fit():
    x, y = data()
    with pytest.raises(ValueError, match="OperatingPolicy"):
        model(policy=True).fit(x, y)
    with pytest.raises(ValueError, match="Missing cost"):
        model(policy=ms.OperatingPolicy(0.1, fn_cost="unknown")).fit(x, y)
    with pytest.raises(ValueError, match="binary"):
        model(policy=ms.OperatingPolicy(0.1)).fit(x, np.arange(len(y)) % 3)
    with pytest.raises(ValueError, match="fn_cost"):
        model(policy=ms.OperatingPolicy(0.1, fn_cost="loss")).fit(x.assign(loss=-1), y)


def test_audit_cannot_select_or_calibrate():
    x, y = data()
    x.index = np.arange(len(x))[::-1]
    prices = x.loss.copy()
    p = ms.OperatingPolicy(0.1, 0.2, "cost", fp_cost=2, fn_cost="loss", review_cost=0.3)
    op = clone(model(policy=p)).fit(x, y)
    t = op.operating_trials_
    chosen = t[t.winner].iloc[0]
    assert list(chosen.features) == op.selected_features_
    assert len(t) <= p.max_candidates and chosen.feasible and not chosen.protected
    assert "loss" not in set(op.report_.feature) | set(op.required_features_)
    assert "Рабочий порог" in op.to_html()
    pd.testing.assert_series_equal(prices, x.loss)
    held = x.drop(columns="loss")
    pd.testing.assert_frame_equal(op.transform(held), pickle.loads(pickle.dumps(op)).transform(x))
    start = op.sample_["audit_start"]
    assert op.operating_audit_.cost_if_silent.item() == pytest.approx(
        prices.to_numpy()[start:] @ y[start:]
    )
    x.iloc[start:, x.columns.get_loc("loss")] = 1e6
    y[start:] = 1 - y[start:]
    with pytest.warns(ms.UnconfirmedSelectionWarning):
        other = model(policy=p).fit(x, y)
    pd.testing.assert_frame_equal(t, other.operating_trials_)
    assert other.operating_threshold_ == op.operating_threshold_ == chosen.threshold
    assert not other.operating_audit_.feasible.item() and not other.confirmed_features_
    assert other.audit_.reason.item() == "operating_drift"
    with pytest.raises(ValueError, match="operating_drift"):
        model(policy=p, on_unconfirmed="raise").fit(x, y)
    op.set_params(policy=None).fit(held, np.r_[y[:start], 1 - y[start:]])
    assert not hasattr(op, "operating_audit_") and not hasattr(op, "operating_threshold_")


def test_no_feasible_retains_incumbent():
    x, y = data()
    old = model().fit(x, y)
    with pytest.warns(ms.UnconfirmedSelectionWarning, match="operating_infeasible"):
        op = model(policy=ms.OperatingPolicy(0, 1)).fit(x, y)
    assert not op.operating_trials_.feasible.any()
    assert op.operating_trials_.iloc[0].winner
    assert old.selected_features_ == op.selected_features_
    assert not op.confirmed_features_ and not op.operating_audit_.tuning_feasible.item()


def test_missing_class_and_single_tuning_instant():
    x, y = data()
    x["at"] = np.repeat(pd.date_range("2020", periods=3), [1760, 800, 640])
    p = ms.OperatingPolicy(0.05)
    with pytest.warns(ms.UnconfirmedSelectionWarning, match="operating_insufficient"):
        op = model(policy=p).fit(x, y)
    assert op.operating_trials_.empty and np.isnan(op.operating_threshold_)
    assert op.operating_audit_.status.item() == "insufficient"
    y[-640:] = 0
    with pytest.warns(ms.UnconfirmedSelectionWarning, match="insufficient_classes"):
        op = model(policy=p).fit(x.drop(columns="at"), y)
    audit = op.operating_audit_.iloc[0]
    assert np.isfinite(audit.fpr) and np.isnan(audit.recall)
    assert not audit.feasible and audit.status == "insufficient"


@pytest.mark.parametrize("explicit", [True, False])
def test_late_labels_and_shared_units_purged_before_threshold(explicit):
    x, y = data(3000)
    x["at"] = pd.date_range("2026", periods=300, freq="h", tz="UTC").repeat(10)
    x["seen"] = x["at"]
    first = 1800 if explicit else 1650
    boundary = 2100 if explicit else 2030
    x.loc[first : first + 9, "seen"] = x.at[boundary, "at"]
    opts = dict(policy=ms.OperatingPolicy(0.15, fn_cost="loss"))
    if explicit:
        x["unit"] = np.arange(len(x))
        x.loc[first + 10, "unit"] = boundary
        opts["split"] = ms.as_of_split(x, "at", label_available_at="seen", group="unit")
    else:
        opts["schema"] = dict(time="at", label_available_at="seen")
    result = model(**opts).fit(x, y)
    counts = result.operating_trials_.attrs
    assert counts["purged"] == 10 + int(explicit)
    assert counts["calibration_rows"] == boundary - first - counts["purged"]
    assert counts["validation_rows"] == 2400 - boundary


def test_builder_cost_metadata_not_in_transform():
    x, y = data()
    x["at"] = pd.date_range("2024", periods=len(x), freq="min")
    x["party"] = np.arange(len(x)) % 12
    p = ms.OperatingPolicy(0.1, fn_cost="loss")
    op = model(
        policy=p,
        schema={"features": ["signal"]},
        builders=[ms.TemporalFeatures("party", "at", windows=(3,))],
    )
    # The fitted score can meet or miss the operating constraint depending on sklearn.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ms.UnconfirmedSelectionWarning)
        training = op.fit_transform(x, y)
    expected = [] if op.confirmed_features_ else [ms.UnconfirmedSelectionWarning]
    assert [w.category for w in caught] == expected
    assert "loss" not in set(training) | set(op.required_features_)
    future = x.iloc[-40:].drop(columns="loss").copy()
    future["at"] += pd.Timedelta(days=1)
    assert list(op.transform(future)) == list(training)
    with pytest.raises(ValueError, match="cost column"):
        op.set_params(schema={"features": ["loss"]}).fit(x, y)


def test_tied_thresholds_and_monetary_choice_with_sampling():
    # A cheap positive and a costly negative share the lower score.
    y = np.tile([0, 1, 1, 0], 2)
    s = np.tile([0.1, 0.8, 0.5, 0.5], 2)
    sample = SimpleNamespace(
        a=0,
        b=8,
        rows=np.arange(8),
        positions=np.arange(8),
        weights=np.tile([3.0, 1.0, 1.0, 2.0], 2),
    )
    source = {"loss": pd.Series(np.tile([0.0, 20.0, 1.0, 0.0], 2))}
    cuts = []
    for goal in ("recall", "cost"):
        c = _Contest(ms.OperatingPolicy(0.5, 0.4, goal, fp_cost=4, fn_cost="loss"), source, sample)
        rank, cal, check, _ = c._compare(y, s, np.arange(4), np.arange(4, 8), 1)
        assert rank[0] == 1 and check.fpr <= 0.5 and check.recall >= 0.4
        cuts.append(cal.threshold)
    assert cuts == [0.5, 0.8]


def test_ap_guard_only_when_both_feasible_and_no_detection_gain():
    y = np.tile([1, 0], 80)
    probe = SimpleNamespace(time=None, eval_weight=None, start=0, y=y)
    a = dict(feasible=True, recall=0.6, monetary_recall=0.5, validation_ap=1.0)
    b = dict(a, validation_ap=0.5)
    scores = np.column_stack([1 - y, y])

    def guard(entry):
        return _protect_ranking(a, entry, probe, np.arange(len(y)), scores[:, ::-1], scores)

    assert guard(b)
    assert not guard(dict(b, monetary_recall=0.51))
    assert not guard(dict(b, recall=0.61))
    assert not guard(dict(b, feasible=False))


def test_numpy_inputs_and_repeated_transform():
    x, y = data()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ms.UnconfirmedSelectionWarning)
        op = ms.auto_select(
            x.to_numpy(),
            y,
            effort="light",
            policy=ms.OperatingPolicy(
                0.2, 0.2, fn_cost="x2", review_cost=np.array(0.0), max_candidates=1
            ),
        )
    assert op.operating_trials_.shape[0] == 1 and op.audit_.confirmed.item()
    assert op.n_features_in_ == 3 and "x2" not in op.get_feature_names_out()
    assert len(op.transform(x.to_numpy())) == len(x)


@pytest.mark.parametrize("spec", ["null", "[]", "broken", '{"max_fpr":2}'])
def test_invalid_cli_policy(monkeypatch, spec, tmp_path, capsys):
    from mifsift.__main__ import main

    path = tmp_path / "policy.html"
    monkeypatch.setattr(
        "sys.argv", ["mifsift", "unused", "--target", "y", "--policy", spec, "--output", str(path)]
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and "Invalid --policy" in capsys.readouterr().err
    assert not path.exists()
