"""Automatic search decisions must not depend on the held-out outcomes."""

import pickle
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

import mifsift as ms
from mifsift import auto_policy
from mifsift.auto_policy import _evidence
from mifsift.auto_search import _Probe


def data():
    rng = np.random.default_rng(591)
    x = pd.DataFrame(rng.normal(size=(3000, 5)), columns=list("abcde"))
    y = rng.binomial(1, np.where(x.a > 0.6, 0.89, 0.04))
    return x, y


def test_numeric_object_prefix_can_be_followed_by_unknown_levels():
    rng = np.random.default_rng(42)
    x = pd.DataFrame(
        dict(cat=rng.integers(0, 4, 1200).astype(object), amount=rng.normal(size=1200))
    )
    x.loc[340:359, "cat"] = "unknown"
    x.loc[360, "cat"] = pd.NA
    before = x.copy()
    y = rng.binomial(1, 0.2, size=len(x))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
        fs = ms.auto_select(x, y)
    assert "cat" in fs.signal_report_.feature.tolist()
    pd.testing.assert_frame_equal(x, before)
    actual = auto_policy._numeric_values(x.cat)
    assert np.isnan(actual[340:361]).all()
    np.testing.assert_array_equal(actual[:340], x.cat.to_numpy()[:340])


def test_single_stable_signal_skips_and_reports():
    x, y = data()
    fit = ms.auto_select(x, y)
    assert fit.generation_ == {}
    plan = fit.generation_plan_
    assert set(plan.reason) == {"single_signal", "no_time"}
    assert plan.action.eq("skip").all()
    assert fit.signal_report_.query("supported").feature.tolist() == ["a"]
    assert fit.validation_blocks_.rows.sum() == fit.sample_["tuning"]
    assert len(fit.validation_blocks_) == 3
    assert "План генерации" in fit.to_html()
    assert fit.required_features_ == [c for c in x if c in fit.selected_features_]
    forced = ms.auto_select(x, y, generation="always")
    assert "tabular_light" in forced.generation_
    assert forced.selection_checks_.empty and forced.signal_report_.empty


def test_joint_signal_and_replay_with_only_required_fields():
    x, _ = data()
    y = (x.a * x.b < 0).astype(int)
    y.iloc[::13] = 1 - y.iloc[::13]
    fit = ms.auto_select(x.iloc[:2500], y.iloc[:2500], effort="light")
    assert set(fit.signal_report_.query("supported").feature) >= {"a", "b"}
    assert fit.generation_plan_.reason.tolist() == ["interaction"]
    assert "tabular_light" in fit.generation_
    test = x.iloc[2500:]
    z = fit.transform(test)
    op = pickle.loads(pickle.dumps(fit))
    small = test[op.required_features_]
    pd.testing.assert_frame_equal(z, op.transform(small))
    pd.testing.assert_frame_equal(z, pd.concat(op.transform_batches(small, batch_size=37)))


def test_policy_is_locked_before_audit_and_strict_refit_invalidates_state():
    x, y = data()
    op = ms.AutoSelector(on_unconfirmed="raise").fit(x, y)
    check_is_fitted(op)
    y[-600:] = 0
    with pytest.warns(ms.UnconfirmedSelectionWarning):
        unconfirmed = ms.auto_select(x, y)
    assert unconfirmed.confirmed_features_ == []
    assert unconfirmed.selected_features_ == op.selected_features_
    for table in ("generation_plan_", "signal_report_", "selection_checks_", "validation_blocks_"):
        pd.testing.assert_frame_equal(getattr(unconfirmed, table), getattr(op, table))
    with pytest.raises(ValueError, match="unconfirmed"):
        op.fit(x, y)
    with pytest.raises(NotFittedError):
        check_is_fitted(op)
    with pytest.raises(NotFittedError):
        op.transform(x)
    with pytest.raises(ValueError, match="no_candidates"):
        ms.auto_select(x.assign(a=1)[["a"]], y, on_unconfirmed="raise")


@pytest.mark.parametrize(
    "kw",
    [
        dict(generation=False),
        dict(generation="yes"),
        dict(on_unconfirmed=None),
        dict(on_unconfirmed="ignore"),
    ],
)
def test_bad_policy_is_rejected(kw):
    with pytest.raises(ValueError, match=next(iter(kw))):
        ms.auto_select(*data(), **kw)


def test_no_generation_still_cleans_and_does_not_run_histories():
    x, y = data()
    x["history"] = [[0, v] for v in x.a]
    x["copy"] = x.a
    op = ms.auto_select(x, y, generation="off")
    assert "arrays" in set(op.generation_plan_.family)
    assert op.generation_plan_.action.eq("skip").all()
    assert not op.generation_
    assert "copy" not in op.selected_features_
    assert "history" not in op.required_features_
    pd.testing.assert_frame_equal(op.transform(x), x[op.selected_features_])


def test_late_labels_and_tied_events_are_purged_from_discovery_split():
    x, y = data()
    time = np.arange(len(y)) // 7
    known = time + 2
    cut = len(y) // 2
    idx = np.arange(len(y))
    exclude = (idx < cut) & (known >= time[cut])
    s = SimpleNamespace(y=y, values=x, probe=SimpleNamespace(train_weight=None), shortlist=[])

    def screen():
        return _evidence(s, list(x), time, known, 2**24)[0]

    before = screen()
    assert before.attrs["early_rows"] == cut - exclude.sum()
    s.y[exclude] = 1 - y[exclude]
    pd.testing.assert_frame_equal(before, screen())
    assert _evidence(s, list(x), time, known, 256)[1] == "limited_support"
    s.probe.train_weight = np.ones(len(y))
    assert _evidence(s, list(x), time, known, 2**24)[1] == "limited_support"


def test_null_does_not_force_formulas_and_limits_probe_width():
    rng = np.random.default_rng(992)
    x = pd.DataFrame(rng.normal(size=(3000, 40)), columns=[f"v{i}" for i in range(40)])
    y = rng.binomial(1, 0.1, len(x))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
        op = ms.auto_select(x, y, effort="light")
    assert len(op.signal_report_) == 16
    assert op.signal_report_.attrs["trend_threshold"] > 3
    assert op.generation_plan_.reason.tolist() == ["weak_signal"]
    assert op.generation_ == {}


def test_permutations_preserve_blocks_and_extra_columns_as_a_group():
    x = np.arange(60).reshape(20, 3)
    groups = np.array_split(np.arange(20), 3)
    model = SimpleNamespace(predict_proba=lambda z: z.copy())
    probe = SimpleNamespace(groups=groups, _fit=lambda names: (model, x))

    def samples():
        return list(_Probe.shuffled(probe, ("fixed", "b", "c"), {"b", "c"}))

    rows = samples()
    assert len(rows) == 7
    np.testing.assert_array_equal(rows, samples())
    for z in rows:
        np.testing.assert_array_equal(z[:, 0], x[:, 0])
        np.testing.assert_array_equal(z[:, 2] - z[:, 1], np.ones(20))
        for block in groups:
            np.testing.assert_array_equal(np.sort(z[block, 1]), x[block, 1])
    assert not np.array_equal(rows[0], x)


@pytest.mark.parametrize(
    "wins, expected, reason",
    [(7, False, "extra_signal"), (5, True, "weak_extras"), (6, True, "compact")],
)
def test_joint_shuffle_can_protect_an_extra_input(monkeypatch, wins, expected, reason):
    policy = auto_policy.GenerationPolicy("auto")
    policy.supported = ["a"]
    policy.kind = "single_signal"
    old = dict(features=("a", "b"), tune_ap=0.55)
    small = dict(features=("a",), tune_ap=0.548)
    probe = SimpleNamespace(
        valid=True,
        score=lambda names: (0, 0.05),
        predict=lambda names: None,
        start=0,
        y=np.zeros(6),
        time=None,
        eval_weight=None,
    )
    search = SimpleNamespace(best=old, trials=[old, small], probe=probe, stage="light")
    monkeypatch.setattr(auto_policy, "_paired_error", lambda *args: 0.01)
    monkeypatch.setattr(auto_policy, "_wins", lambda *args: (wins, 7))
    monkeypatch.setattr(
        auto_policy,
        "block_scores",
        lambda p, names: np.full(3, {0: 0.05, 1: 0.548, 2: 0.55}[len(names)]),
    )
    policy.compact(search, {"a": "input", "b": "input"})
    assert (search.best is small) == expected
    assert policy.finish()[1].reason.tolist() == [reason]
    policy.compact(search, {"a": "input", "b": "input"})
    assert len(policy.checks) == 1


def test_saturation_and_pairwise_blind_spot_are_different():
    policy = auto_policy.GenerationPolicy("auto")
    policy.kind = "weak_signal"
    search = SimpleNamespace(probe=SimpleNamespace(valid=True))
    assert policy.allow("medium", "geometry_medium", search)
    assert not policy.allow("medium", "tabular_medium", search)
    policy.saturated = True
    assert not policy.allow("heavy", "geometry_heavy", search)
    assert policy.allow("heavy", "segments", search)
    assert policy.finish()[0].reason.tolist() == [
        "geometry_probe",
        "weak_signal",
        "saturated",
        "history",
    ]
