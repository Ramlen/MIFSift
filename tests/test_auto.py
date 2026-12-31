"""The automatic policy is nested, chronology-aware and safe to reproduce."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import mifsift as ms


def table(n=1600):
    rng = np.random.default_rng(215)
    x = rng.normal(size=n)
    df = pd.DataFrame(dict(signal=x, extra=rng.normal(size=n), noise=rng.normal(size=n)))
    df["fraud"] = rng.binomial(1, np.where(x > 1, 0.86, 0.01))
    return df


def journal(n=2400):
    df = table(n)
    df["customer_id"] = np.arange(n) % 10
    df["timestamp"] = pd.date_range("2021", periods=n // 10, freq="min").repeat(10)
    rng = np.random.default_rng(672)
    df["channel"] = rng.choice(["app", "pos", "web"], n)
    df["device_id"] = rng.integers(0, 30, n)
    df["fraud"] = rng.binomial(1, np.where(df.signal.shift(10) > 1, 0.94, 0.002))
    return df


def test_estimator_contract_and_pipeline():
    data = table()
    x = data.drop(columns="fraud")
    fresh = ms.AutoSelector()
    assert fresh.get_params() == dict(
        effort="medium",
        schema=None,
        tabular=True,
        generation="auto",
        on_unconfirmed="warn",
        review="auto",
        split=None,
        builders=None,
        family_tournament="auto",
        policy=None,
        search_mode="adaptive",
        positive_label=None,
        pair_search="auto",
    )
    legacy = clone(fresh)
    del legacy.tabular
    del legacy.search_mode
    assert clone(legacy).search_mode == "full"
    assert clone(legacy).tabular is False
    with pytest.raises(NotFittedError):
        fresh.transform(x)
    clf = make_pipeline(fresh.set_params(effort="light"), StandardScaler(), LogisticRegression())
    clf.fit(x.iloc[:1200], data.fraud.iloc[:1200])
    assert "signal" in fresh.selected_features_ and fresh.audit_.iloc[0].confirmed
    names = fresh.get_feature_names_out(x.columns)
    assert list(names) == list(fresh.transform(x))
    assert clf.predict_proba(x.iloc[1200:]).shape == (400, 2)
    assert not hasattr(clone(fresh), "report_")
    with pytest.raises(ValueError, match="input_features"):
        fresh.get_feature_names_out(["bad"])
    with pytest.raises(ValueError, match="effort"):
        fresh.set_params(effort="huge").fit(x, data.fraud)
    assert not hasattr(fresh, "report_")


def test_levels_repeat_all_previous_proposals_and_audit_is_locked():
    df = table(1000)
    earlier = None
    for effort in ("light", "medium", "heavy"):
        result = ms.auto_select(df, "fraud", effort=effort)
        if earlier is not None:
            pd.testing.assert_frame_equal(
                result.trials_.iloc[: len(earlier), :-1], earlier.iloc[:, :-1]
            )
        earlier = result.trials_
        assert result.trials_.winner.sum() == 1
        assert result.confirmed_features_ == result.selected_features_
    assert {"mrmr", "extra_trees", "pair_mi", "sklearn_mi", "jmi"} <= set(result.screening_.method)
    assert "beam_mdl" in set(result.generation_plan_.family)
    assert (
        "beam_mdl" in ms.auto_select(df, "fraud", effort="heavy", generation="always").generation_
    )
    changed = df.copy()
    changed.loc[800:, "fraud"] = 0
    with pytest.warns(ms.UnconfirmedSelectionWarning):
        later = ms.auto_select(changed, "fraud", effort="heavy")
    assert later.selected_features_ == result.selected_features_
    assert later.confirmed_features_ == []
    assert later.audit_.iloc[0].decision == "provisional"
    pd.testing.assert_frame_equal(later.trials_, result.trials_)
    pd.testing.assert_frame_equal(later.screening_, result.screening_)


def test_raw_categories_nullable_and_index_remain_unmodified():
    df = table()
    df["level"] = pd.Categorical(np.where(df.signal > 1, "hi", "lo"))
    df.loc[::23, "level"] = None
    df["noise"] = pd.array(df.noise.round(), dtype="Int64")
    df.index = np.arange(len(df)) // 2
    raw = df[["level", "noise"]]
    op = ms.AutoSelector("light")
    actual = op.fit_transform(raw, df.fraud)
    assert "level" in actual and str(actual.level.dtype) == "category"
    pd.testing.assert_frame_equal(actual, raw[op.selected_features_])
    pd.testing.assert_frame_equal(actual, pd.concat(op.transform_batches(raw, batch_size=51)))
    with pytest.raises(ValueError, match="Missing"):
        op.transform(raw.drop(columns="level"))


def test_event_detection_history_and_batches():
    df = journal()
    train, test = df.iloc[:1800], df.iloc[1800:].drop(columns="fraud")
    op = ms.auto_select(train, "fraud", effort="heavy")
    assert op.schema_["entity"] == "customer_id"
    assert op.schema_["links"] == ["device_id"]
    assert op.schema_["events"] == ["channel"]
    assert set(op.generation_) >= {
        "paths",
        "states",
        "intervals_and_patterns",
        "segments",
        "windows",
    }
    assert any("signal" in c and "__" in c for c in op.selected_features_)
    assert set(op._context_).isdisjoint({"fraud", "target"})
    out = op.transform(test)
    pd.testing.assert_frame_equal(out, op.transform(test[op.required_features_]))
    pd.testing.assert_frame_equal(out, op.transform(test, context=train), check_exact=False)
    pd.testing.assert_frame_equal(
        out, pd.concat(op.transform_batches(test, batch_size=7)), check_exact=False
    )
    pd.testing.assert_frame_equal(out.iloc[:72], op.transform(test.iloc[:72]), check_exact=False)
    pd.testing.assert_frame_equal(out, pickle.loads(pickle.dumps(op)).transform(test))
    with pytest.raises(ValueError, match="strictly earlier"):
        op.transform(test, context=test)
    with pytest.raises(ValueError, match="Sort"):
        op.transform(test.iloc[::-1])
    with pytest.raises(ValueError, match="batch_size"):
        list(op.transform_batches(test, batch_size=0))


def test_ragged_histories_and_symbolic_series():
    df = table(1200)
    raw = pd.DataFrame(
        {
            "history": [[0.1, v] if i % 25 else [] for i, v in enumerate(df.signal)],
            "steps": [["A", "B"] if i % 2 else ["B", "A"] for i in df.index],
        }
    )
    op = ms.AutoSelector("heavy").fit(raw, df.fraud)
    assert op.schema_["sequences"] == ["history"] and op.schema_["symbols"] == ["steps"]
    assert {"arrays", "array_states", "array_markov"} <= set(op.generation_)
    assert op.audit_.iloc[0].confirmed
    assert "history" not in op.selected_features_
    pd.testing.assert_frame_equal(
        op.transform(raw), pd.concat(op.transform_batches(raw, batch_size=71)), check_exact=False
    )


def test_ambiguous_keys_require_schema():
    df = journal(600)
    df["user_id"] = 1
    df["event_time"] = df.timestamp
    with pytest.raises(ValueError, match="Ambiguous time"):
        ms.auto_select(df, "fraud")
    with pytest.raises(ValueError, match="Ambiguous entity"):
        ms.auto_select(df, "fraud", schema={"time": "timestamp"})
    op = ms.auto_select(
        df, "fraud", effort="light", schema={"entity": "customer_id", "time": "timestamp"}
    )
    assert {"user_id", "event_time"} <= set(op.schema_["ignored"])
    with pytest.raises(ValueError, match="schema"):
        ms.auto_select(table(), "fraud", schema={"unknown": 1})
    with pytest.raises(ValueError, match="schema"):
        ms.auto_select(table().assign(client=1), "fraud")
    fixed = ms.auto_select(
        table().assign(client=1), "fraud", effort="light", schema={"mode": "table"}
    )
    assert "signal" in fixed.selected_features_


def test_sparse_events_and_no_useful_inputs():
    df = table(600)
    with pytest.raises(ValueError, match="classes"):
        ms.auto_select(df.assign(fraud=0), "fraud")
    with pytest.raises(ValueError, match="index"):
        ms.AutoSelector().fit(df, df.fraud.iloc[::-1])
    no_input = df[["fraud"]].assign(constant=1)
    op = ms.auto_select(no_input, "fraud")
    assert op.selected_features_ == [] and op.transform(no_input).shape == (600, 0)
    assert op.audit_.iloc[0].decision == "empty"


def test_low_memory_guard_and_streaming(monkeypatch):
    import mifsift.auto as auto

    df = journal()
    op = ms.auto_select(df, "fraud", effort="light")
    monkeypatch.setattr(auto, "memory_limit", lambda: 32768)
    with pytest.raises(MemoryError, match="transform_batches"):
        op.transform(df)
    monkeypatch.setattr(auto, "memory_limit", lambda: 16 << 20)
    parts = list(op.transform_batches(df, batch_size=20))
    assert sum(map(len, parts)) == len(df)
    assert len(set(part.timestamp.min() for part in [df.loc[x.index] for x in parts])) == len(parts)


def test_multiclass_selection_does_not_call_binary_discovery():
    df = table(1200)
    labels = np.digitize(df.signal, [-0.6, 0.55])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        op = ms.AutoSelector("heavy", generation="always").fit(df.drop(columns="fraud"), labels)
    assert op.audit_.iloc[0].metric == "macro_ap"
    assert set(op.generation_) == {"tabular_light", "tabular_medium", "tabular_heavy"}
    assert "signal" in op.selected_features_


def test_delayed_history_replayed_without_pending_labels():
    x = journal(1200)
    x["label_available_at"] = x.timestamp
    # Half of the events have no usable label. Their attributes remain visible.
    x.loc[x.index // 10 % 2 == 0, "label_available_at"] = pd.NaT
    x.loc[x.label_available_at.isna(), "fraud"] = np.nan
    a = ms.auto_select(x, "fraud", effort="heavy")
    assert set(a.generation_) >= {
        "windows",
        "paths",
        "intervals_and_patterns",
        "states",
        "segments",
    }
    assert a.generation_["windows"].attrs["n_discovery"] == a.sample_["discovery"]
    assert a.generation_["paths"].n_scored.eq(a.sample_["discovery"]).all()
    assert a.generation_["states"].n_scored.eq(a.sample_["discovery"]).all()
    assert a.sample_["purged"] == 600
    assert a.generation_["windows"].iloc[0].score > 0.2
    bad = x.fillna({"fraud": 1})
    b = ms.auto_select(bad, "fraud", effort="heavy")
    pd.testing.assert_frame_equal(a.trials_, b.trials_)
    pd.testing.assert_frame_equal(a.transform(x), b.transform(bad))


def test_unsafe_keys_and_history_limits_are_visible():
    data = journal(600)
    with pytest.raises(ValueError, match="target proxy"):
        ms.auto_select(data.assign(customer_id=1 - data.fraud), "fraud", effort="light")
    result = ms.auto_select(data.assign(device_id=1 - data.fraud), "fraud", effort="light")
    assert result.report_.set_index("feature").loc["device_id", "reason"] == "target_proxy"
    with pytest.raises(ValueError, match="schema"):
        ms.auto_select(table().assign(merchant="vendor"), "fraud")
    t = table()
    for i in range(5):
        t[f"seq{i}"] = [[v] for v in t.signal]
    result = ms.auto_select(t, "fraud", effort="light")
    assert result.schema_["limited"] == ["seq4"]
    assert result.report_.set_index("feature").loc["seq4", "reason"] == "source_limit"


def test_graph_only_carry_expires_inactive_entities():
    from mifsift.auto import _carry

    data = pd.DataFrame(
        {"client": range(800), "timestamp": pd.date_range("2020", periods=800, freq="h")}
    )
    short = _carry(data, ("client", "timestamp"), 1, False)
    pd.testing.assert_frame_equal(short, data.tail(25))
    pd.testing.assert_frame_equal(_carry(data, ("client", "timestamp"), 7, True), data)


def test_positive_label_controls_all_automatic_choices_and_costs():
    data = table(n=3400)
    y = data.pop("fraud").to_numpy()
    names = np.where(y, "fraud", "legit")
    kw = dict(effort="light", policy=ms.OperatingPolicy(max_fpr=0.25, min_recall=0))
    model = ms.auto_select(data, y, **kw)
    named = ms.auto_select(data, names, positive_label="fraud", **kw)
    inverse = ms.auto_select(data, 1 - y, positive_label=0, **kw)
    assert model.selected_features_ == named.selected_features_ == inverse.selected_features_
    assert named.classes_.tolist() == ["legit", "fraud"]
    assert inverse.positive_label_ == 0 and named.positive_label_ == "fraud"
    assert clone(named).positive_label == "fraud"
    assert "Положительный класс · fraud" in named.to_html()
    for other in (named, inverse):
        pd.testing.assert_frame_equal(model.trials_, other.trials_)
        pd.testing.assert_frame_equal(
            model.operating_audit_.drop(columns="positive_label"),
            other.operating_audit_.drop(columns="positive_label"),
        )
    assert named.audit_.positive_label.item() == "fraud"


@pytest.mark.parametrize("event", ["missing", ["fraud"], 0.5, np.nan])
def test_bad_positive_label_is_checked_on_discovery(event):
    data = table()
    with pytest.raises(ValueError, match="positive_label"):
        ms.auto_select(data, "fraud", effort="light", positive_label=event)


def test_positive_label_binary_only_no_implicit_minority_convention():
    data = table()
    y = np.arange(len(data)) % 3
    with pytest.raises(ValueError, match="positive_label"):
        ms.auto_select(data, y, effort="light", positive_label=1)
    data["fraud"] = np.where(data["fraud"], "bad", "good")
    default = ms.auto_select(data, "fraud", effort="light")
    assert default.positive_label_ == "good"
    legacy = clone(default)
    del legacy.positive_label
    assert clone(legacy).positive_label is None
