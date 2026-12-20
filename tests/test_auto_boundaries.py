"""Regression tests for discovery-only roles, delayed labels and replay boundaries."""

import numpy as np
import pandas as pd
import pytest

from mifsift import AutoSelector, UnconfirmedSelectionWarning


def _sample():
    rng = np.random.default_rng(42)
    x = rng.normal(size=600)
    y = (x + 0.4 * rng.normal(size=len(x)) > 1).astype(int)
    return pd.DataFrame({"x": x, "noise": rng.normal(size=len(x))}), y


def _journal(s):
    return pd.DataFrame(
        {"time": pd.date_range("2025", periods=len(s), freq="min"), "client": 0, "amount": s}
    )


def test_dirty_last_audit_cell_cannot_turn_numeric_input_into_identifier():
    x, y = _sample()
    clean = AutoSelector("light").fit(x, y)
    x["x"] = x.x.astype(object)
    x.iloc[-1, 0] = "?"
    dirty = AutoSelector("light").fit(x, y)
    assert "x" in dirty.selected_features_ == clean.selected_features_
    for attr in ("report_", "screening_", "trials_"):
        pd.testing.assert_frame_equal(getattr(clean, attr), getattr(dirty, attr))


def test_multiclass_target_recoding_excluded_before_selection():
    labels = np.arange(600) % 3
    x = pd.DataFrame({"copy": labels, "renamed": np.array(["z", "a", "b"])[labels]})
    m = AutoSelector("light").fit(x, labels)
    assert not m.selected_features_
    assert set(m.report_.feature) == {"copy", "renamed"}
    assert m.report_.reason.eq("target_proxy").all()
    assert not m.audit_.iloc[0].confirmed


def test_unreleased_audit_rows_cannot_confirm_selection():
    x, y = _sample()
    journal = _journal(x.x)
    journal["label_available_at"] = journal.time
    journal.loc[480:, "label_available_at"] = pd.NaT
    target = y.astype(float)
    target[480:] = np.nan
    with pytest.warns(UnconfirmedSelectionWarning):
        m = AutoSelector("light").fit(journal, target)
    assert m.sample_["purged"] == 120
    assert m.sample_["audit"] == m.audit_.iloc[0].n_rows == 0
    assert m.selected_features_ and not m.confirmed_features_
    assert not m.audit_.iloc[0].confirmed


@pytest.mark.parametrize("position", [0, 1])
def test_numpy_target_in_middle_or_at_start_transform_with_optional_target(position):
    x, y = _sample()
    full = np.insert(x.to_numpy(), position, y, axis=1)
    m = AutoSelector("light").fit(full, position)
    expected = pd.DataFrame(full, columns=["x0", "x1", "x2"])[m.selected_features_]
    assert f"x{position}" not in m.selected_features_
    assert f"x{int(position == 0)}" in m.selected_features_
    full[:, position] = 1 - y
    for array in (full, x.to_numpy()):
        pd.testing.assert_frame_equal(m.transform(array), expected)
        pd.testing.assert_frame_equal(
            pd.concat(m.transform_batches(array, batch_size=71)), expected
        )
    with pytest.raises(ValueError, match="number and order"):
        m.transform(x.to_numpy()[:, :1])


def test_target_copy_in_ragged_history_is_rejected_after_generation():
    _, y = _sample()
    x = pd.DataFrame({"history": [[int(c)] for c in y]})
    m = AutoSelector("light").fit(x, y)
    reasons = m.report_.set_index("feature").reason
    assert reasons["arrays__history__mean__1"] == "target_proxy"
    assert not m.selected_features_ and not m.audit_.iloc[0].confirmed
    assert m.transform(x).shape == (len(x), 0)


def test_stored_context_ends_strictly_before_first_prediction_in_a_tie():
    x, _ = _sample()
    journal = _journal(x.x)
    y = (np.roll(x.x, 1) > 0.3).astype(int)
    m = AutoSelector("light").fit(journal, y)
    name = "windows__amount__mean__1"
    assert name in m.selected_features_
    future = journal.tail(1).copy()
    future["amount"] = 99.0
    same_time = m.transform(future)
    assert same_time[name].item() == pytest.approx(x.x.iloc[-2])
    pd.testing.assert_frame_equal(same_time, m.transform(future, context=journal.iloc[:-1]))
    future["time"] += pd.Timedelta("1min")
    assert m.transform(future)[name].item() == pytest.approx(x.x.iloc[-1])


def test_large_simultaneous_audit_group_does_not_control_event_role():
    rng = np.random.default_rng(42)
    channel = rng.choice(list("ABCD"), size=1000)
    # Actual boundaries are at 240 and 300. A fixed 500-row prefix would inspect audit data.
    times = np.r_[np.arange(240), np.full(60, 240), np.full(700, 241)]
    x = pd.DataFrame(
        {"time": pd.to_datetime(times, unit="h"), "client": np.arange(1000) % 3, "channel": channel}
    )
    y = ((np.roll(channel, 3) == "A") ^ (rng.random(1000) < 0.1)).astype(int)
    with pytest.warns(UnconfirmedSelectionWarning):
        original = AutoSelector("light").fit(x, y)
    assert original.sample_["discovery"] == 240 and original.sample_["audit"] == 700
    x.loc[300:, "channel"] = [f"new{i}" for i in range(700)]
    with pytest.warns(UnconfirmedSelectionWarning):
        changed = AutoSelector("light").fit(x, y)
    assert original.schema_["events"] == changed.schema_["events"] == ["channel"]
    assert "event_markov" in changed.generation_
    pd.testing.assert_frame_equal(original.trials_, changed.trials_)
    assert original.selected_features_ == changed.selected_features_


def test_numeric_event_role_overrides_implicit_value_inference():
    x, y = _sample()
    journal = _journal(x.x)
    journal["channel"] = np.arange(len(x)) % 4
    m = AutoSelector("light", schema={"events": ["channel"]}).fit(journal, y)
    assert m.schema_["events"] == ["channel"]
    assert m.schema_["values"] == ["amount"]


def test_tied_training_group_is_available_to_later_prediction_groups():
    x, _ = _sample()
    journal = _journal(x.x)
    y = (np.roll(x.x, 1) > 0.3).astype(int)
    m = AutoSelector("light").fit(journal, y)
    # At the tie client 1 has no history. At t+1 client 0 must see its training event at t.
    future = pd.DataFrame(
        {
            "time": pd.date_range(journal.time.iloc[-1], periods=3, freq="min"),
            "client": [1, 0, 1],
            "amount": [99.0, 17.0, 19.0],
        },
        index=[80, 40, 10],
    )
    actual = m.transform(future)
    np.testing.assert_allclose(
        actual["windows__amount__mean__1"], [np.nan, x.x.iloc[-1], 99.0], equal_nan=True
    )
    for size in (1, 2, 5):
        pd.testing.assert_frame_equal(
            pd.concat(m.transform_batches(future, batch_size=size)), actual
        )


def _paired_fixture():
    # Each timestamp has both classes. Only one positive receives a better rank.
    time = np.repeat(np.arange(4), [4, 6, 2, 8])
    y = np.arange(len(time)) % 2
    old = np.full((len(y), 2), 0.5)
    new = old.copy()
    new[1] = [0.1, 0.9]
    return time, y, old, new


def test_paired_error_omits_whole_timestamps_and_preserves_pairing():
    from mifsift.auto_search import _paired_error, _periods

    time, y, old, new = _paired_fixture()
    for count in (3, 8):
        groups = _periods(len(y), time, count)
        np.testing.assert_array_equal(np.concatenate(groups), np.arange(len(y)))
        for tick in np.unique(time):
            assert sum(tick in time[group] for group in groups) == 1

    # Deleting timestamp 0 removes the improvement. For each other deletion,
    # the single top-ranked positive gains 0.5 precision, averaged over positives.
    changes = [0.0, 0.5 / 7, 0.5 / 9, 0.5 / 6]
    expected = np.std(changes) * np.sqrt(3)
    assert _paired_error(y, new, old, time) == pytest.approx(expected)
    assert _paired_error(y, old, new, time) == pytest.approx(expected)
    assert _paired_error(y, new, new, time) == 0
    assert np.isnan(_paired_error(y, new, old, np.zeros_like(time)))


@pytest.mark.parametrize(
    "case,challenger,advanced",
    [
        ("weak", ("a", "c"), False),
        ("strong", ("a", "c"), True),
        ("tied", ("a",), True),
        ("tied", ("c",), False),
    ],
)
def test_stage_search_advances_only_stable_gains_or_equal_ap_subsets(
    monkeypatch, case, challenger, advanced
):
    from mifsift.auto_search import Tournament

    time, y, old, weak = _paired_fixture()
    incumbent = ("a", "b")
    probabilities = {"weak": weak, "tied": old, "strong": np.column_stack((1 - y, y))}
    game = Tournament({}, np.r_[y, y], len(y), 2 * len(y), 1 << 20, time=time)
    monkeypatch.setattr(
        game.probe,
        "predict",
        lambda names: old if tuple(names) == incumbent else probabilities[case],
    )
    monkeypatch.setattr(game, "_proposals", lambda stage, new: game.offer(new, stage))
    game.stage_search("light", incumbent)
    previous = game.best
    game.stage_search("medium", challenger)
    trial = game.trials[-1]
    # Every challenger wins by the ordinary complexity-adjusted tuning score.
    assert trial["score"] > previous["score"]
    assert trial["advanced"] is advanced
    assert game.best is (trial if advanced else previous)
    if case == "weak":
        assert 0 < trial["advance_gain"] < trial["advance_se"]
    elif case == "strong":
        assert trial["advance_gain"] > trial["advance_se"]
    else:
        assert trial["advance_gain"] == trial["advance_se"] == 0
