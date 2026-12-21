"""Chronological contract of the public tabular generator, including inference."""

import numpy as np
import pandas as pd
import pytest

from mifsift import FeatureGenerator


def _generator(**kwargs):
    return FeatureGenerator(feature_set="all", operations="geometry", n_blocks=8, **kwargs)


def _events():
    return pd.DataFrame(
        {"x": np.arange(128, dtype=float), "at": pd.date_range("2025-01-01", periods=128)}
    )


def _nearest(gen, label):
    report = gen.report_
    return report.loc[
        (report.class_label == label) & (report.operation == "nearest"), "feature"
    ].item()


def test_future_breaking_a_duplicate_cannot_change_past_distances():
    x = np.arange(128, dtype=float)
    frame = pd.DataFrame({"x": x, "z": x})
    y = np.arange(len(frame)) % 2
    gen = _generator()
    original = gen.fit_transform(frame, y)
    assert original.iloc[:16].isna().all().all()
    # Row 18 sees class zero up through x=14, scaled by the IQR of x=0..15.
    assert original.loc[18, _nearest(gen, 0)] == pytest.approx((18 - 14) / 7.5)
    frame.loc[126:, "z"] += 1
    changed = _generator().fit_transform(frame, y)
    pd.testing.assert_frame_equal(original.iloc[:126], changed.iloc[:126])


def test_constant_history_has_no_geometry_until_variation_is_observed():
    frame = _events()
    frame.loc[:31, "x"] = 0.0
    values = _generator(time="at").fit_transform(frame, np.arange(len(frame)) % 2)
    assert values.iloc[:48].isna().all().all()
    assert values.iloc[48:].notna().all().all()


def test_equal_timestamps_cannot_supply_each_other_with_neighbors():
    frame = _events()
    # The tie crosses a nominal block boundary at row 16.
    frame.loc[12:19, "at"] = frame.at[12, "at"]
    labels = np.where(frame.x % 2 == 0, "a", "b")
    labels[12:20] = "c"
    gen = _generator(time="at", effort="heavy")
    values = gen.fit_transform(frame, labels)
    assert set(gen.report_.class_label) == {"a", "b", "c"}
    rare = gen.report_.loc[gen.report_.class_label == "c", "feature"]
    assert values.loc[12:19, rare].isna().all().all()
    assert values.loc[32, _nearest(gen, "c")] > 0
    # Even class margins and pooled votes cannot use labels from this timestamp.
    labels[12:16] = "a"
    changed = _generator(time="at", effort="heavy").fit_transform(frame, labels)
    pd.testing.assert_frame_equal(values.iloc[:20], changed.iloc[:20])


def test_label_release_at_the_cutoff_is_too_late_for_the_block():
    frame = _events()
    frame["known"] = frame["at"]
    frame.loc[5, "known"] = frame.at[32, "at"]
    frame.loc[6, "known"] = pd.NaT
    labels = np.arange(len(frame)) % 2
    labels[5], labels[6] = 2, 3
    gen = _generator(time="at", label_available_at="known")
    values = gen.fit_transform(frame, labels)
    assert set(gen.report_.class_label) == {0, 1, 2}
    rare = _nearest(gen, 2)
    assert values.loc[:47, rare].isna().all()
    assert values.loc[48, rare] > 0
    # Altering delayed and current labels must not change earlier features.
    labels[5], labels[6] = 0, 0
    labels[32:48] = 1 - labels[32:48]
    labels[48] = 2
    changed = _generator(time="at", label_available_at="known").fit_transform(frame, labels)
    pd.testing.assert_frame_equal(values.iloc[:48], changed.iloc[:48])


def test_inference_uses_frozen_available_labels_and_preserves_batches():
    train = _events()
    train["known"] = train["at"]
    end = train.at[127, "at"]
    train.loc[126, "known"] = end + pd.Timedelta(days=1)
    gen = _generator(time="at", label_available_at="known", batch_size=3)
    gen.fit(train, np.arange(len(train)) % 2)
    future = pd.DataFrame(
        {"x": 126.0, "at": pd.date_range(end + pd.Timedelta(days=1), periods=8)},
        index=np.arange(501, 509),
    )
    full = gen.transform(future)
    batches = list(gen.transform_batches(future))
    assert [len(batch) for batch in batches] == [3, 3, 2]
    pd.testing.assert_frame_equal(pd.concat(batches), full)
    # Row 126 is unresolved at fitting time. It cannot participate in scaling
    # or become a zero-distance match when its outcome is due in the future.
    lo, hi = np.quantile(train.x.drop(126), [0.25, 0.75])
    np.testing.assert_allclose(full[_nearest(gen, 0)], (126 - 124) / (hi - lo))
    np.testing.assert_allclose(full[_nearest(gen, 1)], (127 - 126) / (hi - lo))
    for invalid in (future.drop(columns="at"), future.assign(at=end), train.iloc[[12]]):
        with pytest.raises(ValueError, match="time"):
            gen.transform(invalid)
        with pytest.raises(ValueError, match="time"):
            list(gen.transform_batches(invalid))


def test_without_time_cannot_replay_even_a_fragment_of_training_data():
    frame = _events()[["x"]]
    gen = _generator()
    values = gen.fit_transform(frame, np.arange(len(frame)) % 2)
    assert values.loc[18, _nearest(gen, 0)] > 0
    for replay in (frame.iloc[[18]], frame.iloc[::-1], frame.assign(x=frame.x + 128)):
        with pytest.raises(ValueError, match="time"):
            gen.transform(replay)
        with pytest.raises(ValueError, match="time"):
            list(gen.transform_batches(replay))


def test_invalid_event_and_release_clocks_are_rejected():
    events = _events()
    y = np.arange(len(events)) % 2
    with pytest.raises(ValueError, match="sorted"):
        _generator(time="at").fit_transform(events.iloc[::-1], y)
    bad = events.assign(known=events["at"] - pd.Timedelta(seconds=1))
    with pytest.raises(ValueError, match="label_available_at"):
        _generator(time="at", label_available_at="known").fit_transform(bad, y)
    events.loc[4, "at"] = pd.NaT
    with pytest.raises(ValueError, match="NaT"):
        _generator(time="at").fit_transform(events, y)


def test_late_batch_cannot_contain_the_same_instant_in_another_timezone():
    train = _events()
    train["at"] = train["at"].dt.tz_localize("UTC")
    gen = _generator(time="at", batch_size=2).fit(train, np.arange(len(train)) % 2)
    end = train.at[127, "at"].tz_convert("Asia/Tokyo")
    future = pd.DataFrame({"x": [1.0, 2.0, 3.0], "at": [end + pd.Timedelta(days=1)] * 2 + [end]})
    with pytest.raises(ValueError, match="time"):
        gen.transform(future)
    with pytest.raises(ValueError, match="time"):
        list(gen.transform_batches(future))
