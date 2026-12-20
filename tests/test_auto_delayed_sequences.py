"""A pending outcome removes a scoring row, never the underlying event."""

import numpy as np
import pandas as pd
import pytest

from mifsift import SequenceSelector, select


def _journal():
    rng = np.random.default_rng(904)
    y = rng.integers(2, size=240)
    values = rng.normal(size=2 * len(y))
    # Every label depends on the previous event, for which no label is known.
    values[::2] = np.where(y == 1, 100.0, 10.0)
    frame = pd.DataFrame(
        dict(
            user=1,
            at=pd.date_range("2024", periods=len(values), freq="min"),
            amount=values,
            channel=np.tile(["previous", "current"], len(y)),
        ),
        index=np.arange(len(values)) // 2,
    )
    return frame, y, np.arange(1, len(frame), 2)


def _selector(**kwargs):
    return SequenceSelector(
        "amount",
        entity="user",
        time="at",
        windows=[1],
        aggregations=["mean"],
        device="cpu",
        method="mi",
        top_k=None,
        **kwargs,
    )


def test_unlabelled_predecessor_is_visible_and_only_observed_rows_are_scored():
    frame, y, rows = _journal()
    selector = _selector()._fit_observed(frame, y, rows)
    row = selector.report_.iloc[0]
    name = "amount__mean__1"
    expected = frame.amount.shift().iloc[rows].to_frame(name)
    reference = select(expected, y, method="mi", device="cpu").iloc[0]
    assert selector.selected_features_ == [name]
    assert selector.report_.attrs["n_discovery"] == len(rows)
    assert row.coverage == 1
    assert row.mi == pytest.approx(reference.mi)
    assert row.score == pytest.approx(reference.score)
    assert row.score > 0.95
    pd.testing.assert_frame_equal(selector.transform(frame).iloc[rows], expected)
    # Subsetting the journal beforehand drops the only meaningful events.
    truncated = _selector().fit(frame.iloc[rows], y)
    assert truncated.report_.iloc[0].score < 0.1


def test_auto_segments_learn_visible_pending_events_and_ignore_same_time_peers():
    frame, y, rows = _journal()
    # Append a simultaneous peer at the last prediction and a later unscored
    # event. Neither may become a predecessor or affect the segment vocabulary.
    extra = frame.iloc[-2:].copy()
    extra["at"] = frame["at"].iloc[-1] + pd.to_timedelta([0, 1], unit="min")
    extra["channel"] = "new"
    data = pd.concat([frame, extra])
    selector = _selector(segments="channel", max_segments=1, segment_aggregations=["sum"])
    selector._fit_observed(data, y, rows)
    segment = selector.report_.loc[lambda r: r.aggregation == "sum"].iloc[0]
    assert segment.segment_value == "previous"
    assert segment.score > 0.95 and segment.match_rate == 1
    expected = frame.amount.shift().iloc[rows].to_numpy()
    np.testing.assert_array_equal(selector.transform(data).iloc[rows][segment.feature], expected)


def test_all_observed_reproduces_public_fit_and_invalid_positions_fail():
    data, y, rows = _journal()
    frame = data.iloc[rows]
    ordinary = _selector().fit(frame, y)
    fancy = _selector()._fit_observed(frame, y, np.arange(len(frame)))
    pd.testing.assert_frame_equal(
        ordinary.report_.drop(columns="aggregation_ms"),
        fancy.report_.drop(columns="aggregation_ms"),
    )
    for invalid in (rows[::-1], np.zeros(len(y), dtype=int), rows + 1):
        with pytest.raises(ValueError):
            fancy._fit_observed(data, y, invalid)
        assert not hasattr(fancy, "selected_features_")
