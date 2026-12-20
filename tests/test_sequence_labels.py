"""Known-label histories, purged splits and independent empirical information checks."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mifsift import Config, select_sequences
from mifsift.sequence_labels import EventCV, label_inputs, temporal_split


def _inputs(frame, **options):
    d = SimpleNamespace(y=frame.y.to_numpy(), labels=np.array(["allow", "deny"]))
    params = dict(
        entity="id",
        time="event",
        timestamps=None,
        order="oldest_first",
        target_history=None,
        available="release",
        delay=None,
        lags=2,
        method="transfer_entropy",
    )
    return label_inputs(frame, d, **(params | options))


def _reference(frame, lags):
    """Slow per-row filter on releases followed by stable sorting on event time."""
    known = np.full((len(frame), lags), np.nan)
    last_x = []
    for i, row in enumerate(frame.itertuples()):
        past = frame[(frame.id == row.id) & (frame.event < row.event)]
        past = past.sort_values("event", kind="stable")
        last_x.append(None if past.empty else past.x.iloc[-1])
        values = past.loc[past.release < row.event, "y"].to_numpy()[::-1][:lags]
        known[i, : len(values)] = values
    return known, last_x


def _events(seed, n):
    rng = np.random.default_rng(seed)
    event = pd.Timestamp("2024-01-01", tz="UTC") + pd.to_timedelta(
        rng.integers(30, size=n), unit="h"
    )
    release = event + pd.to_timedelta(rng.integers(8, size=n), unit="h")
    frame = pd.DataFrame(
        dict(
            id=rng.choice(["a", "b", "c"], size=n),
            event=event,
            release=release.tz_convert("Europe/Berlin"),
            x=rng.integers(2, size=n),
            y=rng.integers(2, size=n),
            z=rng.integers(2, size=n),
        ),
        index=rng.integers(n // 4, size=n),
    )
    frame.loc[rng.random(n) < 0.2, "release"] = pd.NaT
    return frame


@pytest.mark.parametrize("lags", [1, 3, 32])
def test_scrambled_events_ties_unreleased_and_mixed_delay_against_naive_filter(lags):
    frame = _events(859, 146)
    _, _, observed = _inputs(frame, lags=lags)
    reference, _ = _reference(frame, lags)
    np.testing.assert_array_equal(observed, reference)


def test_lag_order_uses_event_time_and_strict_release_cutoff():
    # 01:00 is observed before 00:00. At 03:00 both are known and 01:00 is
    # more recent. Neither 03:00 label can be used by a simultaneous event.
    frame = pd.DataFrame(
        dict(
            id=[1] * 5,
            event=pd.to_datetime(
                ["2025-01-01 " + t for t in ("03:00", "01:00", "00:00", "02:00", "03:00")]
            ),
            release=pd.to_datetime(
                ["2025-01-01 " + t for t in ("03:00", "01:00", "02:00", "03:00", "03:00")]
            ),
            y=[0, 1, 0, 1, 1],
        )
    )
    _, _, actual = _inputs(frame)
    np.testing.assert_array_equal(actual[[0, 4]], [[1, 0], [1, 0]])
    np.testing.assert_array_equal(actual[3], [1, np.nan])
    assert np.isnan(actual[[1, 2]]).all()


@pytest.mark.parametrize("days", [0, 1, 2])
def test_fixed_delay_matches_explicit_dates(days):
    events = pd.date_range("2020", periods=8, freq="D", tz="UTC")
    frame = pd.DataFrame(
        dict(id=0, event=events, release=events + pd.Timedelta(days=days), y=np.arange(8) % 2)
    )
    expected = _inputs(frame)
    observed = _inputs(frame, available=None, delay=f"{days}d")
    for a, b in zip(expected, observed):
        np.testing.assert_array_equal(a, b)
    assert np.isnan(observed[2][: days + 1]).all()
    assert observed[2][days + 1, 0] == 0


@pytest.mark.parametrize("order", ["oldest_first", "newest_first"])
def test_array_label_lags_respect_availability_missing_and_offset_changes(order):
    step = 1 if order == "oldest_first" else -1
    ts = pd.date_range("2024-10-27", periods=6, freq="h", tz="UTC")
    # Some newer events have missing or still-future releases.
    release = [ts[2], ts[1], ts[2], pd.NaT, ts[5], ts[5] + pd.Timedelta(hours=1)]
    frame = pd.DataFrame(
        dict(
            y=[0, 1],
            event=[ts[5], ts[5] + pd.Timedelta(minutes=1)],
            ts=[[], list(ts.tz_convert("Europe/Berlin"))[::step]],
            target_history=[None, ("allow", "deny", None, "deny", "deny", "allow")[::step]],
            release=[None, release[::step]],
        )
    )
    _, released, observed = _inputs(
        frame, entity=None, timestamps="ts", target_history="target_history", order=order, lags=4
    )
    assert released is None
    np.testing.assert_array_equal(observed, [[np.nan] * 4, [1, 1, 0, np.nan]])


def test_array_fixed_delay_missing_tuple_labels_and_strict_boundary():
    ts = pd.date_range("2024-01-01", periods=5, freq="h")
    frame = pd.DataFrame(
        dict(
            event=[ts[4]],
            ts=[ts[:4]],
            target_history=[("deny", "allow", None, "deny")],
            y=[0],
        )
    )
    _, _, observed = _inputs(
        frame,
        entity=None,
        timestamps="ts",
        target_history="target_history",
        available=None,
        delay="1h",
    )
    np.testing.assert_array_equal(observed, [[0, 1]])


@pytest.mark.parametrize("invalid", ["future", "current", "misaligned", "unknown", "timezone"])
def test_invalid_array_label_metadata(invalid):
    now = pd.Timestamp("2024-01-02")
    dates, labels = [now - pd.Timedelta(days=1)], ["allow"]
    if invalid == "future":
        dates = [now + pd.Timedelta(seconds=1)]
    elif invalid == "current":
        dates = [now]
    elif invalid == "misaligned":
        labels.append("deny")
    elif invalid == "unknown":
        labels = ["other"]
    else:
        dates = [dates[0].tz_localize("UTC")]
    frame = pd.DataFrame(dict(y=[0], event=[now], ts=[dates], labels=[labels]))
    with pytest.raises(ValueError, match="timestamps|classes"):
        _inputs(
            frame, entity=None, timestamps="ts", target_history="labels", available=None, delay="0s"
        )


def test_no_implicit_or_early_release():
    frame = _events(882, 100)
    for kwargs in (
        dict(available=None),
        dict(delay="1d"),
        dict(available=None, delay="-1h"),
        dict(available=None, delay="365d"),
    ):
        with pytest.raises(ValueError, match="delay|No previous"):
            _inputs(frame, **kwargs)
    with pytest.raises(ValueError, match="precede"):
        _inputs(frame.assign(release=frame.event - pd.Timedelta(nanoseconds=1)))
    with pytest.raises(ValueError, match="timezones"):
        _inputs(frame.assign(release=frame.event.dt.tz_localize(None)))
    with pytest.raises(ValueError, match="No previous"):
        _inputs(frame.assign(release=pd.NaT))
    with pytest.raises(ValueError, match="overflow"):
        _inputs(frame.assign(event=pd.Timestamp.max), available=None, delay="1ns")


@pytest.mark.parametrize("explicit", [False, True])
def test_split_purges_labels_using_start_of_next_period_even_if_that_row_is_purged(explicit):
    # A tie moves the first cut left. Both rows at the original start of
    # tuning are purged. This cannot make a release at time 5 eligible.
    clock = np.array([5, 1, 7, 5, 4, 0, 2, 7, 6, 3])
    released = np.array([7, 5, 8, 7, 4, 0, pd.NaT.value, pd.NaT.value, 6, 4])
    split = ([9, 1, 6, 5, 4], [8, 0, 3], [2, 7]) if explicit else None
    parts = temporal_split(len(clock), clock, released, split)
    assert [a.tolist() for a in parts] == [[5, 9, 4], [8], [2, 7]]
    with pytest.raises(ValueError, match="No labels"):
        temporal_split(len(clock), clock, np.full(10, pd.NaT.value), split)
    with pytest.raises(ValueError, match="chronological"):
        temporal_split(10, clock, None, ([5, 0], [3, 8], [2, 7]))


def test_event_cv_rejects_tied_or_unavailable_training_rows():
    times = np.array([0, 1, 2, 3, 4, 4, 5, 6])
    released = np.array([0, 1, 4, pd.NaT.value, 4, 4, 6, 7])
    y = np.arange(len(times)) % 2
    folds = [(np.arange(5), np.arange(5, 8))]
    ((train, val),) = EventCV(folds, times, released).split(None, y)
    assert train.tolist() == [0, 1] and val.tolist() == [5, 6, 7]
    with pytest.raises(ValueError, match="Too few available"):
        list(EventCV(folds, times, np.maximum(released, 4)).split(None, y))


def _cmi(x, y, z):
    # Independent plug-in estimate using sparse counts without any project helpers.
    xyz = Counter(zip(x, y, z))
    xz, yz, nz = Counter(zip(x, z)), Counter(zip(y, z)), Counter(z)
    terms = (n * np.log(n * nz[c] / (xz[a, c] * yz[b, c])) for (a, b, c), n in xyz.items())
    return sum(terms) / len(x)


@pytest.mark.parametrize("method", ["conditional_mi", "transfer_entropy"])
def test_public_scores_equal_conditional_information_of_available_histories(method):
    frame = _events(128, 112)
    known, last_x = _reference(frame, 2)
    options = {}
    conditions = frame.z.tolist()
    if method == "transfer_entropy":
        options = dict(label_available_at="release", label_lags=2)
        conditions = [(z, *row) for z, row in zip(conditions, np.nan_to_num(known, nan=-1))]
    expected = _cmi(last_x, frame.y, conditions)
    report = select_sequences(
        frame,
        "y",
        "x",
        conditional="z",
        entity="id",
        time="event",
        method=method,
        windows=[1],
        aggregations=["last"],
        device="cpu",
        config=Config(bias_correction=False, mi_normalization="none"),
        **options,
    )
    assert len(report) == 1 and expected > 0
    row = report.iloc[0]
    assert row.conditioning == "joint_bins" and row.strata == len(set(conditions))
    assert row.mi == pytest.approx(expected, abs=1e-13)
    assert row.score == pytest.approx(expected, abs=1e-13)
    if method == "transfer_entropy":
        assert row.transfer_entropy == pytest.approx(expected, abs=1e-13)
        assert row.label_coverage == pytest.approx(np.isfinite(known[:, 1]).mean())


def test_array_and_long_transfer_entropy_match_with_strings_and_reversed_labels():
    source = _events(602, 72)
    source["y"] = np.where(source.y == 1, "deny", "allow")
    rows = []
    for row in source.itertuples():
        prior = source[(source.id == row.id) & (source.event < row.event)]
        prior = prior.sort_values("event", kind="stable").iloc[::-1]
        rows.append(
            dict(
                event=row.event,
                y=row.y,
                x=prior.x.tolist(),
                history=prior.y.tolist(),
                ts=prior.event.tolist(),
                release=prior.release.tolist(),
            )
        )
    options = dict(
        target="y",
        sequences="x",
        time="event",
        method="transfer_entropy",
        windows=[1, "3h"],
        aggregations=["last", "count"],
        label_lags=2,
        label_available_at="release",
        positive_label="allow",
        device="cpu",
    )
    long = select_sequences(source, entity="id", **options)
    ragged = select_sequences(
        pd.DataFrame(rows),
        target_history="history",
        timestamps="ts",
        order="newest_first",
        **options,
    )
    fields = ["score", "transfer_entropy", "strata", "coverage", "label_coverage"]
    pd.testing.assert_frame_equal(
        long.set_index("feature")[fields], ragged.set_index("feature")[fields]
    )


def test_array_labels_across_timestamp_blocks():
    n = 8200
    when = pd.Timestamp("2025-01-03")
    past = [when - pd.Timedelta(days=2), when - pd.Timedelta(days=1)]
    frame = pd.DataFrame(
        dict(
            event=[when] * n,
            y=np.arange(n) % 2,
            times=[past] * n,
            hist=[["deny", "allow"]] * n,
            release=[past] * n,
        )
    )
    frame.at[8191, "release"] = [past[0], when]
    frame.at[8192, "hist"] = ["allow", "deny"]
    frame.at[8193, "release"] = [pd.NaT, pd.NaT]
    _, _, labels = _inputs(frame, entity=None, timestamps="times", target_history="hist")
    np.testing.assert_equal(
        labels[8190:8195], [[0, 1], [1, np.nan], [1, 0], [np.nan, np.nan], [0, 1]]
    )
