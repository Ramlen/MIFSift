"""Chronological class snapshots in the automatic selector and on replay."""

import pickle

import numpy as np
import pandas as pd
import pytest

import mifsift as ms
from mifsift.auto_cleaning import CandidateScreen
from mifsift.auto_formulas import formulas
from mifsift.auto_geometry import PastNeighbors
from mifsift.auto_sampling import plan


def _events():
    df = pd.DataFrame(dict(x=np.arange(72, dtype=float), at=pd.date_range("2026", periods=72)))
    df.loc[9:11, "at"] = df.loc[9, "at"]  # a tie across a scheduled boundary
    df["known"] = df["at"]
    df.loc[1, "known"] = df.loc[20, "at"]
    df.loc[2, "known"] = pd.NaT
    df.loc[3, "known"] = df.loc[60, "at"]  # exact start of tuning
    y = np.arange(60) % 2
    y[9:12] = 2
    y[1:4] = [3, 4, 4]
    return df, y


def _fit(df, labels, effort):
    return PastNeighbors(["x"], "at", effort).fit(
        df, np.arange(60), labels, np.arange(5), 60, "known"
    )


@pytest.mark.parametrize("effort", ["medium", "heavy"])
def test_snapshots_use_strictly_past_events_and_strictly_earlier_releases(effort):
    df, y = _events()
    op = _fit(df, y, effort)
    z = op.transform(df)
    assert z.loc[9:11, "nearest__c2"].isna().all()
    assert z.loc[20, "nearest__c2"] > 0
    assert z.loc[:20, "nearest__c3"].isna().all()
    assert z.loc[30, "nearest__c3"] > 0
    assert z["nearest__c4"].isna().all()

    # Direct distances for every query and class against a manually computed past.
    cuts = list(range(10 if effort == "medium" else 5, 61, 10 if effort == "medium" else 5))
    cuts[cuts.index(10)] = 9
    for i, t in enumerate(df["at"]):
        end = max([j for j in cuts if df.loc[j, "at"] <= t], default=0)
        if not end:
            assert z.iloc[i].isna().all()
            continue
        eligible = np.flatnonzero((df.known.iloc[:end] < df.loc[end, "at"]).to_numpy())
        iqr = np.ptp(np.quantile(eligible, [0.25, 0.75]))
        for c in range(5):
            support = eligible[y[eligible] == c]
            if not len(support):
                assert np.isnan(z.loc[i, f"nearest__c{c}"])
            else:
                d = np.min(abs(i - support)) / iqr
                assert z.loc[i, f"nearest__c{c}"] == pytest.approx(d)

    # Even class margins, centroids and votes are fixed before these labels mature.
    changed = y.copy()
    changed[1:4] = 0
    changed[20:] = 1 - changed[20:]
    altered = _fit(df, changed, effort).transform(df)
    pd.testing.assert_frame_equal(altered.iloc[:21], z.iloc[:21])
    changed = y.copy()
    changed[2:4] = 0
    pd.testing.assert_frame_equal(_fit(df, changed, effort).transform(df), z)


def test_opening_snapshot_is_frozen_for_later_or_reordered_rows():
    df, y = _events()
    op = _fit(df, y, "heavy")
    future = df.iloc[60:].drop(columns="known")
    z = op.transform(future)
    mixed = df.iloc[[67, 10, 9, 38, 65, 21, 32, 1]]
    pd.testing.assert_frame_equal(op.transform(mixed), op.transform(df).loc[mixed.index])
    late = future.copy()
    late["at"] += pd.Timedelta(days=365)
    pd.testing.assert_frame_equal(op.transform(late), z)
    with pytest.raises(ValueError, match="time"):
        op.transform(late.drop(columns="at"))
    with pytest.raises(ValueError, match="timezone"):
        op.transform(late.assign(at=late["at"].dt.tz_localize("UTC")))


def _parity(n=1200):
    # A joint geometry signal with weak one- and two-coordinate marginals.
    rng = np.random.default_rng(42)
    coords = rng.choice([-1.0, 1.0], size=(n, 5))
    y = (np.prod(coords, axis=1) > 0).astype(int)
    frame = pd.DataFrame(coords + rng.normal(scale=0.02, size=coords.shape), columns=list("abcde"))
    frame["at"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.arange(n) // 2, unit="h")
    frame["known"] = frame["at"] + pd.Timedelta(hours=3)
    frame.loc[::17, "known"] = pd.NaT
    frame.index = np.arange(n) // 2
    return frame, y


def test_time_only_fit_transform_replays_selected_geometry_in_arbitrary_pieces():
    df, y = _parity()
    op = ms.AutoSelector(effort="medium")
    z = op.fit_transform(df, y)
    assert op.schema_["time"] == "at" and op.schema_["entity"] is None
    assert op.schema_["values"] == op.schema_["events"] == []
    assert op.geometry_["medium"] == "evaluated"
    names = [name for name in z if name.startswith("geometry_medium__")]
    assert names and z[names].iloc[0].isna().all()
    assert np.isfinite(z[names].iloc[-1]).all()
    assert z.index.equals(df.index)
    rep = op.generation_["geometry_medium"]
    assert rep.reference.eq("past_only").all()
    assert rep.attrs["max_per_class"] == 32
    assert rep.selected.sum() <= 2

    restored = pickle.loads(pickle.dumps(op))
    pd.testing.assert_frame_equal(restored.transform(df[restored.required_features_]), z)
    X = df.drop(columns="known")
    pd.testing.assert_frame_equal(restored.transform(X), z)
    pieces = [X.iloc[:133], X.iloc[133:737], X.iloc[737:]]
    got = pd.concat(restored.transform_batches(iter(pieces), batch_size=65))
    pd.testing.assert_frame_equal(got, z)
    future = X.iloc[-107:].copy()
    future["at"] += pd.Timedelta(days=40)
    expected = op.transform(future)
    replayed = pd.concat(restored.transform_batches(future, batch_size=21))
    pd.testing.assert_frame_equal(replayed, expected)
    with pytest.raises(ValueError, match="time"):
        op.transform(X.drop(columns="at"))

    boundary = df["at"].iloc[op.sample_["discovery_end"]]
    late = (df["at"] < boundary) & (df.known >= boundary)
    assert late.any()
    changed = y.copy()
    altered = (late | df.known.isna()).to_numpy(copy=True)
    changed[altered] = 1 - changed[altered]
    changed[op.sample_["audit_start"] :] = 0
    schema = {"mode": "table", "time": "at", "label_available_at": "known"}
    with pytest.warns(ms.UnconfirmedSelectionWarning):
        again = ms.auto_select(df, changed, effort="medium", schema=schema)
    pd.testing.assert_frame_equal(again.transform(X), z)
    pd.testing.assert_frame_equal(again.generation_["geometry_medium"], rep)


def test_time_only_sampling_respects_maturity_with_a_small_working_budget():
    frame, y = _parity()
    sample, labels, _ = plan(frame, y, None, 1 << 20, "medium")
    assert sample.strategy == "mature_windows"
    assert sample.schema["entity"] is None
    assert len(sample.rows) < len(frame)
    periods = sample.frame.iloc[sample.rows]
    assert periods.known.notna().all()
    assert (periods.known.iloc[: sample.a] < periods["at"].iloc[sample.a]).all()
    assert (periods.known.iloc[sample.a : sample.b] < periods["at"].iloc[sample.b]).all()
    np.testing.assert_array_equal(labels, y[sample.positions[sample.rows]])


def test_budget_or_missing_clock_skips_geometry_before_constructing_banks(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Geometry must be skipped before fitting the first reference bank")

    monkeypatch.setattr(PastNeighbors, "fit", forbidden)
    df, y = _parity()
    memory = 1 << 20
    # The heavy output would require more than the allotted working space.
    sample, labels, classes = plan(df, y, None, 256 << 20, "heavy")
    cols = sample.schema["features"]
    train = sample.rows[: sample.a]
    screen = CandidateScreen(dict(df.iloc[sample.rows][cols].items()), labels[: sample.a], memory)
    output = list(
        formulas(
            "heavy",
            cols,
            screen,
            sample.schema,
            df,
            train,
            labels[: sample.a],
            classes,
            sample.cutoff,
            memory,
            ms.Config(),
        )
    )
    assert output[-1] == (None, "geometry_budget")

    plain = df.drop(columns=["at", "known"])
    signal = np.random.default_rng(92).binomial(1, np.where(plain.a > 0, 0.8, 0.03))
    op = ms.auto_select(plain, signal, effort="medium")
    assert op.geometry_["medium"] == "no_time"
    assert "geometry_medium" not in op.generation_
