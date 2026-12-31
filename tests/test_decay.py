"""Event-time profile checks against literal as-of histories."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

import mifsift as ms

METRICS = ("mass", "mean", "std", "sum", "effective_n", "delta", "ratio", "zscore")


def events(n=260):
    rng = np.random.default_rng(433)
    t = pd.Timestamp("2025-11-02", tz="US/Eastern") + pd.to_timedelta(np.arange(n) // 3, unit="min")
    frame = pd.DataFrame(
        {
            "customer": rng.integers(3, size=n),
            "channel": rng.choice(["m", "web"], n),
            "decision": t,
            "occurred": t - pd.to_timedelta(rng.integers(0, 5, n), unit="min"),
            "known": t + pd.to_timedelta(rng.integers(0, 8, n), unit="min"),
            "amount": rng.normal(size=n),
            "other": rng.integers(0, 40, n),
        }
    )
    frame.loc[::13, "amount"] = np.nan
    frame.loc[::21, "known"] = pd.NaT
    return frame


def generator():
    return ms.DecayFeatures(
        ["customer", "channel"],
        "occurred",
        ["amount", "other"],
        decision_time="decision",
        available_at="known",
        half_lives=["3min", "1h"],
        statistics=METRICS,
    )


def brute(x):
    out = []
    for _, r in x.iterrows():
        past = x[
            (x.customer == r.customer)
            & (x.channel == r.channel)
            & (x.decision < r.decision)
            & (x.known < r.decision)
        ]
        values = []
        for c in ("amount", "other"):
            prev = past[past[c].notna()]
            a = prev[c].to_numpy(dtype=float)
            for h in (180.0, 3600.0):
                if not len(prev):
                    values.extend([0.0, np.nan, np.nan, 0.0, np.nan, np.nan, np.nan, np.nan])
                    continue
                age = (r.decision - prev.occurred).dt.total_seconds().to_numpy()
                w = np.exp2(-age / h)
                mean = np.average(a, weights=w)
                std = np.sqrt(np.average((a - mean) ** 2, weights=w)) if np.ptp(a) else 0
                cur = r[c] if r.known <= r.decision else np.nan
                values.extend(
                    [
                        w.sum(),
                        mean,
                        std,
                        w @ a,
                        w.sum() ** 2 / (w @ w),
                        cur - mean,
                        cur / mean if mean else np.nan,
                        (cur - mean) / std if std else np.nan,
                    ]
                )
        out.append(values)
    return np.array(out)


def test_literal_asof_weights_and_original_order():
    frame = events(113).sample(frac=1, random_state=10)
    frame.index = np.arange(len(frame)) // 2
    op = generator()
    result = op.fit_transform(frame)
    assert result.index.equals(frame.index)
    assert (
        result.columns.tolist()
        == op.get_feature_names_out().tolist()
        == op.report_.feature.tolist()
    )
    np.testing.assert_allclose(result.to_numpy(), brute(frame), rtol=1e-10, atol=1e-11)
    assert np.isfinite(result.to_numpy()[result.notna()]).all()


def test_stream_fit_transform_pickle_and_cold_start_across_tied_boundaries():
    frame = events()
    all_rows = generator().fit_transform(frame)
    train, query = frame.iloc[:89], frame.iloc[89:]
    op = generator().fit_batches([train.iloc[:51], train.iloc[51:]])
    ref = all_rows.iloc[89:]
    pd.testing.assert_frame_equal(op.transform(query), ref, check_exact=True)
    again = pickle.loads(pickle.dumps(op))
    got = pd.concat(again.transform_batches(query.iloc[i : i + 7] for i in range(0, len(query), 7)))
    pd.testing.assert_frame_equal(got, ref, check_exact=True)
    pd.testing.assert_frame_equal(op.transform(query), ref, check_exact=True)
    incremental = clone(op).partial_fit(train.iloc[:30]).partial_fit(train.iloc[30:])
    pd.testing.assert_frame_equal(incremental.transform(query), ref, check_exact=True)
    assert not hasattr(clone(op), "report_")
    before = incremental.state_summary_.copy()
    with pytest.raises(ValueError, match="ordered"):
        incremental.partial_fit(train.iloc[:3])
    assert incremental.state_summary_ == before
    pd.testing.assert_frame_equal(incremental.transform(query), ref)
    pd.testing.assert_frame_equal(pd.concat(op.transform_batches(query)), ref)


def test_no_self_no_peer_no_late_same_clock_and_true_age():
    t = pd.Timestamp("2026-01-01") + pd.to_timedelta([0, 5, 5, 10, 11, 15, 20], unit="min")
    known = t.copy().to_series(index=np.arange(len(t)))
    known.iloc[0] = t[3]
    x = pd.DataFrame(
        {"id": 0, "t": t, "published": known, "v": [8.0, 2.0, 4.0, np.nan, np.nan, 123.0, 0.0]}
    )
    op = ms.DecayFeatures(
        "id",
        "t",
        "v",
        available_at="published",
        half_lives="5min",
        statistics=["mass", "mean", "sum", "delta"],
    )
    z = op.fit_transform(x)
    np.testing.assert_allclose(z.iloc[:3, 0], 0.0)
    assert np.isnan(z.iloc[:3, 1]).all()
    np.testing.assert_allclose(z.iloc[3, :3], [1.0, 3.0, 3.0])
    np.testing.assert_allclose(z.iloc[5, :3], [0.625, 4.0, 2.5])
    assert z.iloc[5, 3] == 119.0
    x.loc[0, "v"] = 1e6
    new = clone(op).fit_transform(x)
    pd.testing.assert_frame_equal(z.iloc[:4], new.iloc[:4])
    assert new.iloc[4, 1] > z.iloc[4, 1]


def test_numerical_stability_offset_and_quiet_period():
    x = pd.DataFrame(
        {
            "k": 0,
            "v": [1e14, 1e14 + 4.0, 3.0, 9.0],
            "t": pd.Timestamp("2010") + pd.to_timedelta([0, 0, 1, 10000], unit="s"),
            "known": pd.Timestamp("2010") + pd.to_timedelta([0, 0, 10001, 10001], unit="s"),
        }
    )
    z = ms.DecayFeatures("k", "t", "v", available_at="known", half_lives=["1s"]).fit_transform(x)
    assert z.iloc[2, 2] == 2.0
    assert z.iloc[3, 0] == 0.0
    assert z.iloc[3, 1] == 1e14 + 2
    assert z.iloc[3, 2] == 2.0
    assert np.isnan(z.iloc[3, 3])


@pytest.mark.parametrize(
    "kw",
    [
        dict(half_lives=["1h", "60min"]),
        dict(half_lives=[0]),
        dict(half_lives=["NaT"]),
        dict(half_lives=[]),
        dict(statistics=["bad"]),
        dict(statistics=[]),
        dict(entity=[]),
        dict(values="channel"),
        dict(prefix=""),
        dict(time="amount"),
    ],
)
def test_bad_parameters(kw):
    with pytest.raises(ValueError):
        generator().set_params(**kw).fit(events())


def test_clock_missingness_timezones_and_memory(monkeypatch):
    x = events()
    op = generator().fit(x.iloc[:90])
    bad = x.iloc[90:].copy()
    bad["decision"] = bad.decision.dt.tz_localize(None)
    with pytest.raises(ValueError, match="timezone"):
        op.transform(bad)
    with pytest.raises(ValueError, match="Missing entity"):
        op.transform(x.iloc[90:].assign(channel=None))
    with pytest.raises(ValueError, match="decision time"):
        op.transform(x.iloc[90:].assign(occurred=x.decision + pd.Timedelta(days=5)))
    monkeypatch.setattr("mifsift.decay.memory_limit", lambda: 1024)
    with pytest.raises(MemoryError):
        op.transform(x.iloc[90:])


def test_target_free_builder_in_automatic_pipeline():
    rng = np.random.default_rng(86)
    n = 1750
    x = pd.DataFrame(
        {
            "id": np.arange(n) % 7,
            "t": pd.date_range("2020", periods=n, freq="min"),
            "v": rng.normal(size=n),
        }
    )
    builder = ms.DecayFeatures("id", "t", "v", half_lives=["5min"], statistics=["mean"])
    y = (clone(builder).fit_transform(x).iloc[:, 0] > 0).astype(int).to_numpy(copy=True)
    y[::37] = 1 - y[::37]
    with warnings.catch_warnings():
        warnings.simplefilter("error", ms.UnconfirmedSelectionWarning)
        model = ms.AutoSelector(effort="light", builders=[builder]).fit(x.iloc[:1400], y[:1400])
    assert model.selected_features_ == ["decay__v__5min__mean"]
    assert model.required_features_ == ["id", "t", "v"]
    assert model.input_schema_.profile.tolist() == ["identifier", "clock", "quantile"]
    assert not hasattr(model._inner_, "_profile_rows_")
    assert model.validate_input(x.iloc[1400:]).status.eq("ok").all()
    with pytest.raises(ValueError, match="builders require fitted transform"):
        model.export_plan()
    result = model.transform(x.iloc[1400:])
    pd.testing.assert_frame_equal(result, clone(builder).fit_transform(x).iloc[1400:])
    pd.testing.assert_frame_equal(
        result, pd.concat(model.transform_batches(x.iloc[1400:], batch_size=19))
    )


def test_changed_settings_cannot_mix_histories():
    x = events()
    op = generator().fit(x.iloc[:90])
    op.set_params(half_lives="7min")
    with pytest.raises(ValueError, match="Refit"):
        op.partial_fit(x.iloc[90:])
    with pytest.raises(ValueError, match="Refit"):
        op.transform(x.iloc[90:])
    with pytest.raises(ValueError, match="real numbers"):
        generator().fit(x.assign(amount=x.decision))


@pytest.mark.parametrize("seed", [43, 74, 120])
def test_one_pass_updates_with_long_delays_and_cold_start(seed):
    x = events(3200)
    rng = np.random.default_rng(seed)
    x["known"] = x.decision + pd.to_timedelta(rng.integers(0, 330, len(x)), unit="min")
    x.loc[::37, "known"] = pd.NaT
    op = generator()
    ordered = clone(op).fit_transform(x)
    limits = [0, 350, 380, 381, 420, 477, 530, 731, 732, 1191, 1210, 1211, 1651, 2102, 3000, 3200]
    batches = [x.iloc[i:j].sample(frac=1, random_state=seed) for i, j in zip(limits, limits[1:])]
    # Physical insertion order can affect rounding for equal-clock releases.
    # Require exact parity at the same insertion order and numerical parity across orders.
    expected = clone(op).fit_transform(pd.concat(batches))
    np.testing.assert_allclose(ordered, expected.sort_index(), atol=1e-10, rtol=1e-10)
    for i, z in zip(limits[:-1], batches):
        if i:
            before = pickle.dumps(op)
            pd.testing.assert_frame_equal(op.transform(z), expected.loc[z.index], check_exact=True)
            assert pickle.dumps(op) == before
        # Simultaneous events are excluded and can be split across batches.
        actual = op.partial_fit_transform(z)
        pd.testing.assert_frame_equal(actual, expected.loc[z.index], check_exact=True)
        if i == 731:
            op = pickle.loads(pickle.dumps(op))
        if i == 381:
            assert op.state_summary_["pending"] > 128


def test_rejected_late_batch_is_atomic_and_held_iterator_uses_a_snapshot(monkeypatch):
    x = events(700)
    # Force many pending items before a failed update and a successful retry.
    x["known"] = x.decision + pd.Timedelta("80min")
    op = generator().fit(x.iloc[:300])
    future = x.iloc[300:305]
    expected = clone(op).fit_transform(x)
    stream = op.transform_batches([future, x.iloc[305:]])
    pd.testing.assert_frame_equal(next(stream), expected.iloc[300:305], check_exact=True)
    before = pickle.dumps(op)
    with pytest.raises(ValueError, match="hashable"):
        op.partial_fit(future.assign(channel=[[]] * len(future)))
    with pytest.raises(ValueError, match="ordered"):
        op.partial_fit_transform(x.iloc[250:300])
    # Force a failure while a large set of pending events is released.
    from mifsift import decay

    advance = decay._Bank.advance

    def fail(bank, now, scales, check):
        advance(bank, now, scales, check)
        if now >= x.decision.iloc[320].value:
            raise RuntimeError("deliberate interruption")

    with monkeypatch.context() as patch:
        patch.setattr(decay._Bank, "advance", fail)
        with pytest.raises(RuntimeError, match="deliberate"):
            op.partial_fit_transform(x.iloc[300:500])
    assert pickle.dumps(op) == before
    pd.testing.assert_frame_equal(
        op.partial_fit_transform(x.iloc[300:500]), expected.iloc[300:500], check_exact=True
    )
    pd.testing.assert_frame_equal(next(stream), expected.iloc[305:], check_exact=True)
    pd.testing.assert_frame_equal(op.transform(x.iloc[500:]), expected.iloc[500:], check_exact=True)


def test_no_copy_of_unrelated_keys_on_small_batches():
    class DetectCopy(dict):
        def copy(self):
            raise AssertionError("copied the entire bank")

    class DetectQueueCopy(list):
        def copy(self):
            raise AssertionError("copied all pending events")

    x = events(1100)
    x.loc[::2, "known"] = x.decision.iloc[-1]
    op = generator().fit(x.iloc[:900])
    bank = op._state_
    bank.profiles = DetectCopy(bank.profiles)
    bank.pending = DetectQueueCopy(bank.pending)
    query = x.iloc[900:902]
    pd.testing.assert_frame_equal(
        op.transform(query), op.partial_fit_transform(query), check_exact=True
    )
