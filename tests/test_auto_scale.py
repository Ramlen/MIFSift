"""Check time/sample isolation on small budgets as well as the public API."""

import warnings

import numpy as np
import pandas as pd
import pytest

import mifsift as ms
from mifsift import auto, resources
from mifsift.auto_horizons import _eligible
from mifsift.auto_sampling import _blocks, plan


def test_block_sampling_covers_each_period_once():
    assert len(set(_blocks(0, 37, 35, strata=32))) == 35
    rows = _blocks(234, 123567, 1007)
    assert np.array_equal(rows, _blocks(234, 123567, 1007))
    assert (np.diff(rows) > 0).all()
    assert np.histogram(rows, np.linspace(234, 123567, 17, dtype=int))[0].min() == 62


def test_rare_case_control_recovers_prevalence_and_isolates_holdout(monkeypatch):
    n = 230000
    rng = np.random.default_rng(99)
    x = pd.DataFrame({"a": rng.random(n), "b": rng.random(n)})
    y = np.zeros(n, dtype=int)
    y[::1000] = 1
    monkeypatch.setattr(auto, "memory_limit", lambda: 8 << 20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
        model = ms.auto_select(x, y, effort="light")
        assert model.sample_["weighted_ap"]
        sample, _, _ = plan(x, y, None, 8 << 20, "light")
        size = len(y) - sample.boundary
        audit = len(y) - int(np.ceil(size * 4 / 9))
        assert model.audit_.iloc[0].baseline == pytest.approx(y[audit:].mean(), abs=2e-6)
        y[-20000:] = 0
        changed = ms.auto_select(x, y, effort="light")
        pd.testing.assert_frame_equal(model.trials_, changed.trials_)


@pytest.mark.parametrize("effort", ["light", "medium", "heavy"])
def test_horizon_leaders_never_depend_on_audit(monkeypatch, effort):
    rng = np.random.default_rng(713)
    n = 42000
    x = pd.DataFrame(rng.integers(0, 256, size=(n, 3), dtype=np.uint8), columns=list("abc"))
    y = np.where(x.index < n - 5000, x.a < 30, x.b < 30).astype(np.uint8)
    y ^= (rng.random(n) < 0.01).astype(np.uint8)
    monkeypatch.setattr(auto, "memory_limit", lambda: 12 << 20)
    op = ms.auto_select(x, y, effort=effort)
    assert op.sample_["strategy"] == "time_blocks"
    if effort != "light":
        leaders = op.horizons_.set_index("horizon").leader
        assert leaders.historical_mi == "a" and leaders.recent_mi == "b"
        assert op.drift_.set_index("feature").loc["b", "rank_gain"] > 0
        if effort == "heavy":
            assert leaders.full_mi == "a"
            assert op.horizons_.iloc[-1].rows == op.sample_["discovery_end"]
    assert "Охват и ресурсы" in op.to_html()
    size = op.sample_["audit"]
    y[-size:] = 1 - y[-size:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
        other = ms.auto_select(x, y, effort=effort)
    pd.testing.assert_frame_equal(op.horizons_, other.horizons_)
    pd.testing.assert_frame_equal(op.trials_, other.trials_)
    assert op.selected_features_ == other.selected_features_


def test_delayed_windows_have_unscored_warmup_and_no_future_outcomes():
    n = 20000
    t = pd.date_range("2024-01-01", periods=n // 5, freq="s").repeat(5)
    frame = pd.DataFrame(
        dict(
            time=t, known_at=t + pd.Timedelta("800s"), client=np.arange(n) % 5, amount=np.arange(n)
        )
    )
    y = np.arange(n) % 3
    sample, labels, _ = plan(frame, y, None, 4 << 20, "light")
    assert sample.strategy == "mature_windows"
    idx = sample.positions[sample.rows]
    assert np.array_equal(labels, y[idx])
    for a in [sample.a, sample.b]:
        assert frame.known_at.iloc[idx[a - 1]] < frame.time.iloc[idx[a]]
        assert set(idx[a] - np.arange(1, 101)) <= set(sample.positions)
    early, truth = _eligible(frame, y, sample, ["amount"])
    expected = frame.known_at < frame.time.iloc[sample.boundary]
    assert early.index.equals(frame[expected].index)
    assert np.array_equal(truth, y[expected])
    frame.loc[10, "known_at"] = pd.NaT
    batches, key = _eligible(frame, y, sample, ["amount"])
    actual = pd.concat(batches())
    assert 10 not in actual.index and len(actual) == len(early) - 1
    assert np.array_equal(actual[key], y[actual.index])


def test_cgroup_parent_and_worker_caps(tmp_path, monkeypatch):
    child = tmp_path / "job"
    child.mkdir()
    (tmp_path / "memory.max").write_text("1000000")
    (tmp_path / "memory.current").write_text("400000")
    (child / "memory.high").write_text("500000")
    (child / "memory.current").write_text("400000")
    (child / "cpu.max").write_text("150000 100000")
    cores, available = resources._limits([tmp_path, child])
    assert cores == 1
    assert min(available) == 100000
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    assert resources.worker_count({"cpu_count": 8}, 10**7) == 3
    assert resources.worker_count({"cpu_count": 8}, 500) == 1
    info = ms.resource_info("cpu")
    assert info["gpu_count"] == 0 and info["memory_budget_bytes"] > 0


def test_logical_device_memory(monkeypatch):
    class Fake:
        class cuda:
            @staticmethod
            def mem_get_info(card):
                return int(card.split(":")[-1]) + 7, 42

    monkeypatch.setattr(resources, "resolve", lambda _: ("cuda:0", "cuda:2"))
    monkeypatch.setattr(resources, "torch_module", lambda: Fake)
    snapshot = ms.resource_info()
    assert snapshot["device_ids"] == "0,2"
    assert snapshot["gpu_free_bytes"] == [7, 9]


def test_roles_are_inferred_before_unlabelled_tail():
    n = 2400
    time = pd.date_range("2025-01-01", periods=n, freq="min")
    df = pd.DataFrame(
        dict(
            time=time,
            entity=np.arange(n) % 4,
            event=np.where(np.arange(n) % 2, "A", "B"),
            known_at=time,
        )
    )
    df.loc[1360:, "known_at"] = pd.NaT
    y = np.arange(n) % 3 == 1
    before = plan(df, y, None, 3200000, "medium")[0]
    df.loc[1400:, "event"] = "A"
    after = plan(df, y, None, 3200000, "medium")[0]
    assert before.schema["events"] == after.schema["events"] == ["event"]
    assert after.positions[-1] == 1359


def test_near_capacity_window_keeps_ties_whole():
    from mifsift.auto_sampling import _window

    stamps = pd.date_range("2024-01-01", periods=65540, freq="s")
    f = pd.DataFrame({"ts": stamps})
    f.loc[0:5, "ts"] = stamps[0]
    rows = _window(f, dict(time="ts", label_available_at=None), len(f), 65535, 65536, None)
    np.testing.assert_array_equal(rows, np.arange(len(f)))


def test_nullable_duplicate_in_memory():
    values = pd.Series(["up", "down", pd.NA] * 20, dtype="string")
    frame = pd.DataFrame({"value": values, "old": values.astype("category")})
    report = ms.select(
        frame,
        np.arange(len(frame)) % 2,
        conditional=["old"],
        features=["value"],
        method="mi",
        device="cpu",
    )
    assert not report.iloc[0].selected


def test_large_rare_text_labels_use_same_positions_as_binary_target():
    n = 230000
    x = pd.DataFrame({"n": np.arange(n), "b": np.arange(n) % 5})
    y = (np.arange(n) % 1000 == 0).astype(int)
    a, ya, _ = plan(x, y, None, 8 << 20, "light")
    b, yb, key = plan(
        x,
        np.where(y, "fraud", "legit").astype(object),
        None,
        8 << 20,
        "light",
        positive_label="fraud",
    )
    assert key[1] == "fraud" and a.weights is not None
    np.testing.assert_array_equal(a.positions, b.positions)
    np.testing.assert_array_equal(a.weights, b.weights)
    np.testing.assert_array_equal(ya, yb)


def test_threads_bound_by_actual_probe_rows_and_limits(monkeypatch):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    cores = {"cpu_count": 32}
    assert resources.worker_count(cores, 10**9, training_rows=8000) == 1
    assert resources.worker_count(cores, 120000, training_rows=20000) == 1
    assert resources.worker_count(cores, 10**7, training_rows=20000) > 1
    assert resources.worker_count(cores, 10**9, training_rows=70000) == 6
    assert resources.worker_count(cores, 120000, training_rows=34000) == 4
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert resources.worker_count(cores, 10**9, training_rows=70000) == 2
    assert resources.worker_count({"cpu_count": 1}, 10**9, training_rows=70000) == 1
