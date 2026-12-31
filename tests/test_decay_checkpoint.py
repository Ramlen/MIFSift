"""Interrupt the real update path, including a delayed publication across the boundary."""

import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

import mifsift as ms


def _events(n=2500):
    rng = np.random.default_rng(42)
    at = pd.Timestamp("2025-11-02", tz="US/Eastern") + pd.to_timedelta(
        np.arange(n) // 3, unit="min"
    )
    x = pd.DataFrame(
        {
            "id": np.uint64(2**64 - 17) + rng.integers(16, size=n, dtype=np.uint64),
            "tag": rng.choice(["store", "рынок", 'x\n,"b'], size=n),
            "at": at,
            "event": at - pd.to_timedelta(rng.integers(6, size=n), unit="min"),
            "known": at + pd.to_timedelta(rng.integers(210, size=n), unit="min"),
            "amount": rng.normal(size=n),
            "count": rng.integers(19, size=n),
        }
    )
    x.loc[::13, "known"] = pd.NaT
    x.loc[::9, "amount"] = np.inf
    x.loc[::11, "amount"] = np.nan
    return x


def _builder(single=False):
    return ms.DecayFeatures(
        "id" if single else ["id", "tag"],
        "event",
        ["amount", "count"],
        decision_time="at",
        available_at="known",
        half_lives=["3min", "1h"],
        statistics=["mass", "sum", "std", "mean", "ratio", "zscore", "effective_n"],
    )


@pytest.mark.parametrize("single", [True, False])
def test_restore_including_pending_ties_big_ids_and_missing_values(tmp_path, single):
    frame = _events()
    full = _builder(single)
    expected = full.fit_transform(frame)
    op = _builder(single).fit_batches([])
    actual = []
    start = 0
    for end in (0, 1, 21, 1000, 1001, 1293, len(frame)):
        if end > start:
            actual.append(op.partial_fit_transform(frame.iloc[start:end]))
        pos = f"source:3:{end}"
        path = tmp_path / f"part-{end}"
        assert op.save_checkpoint(path, position=pos) is op
        if os.name == "posix":
            assert path.stat().st_mode & 0o077 == 0
        if end == 1001:
            assert op.state_summary_["pending"] > 128
            assert op.state_summary_["entities"] > 0
        new = clone(op)
        assert new.load_checkpoint(path, position=pos) is new
        assert new.state_summary_ == op.state_summary_
        assert new._state_.serial == op._state_.serial
        pd.testing.assert_frame_equal(new.report_, op.report_)
        before = path.read_bytes()
        with pytest.raises(FileExistsError):
            new.save_checkpoint(path, position=pos)
        assert path.read_bytes() == before
        start = end
        op = new
    pd.testing.assert_frame_equal(pd.concat(actual), expected, check_exact=True)
    assert op.state_summary_ == full.state_summary_


def test_bad_files_preserve_live_state_and_do_not_mix_models(tmp_path):
    events = _events()
    current = _builder().fit(events.iloc[:500])
    expected = current.transform(events.iloc[500:530])
    path = tmp_path / "saved"
    _builder().fit(events[:1001]).save_checkpoint(path, position=np.int64(1001))
    for pos in ("1001", 1002, True, "", -1):
        with pytest.raises(ValueError, match="position"):
            current.load_checkpoint(path, position=pos)
    for change in (
        {"half_lives": ["180s", "1h"]},
        {"available_at": None},
        {"entity": ["tag", "id"]},
        {"values": ["count", "amount"]},
        {"prefix": "other"},
        {"statistics": ["mean"]},
    ):
        with pytest.raises(ValueError, match="configuration"):
            _builder().set_params(**change).load_checkpoint(path, position=1001)
    original = path.read_bytes()
    for data in [
        b"",
        b"}\n",
        original[:-1],
        original + b"x",
        original.replace(b"store", b"storeX"),
    ]:
        broken = tmp_path / "broken"
        broken.write_bytes(data)
        with pytest.raises(ValueError):
            current.load_checkpoint(broken, position=1001)
        pd.testing.assert_frame_equal(
            current.transform(events.iloc[500:530]), expected, check_exact=True
        )


@pytest.mark.parametrize("error", ["profile", "duplicate", "pending", "width", "serial", "date"])
def test_checksum_is_not_a_substitute_for_record_validation(tmp_path, error):
    path = tmp_path / "state"
    _builder().fit(_events(1001)).save_checkpoint(path, position=7)
    lines = [json.loads(v) for v in path.read_bytes().splitlines()[:-1]]
    first = lines[1]
    pending = lines[-1]
    if error == "profile":
        next(v for v in first[1] if v is not None)[3] = -1.0
    elif error == "duplicate":
        lines[2] = first
    elif error == "pending":
        pending[4] = [None, None]
    elif error == "width":
        pending[4].append(1.0)
    elif error == "serial":
        pending[1] = lines[-2][1]
    else:
        pending[0] = lines[0][3] - 1
    data = b"".join((json.dumps(x) + "\n").encode() for x in lines)
    path.write_bytes(data + (json.dumps([hashlib.sha256(data).hexdigest()]) + "\n").encode())
    with pytest.raises(ValueError, match="record"):
        _builder().load_checkpoint(path, position=7)


def test_failed_writes_clean_up_and_restore_checks_memory(tmp_path, monkeypatch):
    x = _events()
    op = _builder().fit(x.iloc[:750])
    path = tmp_path / "next"
    with monkeypatch.context() as m:
        from mifsift import file_output

        def concurrent_writer(tmp, final):
            path.write_text("someone else")
            raise FileExistsError

        m.setattr(file_output.os, "link", concurrent_writer)
        with pytest.raises(FileExistsError):
            op.save_checkpoint(path, position=750)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_text() == "someone else"
    with pytest.raises(ValueError, match="keys"):
        _builder().fit(x.assign(tag=x["at"])).save_checkpoint(tmp_path / "bad", position=7)
    assert list(tmp_path.iterdir()) == [path]
    snapshot = tmp_path / "ok"
    op.save_checkpoint(snapshot, position=750)
    monkeypatch.setattr("mifsift.memory_guard.resources.memory_budget", lambda: 1024)
    with pytest.raises(MemoryError, match="checkpoint"):
        clone(op).load_checkpoint(snapshot, position=750)


def test_large_release_stops_before_materializing_the_backlog(monkeypatch):
    import mifsift.decay as module

    n = 1200
    data = pd.DataFrame({"id": range(n), "at": pd.Timestamp("2024-01-01"), "x": 1.0, "y": 2.0})
    op = ms.DecayFeatures("id", "at", ["x", "y"], half_lives=[f"{h}min" for h in range(1, 21)]).fit(
        data
    )
    before = op.state_summary_.copy()
    later = data.iloc[:1].assign(at=pd.Timestamp("2024-01-02"))
    assert before["pending"] == n and before["entities"] == 0
    updates = 0
    original = module._update

    def count(*args):
        nonlocal updates
        updates += 1
        return original(*args)

    with monkeypatch.context() as m:
        m.setattr(module, "memory_limit", lambda: 1 << 20)
        m.setattr(module, "_update", count)
        with pytest.raises(MemoryError, match="budget"):
            op.partial_fit_transform(later)
        assert 0 < updates < n * 40 // 10
        assert op.state_summary_ == before
        m.setattr(module, "memory_limit", lambda: 1024)
        with pytest.raises(MemoryError, match="private decay stream"):
            next(op.transform_batches(later))
    expected = clone(op).fit(data).transform(later)
    pd.testing.assert_frame_equal(op.partial_fit_transform(later), expected, check_exact=True)


@pytest.mark.parametrize("seed", [901, 902, 903])
def test_unseen_values_arrive_as_separate_messages_without_double_counting(tmp_path, seed):
    rng = np.random.default_rng(seed)
    n = 1801
    time = pd.Timestamp("2025-11-02", tz="US/Eastern") + pd.to_timedelta(
        np.arange(n) // 4, unit="min"
    )
    delay = rng.choice([0, 0, 1, 4, 600], size=n)
    original = pd.DataFrame(
        dict(
            at=time,
            account=rng.integers(16, size=n),
            receipt=time + pd.to_timedelta(delay, unit="min"),
            amount=rng.normal(size=n),
            count=1.0,
        )
    )
    # Each source has its own availability. The event count is immediate.
    specs = dict(
        entity="account",
        time="at",
        half_lives=["6min", "4h"],
        statistics=["mass", "sum", "std", "mean", "zscore", "ratio"],
    )
    amount = ms.DecayFeatures(**specs, values="amount", available_at="receipt")
    count = ms.DecayFeatures(**specs, values="count")
    expected = pd.concat([amount.fit_transform(original), count.fit_transform(original)], axis=1)
    later = (delay > 0) & (original.receipt <= time[-1])
    q = original.drop(columns="receipt").assign(
        amount=original.amount.where(delay == 0), seen=time, query=True
    )
    updates = q.loc[later].assign(
        amount=original.amount[later], count=np.nan, seen=original.receipt[later], query=False
    )
    stream = pd.concat([q, updates]).reset_index().sort_values(["seen", "index"])
    stream = stream.reset_index(drop=True)
    live = ms.DecayFeatures(**specs, values=["amount", "count"], decision_time="seen")
    results = []
    pos = 0
    while pos < len(stream):
        end = min(len(stream), pos + int(rng.integers(12, 118)))
        block = stream.iloc[pos:end]
        fields = block.drop(columns=["query", "index"])
        value = live.partial_fit_transform(fields)
        results.append(value.loc[block["query"]])
        if pos < len(stream) // 2 <= end:
            path = tmp_path / "live.jsonl"
            live.save_checkpoint(path, position=end)
            live = clone(live).load_checkpoint(path, position=end)
        pos = end
    actual = pd.concat(results, ignore_index=True)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
