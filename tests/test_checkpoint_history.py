"""Whole-history compression, bounded replay and interrupted local checkpoints."""

import pickle
import sqlite3
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from mifsift import AutoSelector
from mifsift.auto_history import _carry, build_context

LAG = "windows__amount__mean__1"


def journal(n, clients=7):
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "client": np.arange(n) % clients,
            "time": pd.date_range("2025", periods=n, freq="s", tz="Europe/Paris"),
            "amount": rng.normal(size=n),
        }
    )


@pytest.fixture(scope="module")
def trained():
    df = journal(1500)
    y = (np.roll(df.amount, 7) > 0.8).astype(int)
    model = AutoSelector("light").fit(df.iloc[:1200], y[:1200])
    assert LAG in model.selected_features_
    return model, df.iloc[1200:]


@pytest.mark.parametrize("graph_days,counts", [(0, True), (1, True), (1, False)])
def test_reverse_blocks_match_whole_history_including_boundary_ties(graph_days, counts):
    df = journal(15018)
    df["time"] = pd.date_range("2023", periods=len(df), freq="h")
    df.loc[:1, "client"] = 467
    df.loc[len(df) - 43 :, "time"] = df.time.iloc[-1]
    # A returning entity whose observations span several reverse blocks.
    df.loc[::2011, "client"] = 198
    fields = list(df)
    keys = ("client", "time")
    expected = _carry(df, keys, graph_days, counts)
    actual = build_context(df.assign(target=1), fields, keys, graph_days, counts, 4096)
    pd.testing.assert_frame_equal(actual, expected)
    with pytest.raises(MemoryError, match="context limit"):
        build_context(df, fields, keys, graph_days, counts, len(expected) - 1)
    with pytest.raises(ValueError, match="Sort"):
        build_context(df.iloc[::-1], fields, keys, graph_days, counts, 4096)


def test_fit_returns_to_customer_absent_from_search_sample():
    df = journal(130000)
    df.loc[0, "client"] = 467
    target = (np.roll(df.amount, 7) > 0.8).astype(int)
    m = AutoSelector("light").fit(df, target)
    assert m.sample_["window_rows"] < len(df)
    query = df.iloc[:1].copy()
    query["time"] = df.time.iloc[-1] + pd.Timedelta(seconds=1)
    assert m.transform(query)[LAG].iloc[0] == df.amount.iloc[0]


def test_checkpoint_resume_preserves_groups_training_tie_and_index(trained, tmp_path):
    m, original = trained
    df = original.copy()
    df.index = np.arange(len(df))[::-1] // 2
    df["time"] = pd.date_range(m._context_.time.iloc[-1], periods=100, freq="min").repeat(3)
    expected = m.transform(df)
    path = tmp_path / "progress.sqlite"

    # The input and output shard sizes both split timestamps.
    def incoming(rows):
        return (rows.iloc[i : i + 5] for i in range(0, len(rows), 5))

    iterator = m.transform_batches(incoming(df), batch_size=13, checkpoint=path)
    prefix = pd.concat([next(iterator), next(iterator), next(iterator)])
    state = m.checkpoint_status(path)
    assert not state["completed"] and state["batches"] == 3
    assert state["rows"] == len(prefix)
    assert state["last_time_ns"] == df.time.iloc[len(prefix) - 1].value
    assert state["last_time_ns"] < df.time.iloc[len(prefix)].value
    iterator.close()
    clone = pickle.loads(pickle.dumps(m))
    with pytest.raises(ValueError, match="strictly after"):
        list(clone.transform_batches(df.iloc[len(prefix) - 1 :], checkpoint=path, resume=True))
    assert clone.checkpoint_status(path) == state
    tail = clone.transform_batches(
        lambda: incoming(df.iloc[len(prefix) :]), batch_size=27, checkpoint=path, resume=True
    )
    actual = pd.concat([prefix, *tail])
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    state = clone.checkpoint_status(path)
    assert state["completed"] and state["rows"] == len(df)
    assert state["history_rows"] == 7 * 20
    assert state["last_time_ns"] == df.time.iloc[-1].value


def test_large_tie_and_chronology_across_shards(trained, tmp_path, monkeypatch):
    m, df = trained
    tied = df.copy()
    tied["time"] = df.time.iloc[0]
    expected = m.transform(tied)
    source = iter([tied.iloc[:43], tied.iloc[43:180], tied.iloc[180:]])
    batches = list(m.transform_batches(source, batch_size=8))
    assert len(batches) == 1
    pd.testing.assert_frame_equal(batches[0], expected)
    with pytest.raises(ValueError, match="Sort"):
        list(m.transform_batches(iter([df.iloc[10:20], df.iloc[4:10]]), batch_size=2))
    monkeypatch.setattr("mifsift.auto.memory_limit", lambda: 8192)
    path = tmp_path / "large"
    with pytest.raises(MemoryError, match="Simultaneous"):
        list(m.transform_batches(iter([tied.iloc[:5], tied.iloc[5:]]), checkpoint=path))
    state = m.checkpoint_status(path)
    assert not state["completed"] and state["rows"] == 0


def test_private_spill_preserves_inactive_and_new_customers(trained):
    m, test = trained
    df = test.copy()
    df["client"] = np.arange(len(df)) + 700
    df.iloc[-2:, 0] = [0, 700]
    expected = m.transform(df)
    assert expected[LAG].iloc[:-2].isna().all()
    assert expected[LAG].iloc[-1] == df.amount.iloc[0]
    op = deepcopy(m)
    op._context_limit_ = 150
    actual = pd.concat(op.transform_batches(df, batch_size=11))
    pd.testing.assert_frame_equal(actual, expected)
    pd.testing.assert_frame_equal(op._context_, m._context_)


def test_recover_after_source_failure_and_do_not_store_connection(trained, tmp_path):
    m, df = trained
    path = tmp_path / "progress.sqlite"

    class Source:
        columns = tuple(df)
        path = "example-key-private"

        def __call__(self):
            yield df.iloc[:31]
            yield df.iloc[31:58]
            raise OSError("read failure")

    rows = []
    with pytest.raises(OSError, match="read failure"):
        for part in m.transform_batches(Source(), batch_size=17, checkpoint=path):
            rows.append(part)
    state = m.checkpoint_status(path)
    assert not state["completed"]
    assert state["rows"] == sum(map(len, rows)) > 0
    assert Source.path.encode() not in path.read_bytes()
    assert Source.path.encode() not in pickle.dumps(m)
    rest = m.transform_batches(df.iloc[state["rows"] :], checkpoint=path, resume=True)
    pd.testing.assert_frame_equal(pd.concat([*rows, *rest]), m.transform(df))


def test_wrong_model_and_foreign_database_are_rejected(trained, tmp_path):
    m, df = trained
    path = tmp_path / "state"
    with pytest.raises(ValueError, match="requires"):
        list(m.transform_batches(df, resume=True))
    with pytest.raises(ValueError, match="requires"):
        list(m.transform_batches(df, checkpoint=path, resume=True, context=df))
    list(m.transform_batches(df, checkpoint=path))
    with pytest.raises(FileExistsError):
        list(m.transform_batches(df, checkpoint=path))
    another = deepcopy(m)
    another._checkpoint_id_ = "different"
    with pytest.raises(ValueError, match="different"):
        another.checkpoint_status(path)
    with sqlite3.connect(path) as db:
        db.execute("CREATE TRIGGER bad BEFORE DELETE ON history BEGIN SELECT 1; END")
    db.close()
    with pytest.raises(ValueError, match="schema"):
        list(m.transform_batches(df, checkpoint=path, resume=True))


def test_raw_table_has_row_cursor_only(tmp_path):
    x = journal(1100)[["amount"]]
    x["path"] = "placeholder"
    m = AutoSelector("light").fit(x, (x.amount > 0).astype(int))
    path = tmp_path / "table"
    g = m.transform_batches(x, batch_size=15, checkpoint=path)
    out = next(g)
    g.close()
    assert m.checkpoint_status(path) == dict(
        rows=15, batches=1, last_time_ns=None, history_rows=0, completed=False
    )
    rest = m.transform_batches(x.iloc[15:], resume=True, checkpoint=path)
    pd.testing.assert_frame_equal(pd.concat([out, *rest]), m.transform(x))


def test_graph_keeps_all_entities_in_horizon_or_fails_before_emission(tmp_path):
    rng = np.random.default_rng(42)
    n = 1600
    common = rng.random(n) > 0.7
    df = pd.DataFrame(
        {
            "client": np.arange(n) % 177,
            "time": pd.date_range("2025", periods=n, freq="15min"),
            "device": np.where(common, 0, np.arange(n) + 1),
        }
    )
    target = (common ^ (rng.random(n) < 0.03)).astype(int)
    m = AutoSelector("light").fit(df.iloc[:1200], target[:1200])
    assert m._graph_days_ == 1 and not m._counts_
    future = df.iloc[1200:]
    path = tmp_path / "graph"
    parts = m.transform_batches(future, checkpoint=path, batch_size=17)
    pd.testing.assert_frame_equal(pd.concat(parts), m.transform(future))
    assert m.checkpoint_status(path)["history_rows"] == 97
    m._context_limit_ = 97
    dense = future.copy()
    dense["time"] = pd.date_range(
        df.time.iloc[1199] + pd.Timedelta(seconds=1), periods=len(future), freq="s"
    )
    failed = tmp_path / "failed"
    with pytest.raises(MemoryError, match="full active time window"):
        next(m.transform_batches(dense, checkpoint=failed, batch_size=17))
    assert m.checkpoint_status(failed)["rows"] == 0


def test_corrupt_state_does_not_resume_without_history(trained, tmp_path):
    m, df = trained
    path = tmp_path / "damaged"
    list(m.transform_batches(df.iloc[:40], checkpoint=path))
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM history")
    db.close()
    with pytest.raises(ValueError, match="Incomplete"):
        list(m.transform_batches(df.iloc[40:], checkpoint=path, resume=True))


def test_mapped_keys_sliced_offset_and_disorder(tmp_path):
    n = 16000
    ids = np.arange(n, dtype=np.uint32) % 17
    ids[20] = 183
    ticks = np.arange(n).astype("datetime64[s]").astype("datetime64[ns]")

    def mapped(name, values):
        path = tmp_path / name
        values.tofile(path)
        return np.memmap(path, mode="r", dtype=values.dtype)[10:]

    df = pd.DataFrame({"client": mapped("ids", ids), "time": mapped("ticks", ticks)}, copy=False)
    expected = _carry(df, ("client", "time"), 0, True)
    actual = build_context(df, list(df), ("client", "time"), 0, True, 4096)
    pd.testing.assert_frame_equal(actual, expected)
    ticks[4100] = ticks[5000]
    unordered = pd.DataFrame({"client": ids[10:], "time": mapped("bad", ticks)}, copy=False)
    with pytest.raises(ValueError, match="Sort"):
        build_context(unordered, list(df), ("client", "time"), 0, True, 4096)


def test_read_only_remote_csv_with_private_client(trained, tmp_path):
    from io import BytesIO

    from mifsift.sources import BatchSource

    m, df = trained
    raw = df.to_csv(index=False).encode()

    class MockClient:
        def head_object(self, **kw):
            return {"ETag": "local-stub", "ContentLength": len(raw)}

        def get_object(self, **kw):
            assert kw["IfMatch"] == "local-stub"
            return {"Body": BytesIO(raw)}

    source = BatchSource(
        "s3://fixture-private/example.csv",
        client=MockClient(),
        batch_size=11,
        csv_options={"parse_dates": ["time"]},
    )
    path = tmp_path / "csv"
    actual = pd.concat(m.transform_batches(source, batch_size=9, checkpoint=path))
    pd.testing.assert_frame_equal(actual, m.transform(df.reset_index(drop=True)))
    assert b"fixture-private" not in path.read_bytes()
    assert b"fixture-private" not in pickle.dumps(m)
