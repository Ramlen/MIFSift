"""Local replay state. Fixed SQLite schema, no executable deserialization."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from .auto_schema import clean_values
from .history import _check_zone, time_ns

_SCHEMA = (
    "CREATE TABLE progress (id INTEGER PRIMARY KEY, model TEXT, rows_done INTEGER, "
    "batches INTEGER, last_tick INTEGER, zone INTEGER, finished INTEGER, retained INTEGER)",
    "CREATE TABLE history (pos INTEGER PRIMARY KEY, who, tick INTEGER, payload TEXT, recent INTEGER)",
    "CREATE INDEX by_entity ON history(who, pos DESC) WHERE recent=1",
    "CREATE INDEX by_time ON history(tick)",
)


def _connect(path, new, *, read_only=False):
    if path is not None:
        path = Path(path).absolute()
        if new:
            # Do not truncate existing checkpoints, even after a failed run.
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        elif path.is_symlink() or not path.is_file():
            raise ValueError("Expected an existing regular checkpoint file")
    # An empty name creates a private SQLite temporary database, deleted on close.
    mode = "ro" if read_only else "rw"
    db = sqlite3.connect("" if path is None else path.as_uri() + "?mode=" + mode, uri=True)
    try:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA cache_size=-8192")
        if hasattr(db, "setlimit"):
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 8 << 20)
        if not new:
            schema = {row[0] for row in db.execute("SELECT sql FROM sqlite_master LIMIT 5")}
            if schema != set(_SCHEMA):
                raise ValueError("Invalid MIFSift checkpoint schema")
        return db
    except Exception:
        db.close()
        raise


def _progress(db, model):
    row = db.execute("SELECT * FROM progress WHERE id=1").fetchone()
    if not row or row[1] != model._checkpoint_id_:
        raise ValueError("Checkpoint belongs to a different fitted AutoSelector")
    _, _, rows, batches, tick, zone, finished, retained = row
    if any(type(v) is not int or v < 0 for v in (rows, batches, retained)) or finished not in (
        0,
        1,
    ):
        raise ValueError("Invalid checkpoint counters")
    if (tick is not None) != bool(rows and model._history_fields_) or (
        tick is not None and (type(tick) is not int or zone not in (0, 1))
    ):
        raise ValueError("Invalid checkpoint time")
    status = dict(
        rows=rows,
        batches=batches,
        last_time_ns=tick,
        completed=bool(finished),
        history_rows=retained,
    )
    return status, zone


def checkpoint_status(model, path):
    """Read a committed cursor independently of a suspended producer."""
    with closing(_connect(path, False, read_only=True)) as db:
        return _progress(db, model)[0]


def _scalar(value):
    if isinstance(value, np.generic):
        value = value.item()
    if type(value) in (str, int, float, bool):
        return value
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None
    raise ValueError("Disk history requires scalar string, number or boolean event values")


def _key(value):
    value = _scalar(value)
    # Avoid SQLite integer overflow for unsigned identifiers.
    if type(value) is int and not -(1 << 63) <= value < (1 << 63):
        return str(value).encode("ascii")
    return value


class Checkpoint:
    """Separate global graph horizon and indexed tails for the entities in this batch."""

    def __init__(self, model, path, resume, lookback):
        self.model = model
        self.lookback = lookback
        self.days = pd.Timedelta(days=model._graph_days_).value
        self.entity, self.time = model._keys_
        self.columns = [c for c in model._history_fields_ if c != self.time]
        self.db = _connect(path, not resume)
        try:
            if not resume:
                with self.db:
                    for sql in _SCHEMA:
                        self.db.execute(sql)
                    self.db.execute(
                        "INSERT INTO progress VALUES(1, ?, 0, 0, NULL, NULL, 0, 0)",
                        (model._checkpoint_id_,),
                    )
            self.status, self.zone = _progress(self.db, model)
            if resume:
                retained = self.db.execute("SELECT count(*) FROM history").fetchone()[0]
                latest = self.db.execute("SELECT max(tick) FROM history").fetchone()[0]
                if retained != self.status["history_rows"] or latest != self.status["last_time_ns"]:
                    raise ValueError("Incomplete checkpoint history")
            self.db.execute("CREATE TEMP TABLE wanted (who PRIMARY KEY)")
        except Exception:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def _wanted(self, frame):
        self.db.execute("DELETE FROM wanted")
        self.db.executemany(
            "INSERT OR IGNORE INTO wanted VALUES(?)",
            ((_key(v),) for v in frame[self.entity].unique()),
        )

    def fetch(self, frame, first, zone, limit):
        """Retrieve all graph edges in scope, plus older rows for active clients only."""
        _check_zone(zone, self.zone)
        queries, args = [], []
        if self.model._counts_:
            self._wanted(frame)
            queries.append(
                "SELECT pos, tick, payload FROM history WHERE recent=1 AND who IN (SELECT who FROM wanted)"
            )
        if self.days:
            queries.append("SELECT pos, tick, payload FROM history WHERE tick>=?")
            args.append(max(int(first) - self.days, -(1 << 63)))
        sql = " UNION ".join(queries) + " ORDER BY pos LIMIT ?"
        # Stream into columns to avoid allocating a list of all SQLite records.
        data = {c: [] for c in self.columns}
        ticks = []
        for _, tick, payload in self.db.execute(sql, (*args, limit + 1)):
            if len(ticks) == limit:
                raise MemoryError(
                    "Active history exceeds the context limit. Reduce batch_size. "
                    "Graph features require the full active time window"
                )
            values = json.loads(payload)
            if not isinstance(values, list) or len(values) != len(data):
                raise ValueError("Invalid checkpoint event")
            for c, v in zip(self.columns, values):
                data[c].append(v)
            ticks.append(tick)
        if not ticks:
            return None
        result = pd.DataFrame(data, dtype=object)
        result[self.time] = pd.to_datetime(ticks, unit="ns", utc=zone)
        return clean_values(result, self.model.schema_["values"])

    def _write(self, frame):
        if frame is None or not len(frame):
            return 0
        ticks = time_ns(frame[self.time])
        ids = frame[self.entity]
        values = frame[self.columns].itertuples(index=False, name=None)
        self.db.executemany(
            "INSERT INTO history(who,tick,payload,recent) VALUES(?,?,?,?)",
            (
                (
                    _key(k),
                    int(t),
                    json.dumps(
                        [_scalar(x) for x in row], ensure_ascii=False, separators=(",", ":")
                    ),
                    int(self.model._counts_),
                )
                for k, t, row in zip(ids, ticks, values)
            ),
        )
        removed = 0
        if self.model._counts_:
            self._wanted(frame)
            action = "UPDATE history SET recent=0" if self.days else "DELETE FROM history"
            changed = self.db.execute(
                action
                + """ WHERE pos IN (
                    SELECT pos FROM (
                        SELECT pos, row_number() OVER (PARTITION BY who ORDER BY pos DESC) AS n
                        FROM history WHERE recent=1 AND who IN (SELECT who FROM wanted)
                    ) WHERE n > ?
                )""",
                (self.lookback,),
            ).rowcount
            if not self.days:
                removed += changed
        if self.days:
            threshold = max(int(ticks[-1]) - self.days, -(1 << 63))
            removed += self.db.execute(
                "DELETE FROM history WHERE recent=0 AND tick<?", (threshold,)
            ).rowcount
        return len(frame) - removed

    def commit(self, batch, n, tick, zone, *, seed=None, finished=False):
        """Advance the cursor and the history together or neither of them."""
        old = self.status
        with self.db:
            # Check the cursor under the write lock. A concurrent producer cannot
            # overwrite progress even when two readers started at the same row.
            changed = self.db.execute(
                "UPDATE progress SET finished=? WHERE rows_done=? AND finished=?",
                (int(finished), old["rows"], int(old["completed"])),
            ).rowcount
            if changed != 1:
                raise RuntimeError("Checkpoint already advanced by a different producer")
            retained = old["history_rows"] + self._write(seed) + self._write(batch)
            self.db.execute(
                """UPDATE progress SET rows_done=rows_done+?, batches=batches+?,
                   last_tick=?, zone=?, retained=?""",
                (n, int(n > 0), tick, zone, retained),
            )
            self.status, self.zone = _progress(self.db, self.model)
