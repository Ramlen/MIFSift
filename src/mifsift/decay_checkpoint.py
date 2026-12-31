"""Streaming snapshots of exponential profiles. One data record at a time."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import os
from copy import copy
from pathlib import Path

import numpy as np

from .file_output import publish_file
from .history import _NAT
from .memory_guard import guard

_FORMAT = "mifsift-decay/1"
_LIMIT = 1 << 20  # bytes per record, not per file


def _scalar(v):
    if isinstance(v, np.generic) and v.dtype.kind in "biufU":
        v = v.item()
    if type(v) in (str, bool) or (type(v) is float and math.isfinite(v)):
        return v
    if type(v) is int and -(2**63) <= v < 2**64:
        return v
    raise ValueError("Checkpoint keys must be strings, booleans or finite 64-bit numbers")


def _position(value):
    v = _scalar(value)
    if type(v) is str and v.strip() or type(v) is int and v >= 0:
        return v
    raise ValueError("Expected a nonempty string or nonnegative integer position")


def _settings(op):
    # Both the physical scales and output labels matter (60min vs 1h).
    return [
        [_scalar(c) for c in op._keys],
        [_scalar(c) for c in op._cols],
        [
            _scalar(c) if c is not None else None
            for c in (op.time, op.decision_time, op.available_at)
        ],
        op._scales,
        op._stats,
        [field[0] for field in op._fields],
    ]


def _line(items):
    data = (
        json.dumps(items, allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode()
    if len(data) > _LIMIT:
        raise ValueError("A decay checkpoint record exceeds 1 MiB")
    return data


def save(op, state, path, position):
    def as_key(key):
        keys = (key,) if len(op._keys) == 1 else key
        return [_scalar(k) for k in keys]

    header = [
        _FORMAT,
        _settings(op),
        _position(position),
        state.cursor,
        state.aware,
        state.serial,
        len(state.profiles),
        len(state.pending),
    ]
    digest = hashlib.sha256()
    with publish_file(path, binary=True) as f:

        def emit(row):
            data = _line(row)
            digest.update(data)
            f.write(data)

        emit(header)
        for key, moments in state.profiles.items():
            emit([as_key(key), moments])
        for release, serial, key, time, values in state.pending:
            # Missing and infinite observations both have zero contribution.
            items = [v if math.isfinite(v) else None for v in values]
            emit([release, serial, as_key(key), time, items])
        f.write(_line([digest.hexdigest()]))


def _require(ok):
    if not ok:
        raise ValueError("Invalid decay checkpoint record")


def _array(values, width):
    _require(isinstance(values, list) and len(values) == width)
    return values


def _key(op, raw):
    keys = tuple(_scalar(k) for k in _array(raw, len(op._keys)))
    return keys[0] if len(keys) == 1 else keys


def _counter(v):
    return type(v) is int and 0 <= v < 2**63


def _tick(v):
    return type(v) is int and _NAT < v < 2**63


def _finite(v):
    return type(v) is float and math.isfinite(v)


def _moment(m, cursor):
    if m is None:
        return None
    t, mass, center, std, squares = _array(m, 5)
    _require(_tick(t) and t < cursor and all(map(_finite, m[1:])))
    _require(mass >= 1 and std >= 0 and 1 <= squares <= mass)
    return t, mass, center, std, squares


def _read(op, bank, f, position):
    digest = hashlib.sha256()

    def take(n):
        data = f.readline(_LIMIT + 1)
        _require(data.endswith(b"\n") and len(data) <= _LIMIT)
        digest.update(data)
        return _array(json.loads(data.decode("utf-8")), n)

    fmt, settings, saved, cursor, aware, serial, count, pending = take(8)
    if fmt != _FORMAT or _line(settings) != _line(_settings(op)):
        raise ValueError("Checkpoint configuration differs from this DecayFeatures")
    if type(saved) is not type(position) or saved != position:
        raise ValueError("Checkpoint position does not match the next source position")
    _require(all(map(_counter, (serial, count, pending))) and count + pending <= serial)
    _require(
        (_tick(cursor) and type(aware) is bool)
        or (cursor is None and aware is None and serial == 0)
    )
    cell, item = op._state_costs()
    guard("decay checkpoint", count * cell + pending * (item + 96) + os.fstat(f.fileno()).st_size)
    bank.cursor, bank.aware, bank.serial = cursor, aware, serial
    width = len(op._cols) * len(op._scales)
    for _ in range(count):
        raw, moments = take(2)
        key = _key(op, raw)
        _require(key not in bank.profiles)
        profile = tuple(_moment(v, cursor) for v in _array(moments, width))
        _require(any(v is not None for v in profile))
        bank.profiles[key] = profile
    seen = set()
    for _ in range(pending):
        release, i, raw, time, values = take(5)
        _require(_tick(time) and _tick(release) and time <= cursor <= release)
        _require(_counter(i) and 0 < i <= serial and i not in seen)
        seen.add(i)
        items = _array(values, len(op._cols))
        _require(any(map(_finite, items)) and all(x is None or _finite(x) for x in items))
        v = tuple(math.nan if x is None else x for x in items)
        bank.pending.append((release, i, _key(op, raw), time, v))
    if f.readline(128) != _line([digest.hexdigest()]) or f.read(1):
        raise ValueError("Decay checkpoint checksum or length mismatch")
    heapq.heapify(bank.pending)


def restore(op, path, position):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a local regular decay checkpoint")
    # Keep the live operator intact until all records and the trailer have passed.
    candidate = copy(op)
    bank = candidate._start()
    try:
        with path.open("rb") as f:
            _read(candidate, bank, f, _position(position))
    except (RecursionError, OverflowError, TypeError, json.JSONDecodeError) as err:
        raise ValueError("Invalid decay checkpoint") from err
    candidate._save(bank)
    vars(op).update(vars(candidate))
