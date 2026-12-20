"""Conservative role detection and memory limits for automatic selection."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from .data import _names
from .history import time_ns
from .rules import _frame
from .sequence_labels import _release

_ENTITIES = {
    "entity",
    "client",
    "customer",
    "card",
    "account",
    "user",
    "person",
    "subject",
    "patient",
    "series",
    "session",
    "holder",
    "клиент",
    "карта",
    "счет",
}
_LINKS = {
    "merchant",
    "terminal",
    "device",
    "recipient",
    "counterparty",
    "address",
    "ip",
    "payee",
    "shop",
    "destination",
    "получатель",
    "устройство",
    "терминал",
}
_TIMES = {
    "time",
    "at",
    "timestamp",
    "ts",
    "datetime",
    "date",
    "dt",
    "time_stamp",
    "event_time",
    "event_at",
    "event_ts",
    "transaction_time",
    "tx_datetime",
    "transaction_timestamp",
    "operation_time",
    "время",
    "дата",
}
_RELEASE = {
    "label_available_at",
    "available_at",
    "known_at",
    "known",
    "released_at",
    "label_time",
    "fraud_time",
    "resolved_at",
}
_SERVICE = {
    "id",
    "index",
    "row_id",
    "transaction_id",
    "event_id",
    "tx_id",
    "operation_id",
    "uuid",
    "target",
    "label",
    "fraud",
    "is_fraud",
    "outcome",
    "y",
}
_FIELDS = {
    "label_available_at",
    "mode",
    "entity",
    "time",
    "events",
    "values",
    "links",
    "sequences",
    "symbols",
    "features",
    "ignore",
}


def frame_of(X):
    """Name positional arrays deterministically without altering dataframe labels."""
    if not isinstance(X, pd.DataFrame) and not hasattr(X, "to_pandas"):
        df = _frame(X)
        df.columns = [f"x{i}" for i in range(df.shape[1])]
        return df
    return _frame(X)


def numeric(s):
    return pd.api.types.is_numeric_dtype(s) or (
        s.dtype.kind == "O"
        and pd.api.types.infer_dtype(s, skipna=True)
        in ("integer", "floating", "mixed-integer-float", "decimal")
    )


def clean_values(df, names):
    out = df.copy(deep=False)
    for c in names:
        if c in df and not pd.api.types.is_numeric_dtype(df[c]):
            out[c] = pd.to_numeric(df[c], errors="coerce")
    return out


def _token(c):
    name = re.sub(r"([a-z])([A-Z])", r"\1_\2", str(c)).lower()
    return re.sub(r"[\s.-]+", "_", name)


def _key(c):
    return re.sub(r"^(?:id_|tx_)|_?(?:id|key|number)$", "", _token(c))


def _list_kind(s):
    """Inspect a bounded prefix. Empty cells carry no type information."""
    array = False
    for val in s:
        if pd.api.types.is_scalar(val) and pd.isna(val):
            continue
        if not isinstance(val, (np.ndarray, tuple, list, pd.Series)):
            if array or not pd.api.types.is_scalar(val):
                raise ValueError(f"Mixed or nested values in {s.name!r}. Set schema or exclude it")
            return None
        array = True
        if isinstance(val, np.ndarray) and val.ndim != 1:
            raise ValueError(f"Expected 1D history in {s.name!r}")
        for item in val[:64]:
            if not pd.api.types.is_scalar(item):
                raise ValueError(f"Nested history in {s.name!r}")
            if pd.isna(item):
                continue
            if isinstance(item, (float, int, np.number, bool, np.bool_)):
                return "sequences"
            if isinstance(item, str):
                return "symbols"
            raise ValueError(f"Ambiguous history in {s.name!r}. Declare schema or ignore it")
    if array:
        raise ValueError(
            f"Empty histories in {s.name!r}. Specify schema['sequences'] or schema['symbols']"
        )
    return None


def _one(names, name):
    if len(names) > 1:
        raise ValueError(f"Ambiguous {name} columns {names}. Specify schema['{name}']")
    return next(iter(names), None)


def roles(X, schema):
    if schema is not None and not isinstance(schema, Mapping):
        raise ValueError("schema must be a mapping of roles to column names")
    opts = dict(schema or {})
    if set(opts) - _FIELDS or opts.get("mode", "auto") not in ("table", "auto"):
        raise ValueError(f"Unknown schema role or mode. Choose from {sorted(_FIELDS)}")
    for field, value in opts.items():
        if field == "mode":
            continue
        names = _names(value)
        if (
            (field in {"time", "entity", "label_available_at"} and not isinstance(value, str))
            or len(set(names)) != len(names)
            or set(names) - set(X)
        ):
            raise ValueError(f"Invalid or unknown columns for schema[{field!r}]")
    table = opts.get("mode") == "table"
    if table and set(opts) - {"mode", "ignore", "features"}:
        raise ValueError("schema mode='table' only accepts features and ignore")
    ignored = set(_names(opts.get("ignore")))
    if ignored.intersection(
        c for k, v in opts.items() if k not in ("ignore", "mode") for c in _names(v)
    ):
        raise ValueError("Ignored fields cannot be assigned another schema role")
    availability = [c for c in X if c not in ignored and _token(c) in _RELEASE]
    available = (
        opts["label_available_at"]
        if "label_available_at" in opts
        else _one(availability, "label_available_at")
    )
    cols = [c for c in X if c not in ignored and c != available and _token(c) not in _RELEASE]
    sample = X.iloc[: min(max(len(X) // 2, 1), 512)]
    manual = set(
        c
        for k, v in opts.items()
        if k not in ("mode", "ignore", "label_available_at")
        for c in _names(v)
    )
    if manual - set(cols):
        raise ValueError("Label availability fields cannot be used as attributes")
    arrays = {"sequences": _names(opts.get("sequences")), "symbols": _names(opts.get("symbols"))}
    implicit = [c for c in cols if c not in manual]
    if not table:
        clocks = [
            c for c in implicit if _token(c) in _TIMES or pd.api.types.is_datetime64_any_dtype(X[c])
        ]
        guess = opts["time"] if "time" in opts else _one(clocks, "time")
        if guess is not None and not (X[guess].dtype.kind == "O" and _list_kind(sample[guess])):
            first, _ = split_rows(X, guess)
            sample = sample.iloc[:first]
        for c in implicit:
            if _token(c) in _SERVICE or _token(c) in {"labels", "target_history", "past_labels"}:
                continue
            if sample[c].dtype.kind == "O":
                kind = _list_kind(sample[c])
                if kind:
                    if kind in opts:
                        ignored.add(c)
                    else:
                        arrays[kind].append(c)
    nested = set(arrays["sequences"] + arrays["symbols"])
    simple = [c for c in implicit if c not in nested]
    times = [c for c in simple if _token(c) in _TIMES or pd.api.types.is_datetime64_any_dtype(X[c])]
    ids = [c for c in simple if _key(c) in _ENTITIES]
    links = [c for c in simple if _key(c) in _LINKS]
    entity = time = None
    if not table:
        time = opts["time"] if "time" in opts else _one(times, "time")
        entity = opts["entity"] if "entity" in opts else _one(ids, "entity")
        if (
            time is not None
            and entity is None
            and "id" in simple
            and sample["id"].duplicated().any()
        ):
            entity = "id"
        if (time is None) != (entity is None) or (
            entity is None and (links or any(opts.get(k) for k in ("links", "events", "values")))
        ):
            raise ValueError(
                "Cannot resolve event keys. Set schema={'entity': ..., 'time': ...} or schema={'mode': 'table'}"
            )
        if entity is not None and entity == time:
            raise ValueError("schema entity and time must be distinct")
    if available is not None and time is None:
        raise ValueError(
            "Label availability requires schema with event time. Use ignore for unrelated dates"
        )
    edges = _names(opts.get("links", links)) if entity is not None else []
    special = [
        c for c in (entity, time, *edges, *arrays["sequences"], *arrays["symbols"]) if c is not None
    ]
    if len(set(special)) != len(special):
        raise ValueError("Repeated key or history column in schema")
    excluded = set(special) | ignored
    keys = set(times + ids + links)
    excluded.update(
        c
        for c in simple
        if c in keys
        or _token(c) in _SERVICE
        or _token(c).endswith("_id")
        or _token(c) in {"labels", "target_history", "past_labels"}
    )
    raw = [c for c in cols if c not in excluded and not pd.api.types.is_datetime64_any_dtype(X[c])]
    if "features" in opts:
        raw = _names(opts["features"])
    values = []
    events = []
    if entity is not None:
        explicit = set(_names(opts.get("values")) + _names(opts.get("events")))
        for c in raw:
            if c in explicit:
                continue
            s = sample[c]
            if numeric(s) and not pd.api.types.is_bool_dtype(s):
                values.append(c)
            elif 1 < s.nunique() <= 128:
                events.append(c)
        values = _names(opts.get("values", values))
        events = _names(opts.get("events", events))
    if set(special).intersection(raw + values + events) or set(events).intersection(values):
        raise ValueError("Attributes, history sources and keys have conflicting schema roles")
    if any(not isinstance(c, str) for c in special + values + events):
        raise ValueError("History columns require string names in schema")
    assigned = set(special + raw + values + events)
    return dict(
        entity=entity,
        time=time,
        label_available_at=available,
        links=edges,
        features=raw,
        events=events,
        values=values,
        **arrays,
        ignored=[c for c in X if c not in assigned],
    )


def memory_limit():
    """Budget part of available memory, respecting Linux container limits if present."""
    limit = 384 << 20
    try:
        limit = min(limit, os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 4)
    except (OSError, ValueError, AttributeError):
        pass
    for cap, usage in (
        ("memory.max", "memory.current"),
        ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes"),
    ):
        try:
            path = Path("/sys/fs/cgroup")
            remain = int((path / cap).read_text()) - int((path / usage).read_text())
            limit = min(limit, remain // 4)
        except (OSError, ValueError):
            continue
    if limit < 16 << 20:
        raise MemoryError("Insufficient working memory for automatic selection")
    return limit


def split_rows(df, time):
    """Split without separating simultaneous operations. Respect the final audit boundary."""
    n = len(df)
    if n < 12:
        raise ValueError("Automatic selection requires at least 12 rows")
    if time is None:
        return 11 * n // 20, 4 * n // 5
    t = time_ns(df[time])
    if (t[1:] < t[:-1]).any():
        raise ValueError("Sort the event journal by time before automatic selection")
    boundaries = np.flatnonzero(t[1:] != t[:-1]) + 1
    if len(boundaries) < 2:
        raise ValueError("Automatic selection requires three distinct periods")
    j = 1 + np.argmin(abs(boundaries[1:] - 0.8 * n))
    i = np.argmin(abs(boundaries[:j] - 0.55 * n))
    return int(boundaries[i]), int(boundaries[j])


def bounded_arrays(df, schema):
    """Recent operations suffice for all automatically requested count windows."""
    names = schema["sequences"] + schema["symbols"]
    if not names:
        return df
    result = df.copy(deep=False)
    for c in names:

        def recent(row, c=c):
            if pd.api.types.is_scalar(row) and pd.isna(row):
                return []
            if isinstance(row, pd.Series):
                row = row.to_numpy()
            if not isinstance(row, (np.ndarray, list, tuple)):
                raise ValueError(f"Expected an array in {c!r}, check schema")
            return row[-20:]

        result[c] = df[c].map(recent)
    return result


def periods(df, schema):
    a, b = split_rows(df, schema["time"])
    rows = np.arange(len(df))
    if schema["label_available_at"] is None:
        return rows, a, b, a
    times, zone = time_ns(df[schema["time"]], return_aware=True)
    release = _release(times, zone, df[schema["label_available_at"]], None)
    eligible = (release != pd.NaT.value) & (release < np.where(rows < a, times[a], times[b]))
    keep = rows[((rows >= b) & (release != pd.NaT.value)) | eligible]
    before, tune = np.searchsorted(keep, [a, b])
    if before < 2 or tune == before:
        raise ValueError("Insufficient released labels before tuning or audit")
    return keep, int(before), int(tune), a
