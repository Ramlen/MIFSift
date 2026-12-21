"""Exact, target-free removal of empty, constant and repeated feature columns."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from .data import _names
from .rules import _frame

_BLOCK = 65_536
_SAMPLE = 32
_HISTORY = (list, tuple, np.ndarray, pd.Series)
_NO_COPY = object()


def _scalar(value):
    """Use Python's exact integer/float comparisons even above 2**53."""
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value)
    if isinstance(value, np.timedelta64):
        return pd.Timedelta(value)
    return value.item() if isinstance(value, np.generic) else value


def _missing(value):
    return pd.api.types.is_scalar(value) and bool(pd.isna(value))


def _token(value):
    if _missing(value):
        return None
    if isinstance(value, _HISTORY):
        return (
            "history",
            None if isinstance(value, np.ndarray) and value.ndim == 0 else len(value),
        )
    try:
        return hash(_scalar(value))
    except TypeError:
        return "object"


def _same(x, y):
    if x is y:
        return True
    if isinstance(x, _HISTORY) or isinstance(y, _HISTORY):
        if not (isinstance(x, _HISTORY) and isinstance(y, _HISTORY)):
            return False
        if isinstance(x, np.ndarray) and x.ndim == 0:
            return isinstance(y, np.ndarray) and y.ndim == 0 and _same(x.item(), y.item())
        if isinstance(y, np.ndarray) and y.ndim == 0:
            return False
        return len(x) == len(y) and all(_same(a, b) for a, b in zip(x, y))
    if _missing(x) or _missing(y):
        return _missing(x) and _missing(y)
    return bool(_scalar(x) == _scalar(y))


def _equal(a, b):
    """Compare one block. Never rely on NumPy's lossy integer/float promotion."""
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        if a.dtype.kind in "biuf" and b.dtype.kind in "biuf":
            if np.result_type(a, b).kind != "f":
                return np.array_equal(a, b)
            # A large uint64 and int64 can also be promoted to float64.
            if all(
                x.dtype.kind not in "iu"
                or x.itemsize < 8
                or (int(x.min()) >= -(2**53) and int(x.max()) <= 2**53)
                for x in (a, b)
            ):
                return np.array_equal(a, b, equal_nan=True)
    if not isinstance(a, np.ndarray) and type(a) is type(b) and a.dtype == b.dtype and a.equals(b):
        return True
    return all(_same(a[i], b[i]) for i in range(len(a)))


def _blocks(n, rows):
    for start in range(0, n, _BLOCK):
        part = slice(start, min(start + _BLOCK, n))
        yield part if rows is None else rows[part]


def _first_change(values, first, n, rows):
    """A sparse, nearly constant column may differ only outside the sample."""
    missing = _missing(first)
    offset = 0
    for part in _blocks(n, rows):
        block = values[part]
        if missing:
            changed = ~pd.isna(block)
        elif isinstance(block, np.ndarray) and (
            block.dtype.kind in "biufmM"
            or pd.api.types.infer_dtype(block, skipna=False) == "string"
        ):
            changed = block != first
        elif not isinstance(block, np.ndarray) and (
            isinstance(block.dtype, (pd.CategoricalDtype, pd.StringDtype))
            or pd.api.types.is_numeric_dtype(block)
        ):
            changed = block != first
            if hasattr(changed, "fillna"):
                changed = changed.fillna(True)
            changed = np.asarray(changed, dtype=bool) | block.isna()
        else:
            for i in range(len(block)):
                if not _same(block[i], first):
                    return offset + i
            offset += len(block)
            continue
        if changed.any():
            return offset + int(changed.argmax())
        offset += len(block)
    return None


def _values(series):
    return series.to_numpy(copy=False) if isinstance(series.dtype, np.dtype) else series.array


def same_values(left, right):
    """Check aligned series for identical values, allowing lossless dtype changes."""
    a, b = _values(left), _values(right)
    return len(a) == len(b) and all(_equal(a[block], b[block]) for block in _blocks(len(a), None))


def screen_columns(frame, names, fixed=(), *, rows=None):
    """Screen candidates on supplied positional rows only. Fixed inputs win duplicate ties."""
    names, fixed = list(names), list(fixed)
    columns = fixed + names
    if len(set(columns)) != len(columns) or not set(columns).issubset(frame.columns):
        raise ValueError("Expected known, unique and disjoint features and conditional columns")
    if isinstance(rows, slice):
        frame = frame.iloc[rows]
        rows = None
    if rows is not None:
        rows = np.asarray(rows)
        if rows.dtype.kind == "b":
            rows = np.flatnonzero(rows)
    n = len(frame) if rows is None else len(rows)
    if not n:
        raise ValueError("Expected at least one row")
    probe = np.linspace(0, n - 1, num=min(n, _SAMPLE), dtype=np.intp)
    if rows is not None:
        probe = rows[probe]
    groups = defaultdict(list)
    reasons, copies = [], []
    for pos, name in enumerate(columns):
        values = _values(frame[name])
        sample = values[probe]
        tokens = tuple(_token(sample[i]) for i in range(len(sample)))
        reason = "selected"
        duplicate = _NO_COPY
        change = None
        if len(set(tokens)) == 1:
            change = _first_change(values, sample[0], n, rows)
            if change is None:
                reason = "empty" if _missing(sample[0]) else "constant"
        if reason == "selected":
            # A differing sample rejects a match. Equal signatures only nominate
            # comparisons; deletion requires exact equality on every row.
            bucket = groups[tokens, change]
            for other in bucket:
                ref = _values(frame[other])
                if all(_equal(values[part], ref[part]) for part in _blocks(n, rows)):
                    duplicate = other
                    reason = "duplicate"
                    break
            if duplicate is _NO_COPY:
                bucket.append(name)
        if pos >= len(fixed):
            reasons.append(reason)
            copies.append(None if duplicate is _NO_COPY else duplicate)
    return pd.DataFrame(
        dict(
            feature=pd.Series(names, dtype=object),
            selected=pd.Series([r == "selected" for r in reasons], dtype=bool),
            reason=pd.Series(reasons, dtype=object),
            duplicate_of=pd.Series(copies, dtype=object),
        )
    )


def clean_features(data, features=None, conditional=None, *, return_report=False):
    """Remove only all-missing, constant and exactly repeated feature columns.

    Supply predictors alone or list candidates explicitly. Columns outside features
    stay in the output. Conditional columns are protected and compared first.
    Ties among candidates follow features order; the output retains input order.
    Aligned nulls compare equal. A single observed value with intermittent missingness
    is retained because the missingness pattern can carry information.

    Returns a DataFrame or (DataFrame, report) with return_report=True.
    Determine the retained schema on training rows and replay it on later data.
    """
    if not isinstance(return_report, (bool, np.bool_)):
        raise ValueError("return_report must be boolean")
    frame = _frame(data)
    fixed = _names(conditional)
    protected = set(fixed)
    names = _names(features) if features is not None else [c for c in frame if c not in protected]
    report = screen_columns(frame, names, fixed)
    removed = set(report.loc[~report.selected, "feature"])
    keep = frame.columns[~frame.columns.isin(removed)]
    # Construct from Series to avoid copying all surviving blocks on pandas 2.
    result = pd.DataFrame({c: frame[c] for c in keep}, columns=keep, index=frame.index, copy=False)
    return (result, report) if return_report else result
