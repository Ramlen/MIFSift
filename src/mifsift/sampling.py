"""Small positional gathers, including bounded reads of immutable mapped inputs."""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from .memory_guard import guard

_READ_BYTES = 8 << 20


def _mapped_file(address, info):
    """Check the mapping against the current path before reopening it."""
    if sys.platform.startswith("linux"):
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as f:
            for line in f:
                span, _, _, dev, ino, *_ = line.split()
                left, right = span.split("-")
                if int(left, 16) <= address < int(right, 16):
                    major, minor = dev.split(":")
                    return (
                        int(ino) == info.st_ino
                        and os.makedev(int(major, 16), int(minor, 16)) == info.st_dev
                    )
    elif sys.platform == "darwin":
        # A file-backed mmap keeps its own duplicate open on macOS. Reject a
        # replaced pathname whose inode is no longer open in this process.
        for fd in os.listdir("/dev/fd"):
            try:
                if fd.isdecimal() and os.path.samestat(os.fstat(int(fd)), info):
                    return True
            except OSError:
                continue
    return False


def readonly_map(array):
    """Return (path, byte offset of element zero) for a read-only mapped ndarray view.

    Callers must keep the underlying file immutable throughout the operation.
    Private, writable, detached, anonymous and unverified maps use normal indexing.
    """
    if not isinstance(array, np.ndarray) or not array.size or array.dtype.hasobject:
        return None
    root = array
    while isinstance(root.base, np.ndarray):
        root = root.base
    if not isinstance(root, np.memmap) or root.mode != "r" or not root.filename:
        return None
    try:
        path = os.fspath(root.filename)
        info = os.stat(path)
        address = root.ctypes.data
        if info.st_size != root._mmap.size() or not _mapped_file(address, info):
            return None
        offset = root.offset + array.ctypes.data - address
        if 0 <= offset <= info.st_size - array.itemsize:
            return path, int(offset)
    except (AttributeError, TypeError, OSError, ValueError, OverflowError):
        pass
    return None


def _mapped_columns(path, stride, columns, rows):
    """Coalesce interleaved columns and read each sorted interval only once."""
    offset = columns[0][0]
    width = max(pos + dtype.itemsize for pos, _, dtype in columns) - offset
    size = max(1, _READ_BYTES // stride)
    out = {name: np.empty(len(rows), dtype=dtype) for _, name, dtype in columns}
    buffer = bytearray(size * stride)
    with open(path, "rb", buffering=0) as f:
        if sys.platform == "darwin":
            import fcntl

            try:
                fcntl.fcntl(f, fcntl.F_NOCACHE, 1)
            except (AttributeError, OSError):
                pass
        i = 0
        while i < len(rows):
            start = int(rows[i])
            j = int(rows.searchsorted(start + size))
            count = int(rows[j - 1]) - start + 1
            nbytes = (count - 1) * stride + width
            f.seek(offset + start * stride)
            if f.readinto(memoryview(buffer)[:nbytes]) != nbytes:
                raise OSError("Short read from the mapped input")
            indices = rows[i:j] - start
            for pos, name, dtype in columns:
                block = np.ndarray(
                    (count,), dtype=dtype, buffer=buffer, offset=pos - offset, strides=(stride,)
                )
                out[name][i:j] = block[indices]
            i = j
    return out


def _eligible(rows, n):
    return (
        rows.ndim == 1
        and rows.dtype.kind in "iu"
        and len(rows)
        and rows[0] >= 0
        and rows[-1] < n
        and np.all(rows[1:] >= rows[:-1])
    )


def _source(a):
    if a.itemsize <= a.strides[0] <= _READ_BYTES and len(a) * a.strides[0] >= _READ_BYTES:
        return readonly_map(a)
    return None


def take_vector(array, rows):
    """Gather a 1-D array without NumPy take's possible full contiguous copy."""
    a = np.asarray(array)
    rows = np.asarray(rows)
    if a.ndim == 1 and _eligible(rows, len(a)):
        file = _source(a)
        if file is not None:
            path, pos = file
            return _mapped_columns(path, a.strides[0], [(pos, 0, a.dtype)], rows)[0]
    return a[rows]


def take_rows(frame, rows, columns):
    """Select only requested cells. Preserve pandas dtypes and positional row identity."""
    rows = np.asarray(rows)
    index = frame.index
    ordered = _eligible(rows, len(index))
    if ordered and rows[-1] - rows[0] == len(rows) - 1 and np.all(rows[1:] > rows[:-1]):
        span = slice(int(rows[0]), int(rows[-1]) + 1)
        return pd.DataFrame(
            {name: frame[name].iloc[span] for name in columns}, index=index[span], copy=False
        )
    if isinstance(index, pd.RangeIndex) and rows.dtype.kind in "iu" and not np.any(rows < 0):
        idx = pd.Index(
            index.start + index.step * rows.astype(np.int64, copy=False), name=index.name
        )
    else:
        idx = index.take(rows)
    if len(rows) * len(columns) >= 1_000_000:
        width = sum(getattr(frame[name].dtype, "itemsize", 1) or 1 for name in columns)
        guard("row gather", len(rows) * int(width))
    output = {}
    files = {}
    for name in columns:
        s = frame[name]
        if not isinstance(s.dtype, np.dtype):
            output[name] = s.array.take(rows)
            continue
        a = s.to_numpy(copy=False)
        file = _source(a) if ordered else None
        if file is None:
            output[name] = pd.Series(a[rows], index=idx, dtype=s.dtype, copy=False)
        else:
            path, pos = file
            files.setdefault((path, a.strides[0]), []).append((pos, name, a.dtype))
    for (path, stride), views in files.items():
        batch = []
        for view in sorted(views, key=lambda v: v[0]):
            if batch and view[0] + view[2].itemsize > batch[0][0] + stride:
                output.update(_mapped_columns(path, stride, batch, rows))
                batch = []
            batch.append(view)
        output.update(_mapped_columns(path, stride, batch, rows))
    return pd.DataFrame(output, columns=columns, index=idx, copy=False)
