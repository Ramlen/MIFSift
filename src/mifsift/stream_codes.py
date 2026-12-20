"""Column-oriented reductions for already encoded uint8 features and binary labels."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np

from .backend import reduce_bins


class Column:
    """Reuse one read buffer per column without touching the caller's mmap pages."""

    def __init__(self, values):
        from .sampling import readonly_map

        self.values = values
        self.file = readonly_map(values) if values.flags.c_contiguous else None
        self.buffer = None

    def __enter__(self):
        if self.file is not None:
            name, _ = self.file
            self.handle = open(name, "rb", buffering=0)
            if sys.platform == "darwin":
                import fcntl

                try:
                    fcntl.fcntl(self.handle, fcntl.F_NOCACHE, 1)
                except (AttributeError, OSError):
                    pass
        return self

    def __exit__(self, *exc):
        if self.file is not None:
            self.handle.close()
            self.buffer = None

    def read(self, start, end):
        if self.file is None:
            return self.values[start:end]
        n = end - start
        if self.buffer is None or len(self.buffer) < n:
            self.buffer = np.empty(n, self.values.dtype)
        block = self.buffer[:n]
        position = self.file[1] + start * self.values.itemsize
        if self.handle.tell() != position:
            self.handle.seek(position)
        if self.handle.readinto(block) != block.nbytes:
            raise OSError("Short read from the mapped input")
        return block


def _target(y, n, batch):
    count = 0
    for i in range(0, n, batch):
        values = y.read(i, min(i + batch, n))
        if values.min() < 0 or values.max() > 1:
            return None
        count += np.count_nonzero(values)
    return count


def binary_counts(frame, names, target, positive_label, batch, cpu, budget, plan):
    """Fast path for contiguous columns. Avoid rereading the common class mask.

    A rare label needs only positions relative to each tile. For a dense target
    form combined (feature, label) keys a block at a time instead.
    """
    n = len(frame)
    values = target.to_numpy(copy=False) if hasattr(target, "to_numpy") else np.asarray(target)
    if values.dtype.kind not in "biu" or any(frame[c].dtype != np.dtype("uint8") for c in names):
        return None
    if any(not frame[c].to_numpy(copy=False).flags.c_contiguous for c in names):
        # Interleaved columns should be visited once in row batches.
        return None
    if len(names) * 256 * 2 * 24 > budget:
        raise MemoryError("Stream histograms exceed memory budget. Reduce candidates.")
    tile = min(n, 1 << 21, max(1, budget // 64))
    with Column(values) as y:
        ones = _target(y, n, tile)
    if ones is None:
        return None
    if ones == 0 or ones == n:
        raise ValueError("Expected at least two target classes")
    if positive_label is not None and positive_label not in (0, 1):
        raise ValueError("positive_label must be a known binary label")
    minority = int(ones <= n // 2)
    sparse = min(ones, n - ones)
    # Reuse rare positions only if small compared to the available working set.
    indices = None
    if plan == "cpu" and sparse <= min(n // 8, budget // 32):
        indices = []
        with Column(values) as y:
            for i in range(0, n, tile):
                block = y.read(i, min(i + tile, n))
                indices.append(np.flatnonzero(block == minority).astype(np.int32))
    per_worker = tile * (2 if indices is not None else 2 + values.itemsize) + 24 * batch
    workers = min(cpu, len(names), 8, max(1, budget // per_worker))
    if n < 32768:
        workers = 1
    if isinstance(plan, tuple):
        workers = min(len(names), len(plan))

    columns = [Column(frame[key].to_numpy(copy=False)) for key in names]
    result = np.zeros((len(names), 1, 256, 2), dtype=np.int64)

    def count(j, y, device):
        table = result[j, 0]
        with columns[j] as column:
            for k, start in enumerate(range(0, n, tile)):
                stop = min(start + tile, n)
                x = column.read(start, stop)
                if indices is not None:
                    for i in range(0, len(x), batch):
                        table[:, 1 - minority] += np.bincount(x[i : i + batch], minlength=256)
                    rare = indices[k]
                    for i in range(0, len(rare), batch):
                        table[:, minority] += np.bincount(x[rare[i : i + batch]], minlength=256)
                else:
                    yy = y.read(start, stop)
                    if yy.dtype == np.dtype("uint64") or (
                        not yy.flags.writeable and device != "cpu"
                    ):
                        yy = yy.astype(np.int32)
                    counts = reduce_bins([x], 256, batch, device, context=yy, levels=2)
                    table += counts.reshape(256, 2)
        if indices is not None:
            table[:, 1 - minority] -= table[:, minority]

    def run(worker):
        device = plan[worker] if isinstance(plan, tuple) else "cpu"
        with Column(values) if indices is None else nullcontext() as y:
            for j in range(worker, len(names), workers):
                count(j, y, device)

    if workers == 1:
        run(0)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(run, range(workers)))
    labels = np.arange(2, dtype=values.dtype)
    return (result, labels) if positive_label != 0 else (result[..., ::-1], labels[::-1])
