"""Chunked reductions. Keep large counts exact, including on Apple Silicon."""

from __future__ import annotations

import numpy as np

from .devices import map_rows, torch_module


def bucketize(values, cuts, row_size, plan):
    out = np.empty(len(values), np.uint8)

    def cut(device, part):
        accelerated = device.startswith("cuda") or (device == "mps" and values.dtype == np.float32)
        if accelerated:
            torch = torch_module()
            edges = torch.tensor(cuts, device=device)
        for start in range(part.start, part.stop, row_size):
            sl = slice(start, min(start + row_size, part.stop))
            if accelerated:
                chunk = torch.tensor(values[sl], device=device)
                code = torch.bucketize(chunk, edges, out_int32=True)
                out[sl] = (code + 1).to(torch.uint8).cpu().numpy()
            elif len(cuts) <= 16 and len(out[sl]) >= 4096:
                # Short quantile grids fit in a branch-free pass per cut.
                # Work on contiguous tiles, keeping only one boolean scratch
                # array, even for strided columns of wide NumPy inputs.
                chunk = np.ascontiguousarray(values[sl], dtype=np.result_type(values, cuts))
                result = out[sl]
                result.fill(1)
                scratch = np.empty(len(result), dtype=bool)
                for edge in cuts:
                    result += np.greater(chunk, edge, out=scratch)
            else:
                out[sl] = np.searchsorted(cuts, values[sl], side="left") + 1
            out[sl][~np.isfinite(values[sl])] = 0

    map_rows(plan, len(values), cut)
    return out


def reduce_bins(block, width, row_size, device, *, context=None, levels=1, weights=None):
    """For each column calculate sum(weights) by (x, context) in bounded GPU memory."""
    n = len(block[0])
    size = int(width * levels)
    if size * len(block) > 16_777_216:
        raise ValueError("Histogram too large. Reduce bins, max_strata or feature_batch_size")
    if isinstance(device, tuple):

        def partial(dev, sl):
            return reduce_bins(
                [x[sl] for x in block],
                width,
                row_size,
                dev,
                context=None if context is None else context[sl],
                levels=levels,
                weights=None if weights is None else weights[sl],
            )

        parts = map_rows(device, n, partial)
        result = parts[0]
        for other in parts[1:]:
            result += other
        return result
    if device == "cpu":
        out = np.empty((len(block), size), dtype=np.int64 if weights is None else float)
        for i, x in enumerate(block):
            out[i].fill(0)
            for first in range(0, n, row_size):
                sl = slice(first, first + row_size)
                index = x[sl].astype(np.int64)
                if context is not None:
                    index *= levels
                    index += context[sl]
                w = None if weights is None else weights[sl]
                out[i] += np.bincount(index, weights=w, minlength=size)
        return out
    torch = torch_module()
    # Limit int32 accumulators to one chunk. Weighted sums accumulate in float64 on host.
    dtype = torch.int32 if weights is None else torch.float32
    out = np.zeros((len(block), size), dtype=np.int64 if weights is None else float)
    for first in range(0, n, row_size):
        sl = slice(first, first + row_size)
        packed = np.stack([x[sl] for x in block])
        ids = torch.as_tensor(packed, device=device).long()
        if context is not None:
            ids = ids * levels + torch.as_tensor(context[sl], device=device).long()
        if weights is None:
            vals = torch.ones_like(ids, dtype=dtype)
        else:
            vals = torch.as_tensor(weights[sl].astype(np.float32), device=device).expand_as(ids)
        # Multiple histograms reduce atomic contention for common (x, y=0) cells.
        # The number of partial tables is bounded independently of row count.
        stripes = min(512, 2_097_152 // (size * len(block)), ids.shape[1] // 128)
        if stripes > 1:
            offset = torch.arange(ids.shape[1], device=device, dtype=torch.int32) % stripes
            ids = ids + (size * offset).long()
        else:
            stripes = 1
        acc = torch.zeros((len(block), stripes * size), device=device, dtype=dtype)
        acc.scatter_add_(1, ids, vals)
        if stripes > 1:
            acc = acc.view(len(block), stripes, size).sum(dim=1, dtype=dtype)
        out += acc.cpu().numpy()
    return out


def tables(block, target, classes, cfg, device, strata=None):
    """Return small dense counts with axes (feature, stratum, x, target)."""
    groups = 1 if strata is None else int(strata.max()) + 1
    width = max(int(col.max()) for col in block) + 1
    ctx = target if strata is None else strata.astype(np.int32) * classes + target
    a = reduce_bins(block, width, cfg.row_batch_size, device, context=ctx, levels=groups * classes)
    return a.reshape(len(block), width, groups, classes).transpose(0, 2, 1, 3)
