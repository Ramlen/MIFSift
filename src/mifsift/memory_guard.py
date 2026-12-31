"""Preflight large, known host buffers. Never downsample a manual method implicitly."""

from __future__ import annotations

import numpy as np

from . import resources


def guard(operation, estimate):
    budget = resources.memory_budget()
    if estimate > budget:
        raise MemoryError(
            f"MIFSift {operation} estimates {estimate:,} bytes of working memory, "
            f"above the current host memory budget of {budget:,} bytes. "
            "Reduce rows or feature width explicitly, increase available memory, "
            "or use chronological quick_select with a smaller max_rows where suitable. "
            "No automatic reduction was applied."
        )


def guard_table(operation, data, per_row):
    """Factorization and row vectors, without counting the resident input twice."""
    shape = getattr(data, "shape", None)
    if isinstance(shape, tuple) and len(shape) == 2 and isinstance(shape[0], (int, np.integer)):
        guard(operation, int(shape[0]) * per_row)


def _joint_width(d):
    """Inputs holds every converted host column for the joint critic, even on CUDA."""
    width = 0
    for name in d.features + d.given:
        if name in d.cats:
            width += 1  # compact category IDs
        elif d.frame[name].dtype != np.dtype(np.float64):
            width += 8  # float64 conversion, already-native doubles may share the input
    return width


def guard_methods(d, methods):
    """Estimate known simultaneous arrays for methods retaining a full feature block."""
    n, width = d.n, len(d.features)
    estimates = {}
    for method in methods:
        if method in ("minerva", "masked_mine"):
            estimates[method] = (16 + _joint_width(d)) * n
        elif method in ("permutation", "loco"):
            # _joint holds separate float32 columns during the final stack.
            estimates[method] = (16 + 8 * width) * n
        elif method == "extra_trees":
            rows = min(n, d.cfg.classic_max_rows or n)
            estimates[method] = (16 + 4 * width) * rows
        elif method in ("mrmr", "jmi", "cmim"):
            # Repeated greedy passes keep one uint8 vector per candidate.
            estimates[method] = (16 + width) * n
        elif method in ("xi", "cvm", "ks", "raw_ap", "raw_pr_auc", "raw_roc_auc"):
            # One full column plus order, groups and the cumulative traces.
            estimates[method] = 128 * n
    if estimates:
        method = max(estimates, key=estimates.get)
        guard(method, estimates[method])
