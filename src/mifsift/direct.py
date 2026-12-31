"""Direct binary ranking. No target encoding, fitting, CV or baseline adjustment."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype

from .devices import map_rows, torch_module
from .metrics import _curve, _rank_counts

DIRECT = ("raw_roc_auc", "raw_ap", "raw_pr_auc")


def ordered_values(d, name):
    s = d.frame[name]
    if isinstance(s.dtype, pd.CategoricalDtype) and s.cat.ordered:
        x = s.cat.codes.to_numpy(dtype=float)
        x[x < 0] = np.nan
    elif name not in d.cats or is_bool_dtype(s.dtype):
        x = d.numerical(name)
    else:
        return None
    if np.isnan(x).any():
        x = np.where(np.isnan(x), 0.0 if np.isnan(x).all() else np.nanmedian(x), x)
    return x


def grouped_scores(x, y):
    """Counts of positives and negatives, in ascending score order."""
    if not len(x):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    hits, ends = _rank_counts(y, x)
    pos = np.diff(hits, prepend=0)
    total = np.diff(ends, prepend=-1)
    return pos[::-1], (total - pos)[::-1]


def _torch_grouped(x, y, device):
    """Sort in float64. Counts and cumulative events stay in exact integer arithmetic."""
    if not len(x):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    torch = torch_module()
    values, order = torch.sort(torch.tensor(x, device=device))
    _, counts = torch.unique_consecutive(values, return_counts=True)
    positives = torch.tensor(y, device=device)[order].cumsum(0, dtype=torch.int64)
    cumulative = positives[counts.cumsum(0) - 1]
    pos = torch.diff(cumulative, prepend=cumulative.new_zeros(1))
    return pos.cpu().numpy(), (counts - pos).cpu().numpy()


def partitioned_scores(x, y, plan):
    """Order disjoint value ranges in parallel. Split points affect load only.

    All rows tied at an edge move together, so concatenation is the exact global
    group order, even when the tail contains levels absent from the sample.
    """
    if len(plan) == 1:
        return _torch_grouped(x, y, plan[0])
    sample = x[np.linspace(0, len(x) - 1, min(len(x), 65_536), dtype=int)]
    q = np.arange(1, len(plan)) / len(plan)
    edges = np.unique(np.quantile(sample, q, method="inverted_cdf"))
    group = np.searchsorted(edges, x, side="left").astype(np.min_scalar_type(len(edges)))

    def worker(device, sl):
        # A single range belongs to one worker, including all its equal values.
        rows = group == sl.start
        return _torch_grouped(x[rows], y[rows], device)

    parts = map_rows(plan, len(edges) + 1, worker)
    return tuple(np.concatenate(arrays) for arrays in zip(*parts))


def both_directions(pos, neg, cfg):
    sizes = pos + neg
    keep = sizes > 0
    sizes, pos = sizes[keep], pos[keep]
    return (
        _curve(np.cumsum(pos[::-1]), np.cumsum(sizes[::-1]) - 1, cfg),
        _curve(np.cumsum(pos), np.cumsum(sizes) - 1, cfg),
    )


def null_means(sizes, positives):
    """Exact mean of a fixed direction under random assignment with fixed prevalence."""
    n = sizes.sum()
    other = (positives - 1) / (n - 1)
    ap = other + (1.0 - other) * np.sum(sizes / np.cumsum(sizes)) / n
    before = other + (1.0 - other) * sizes[0] / n
    return {"roc_auc": 0.5, "ap": ap, "pr_auc": (ap + before) * 0.5}


def bidirectional_scores(pos, neg, keys, cfg):
    """Score and direction diagnostics common to exact ranks and ordered histograms."""
    high, low = both_directions(pos, neg, cfg)
    if tuple(keys) == ("roc_auc",):
        ref_high = ref_low = {"roc_auc": 0.5}
    else:
        sizes = pos + neg
        ref_high = null_means(sizes[::-1], pos.sum())
        ref_low = null_means(sizes, pos.sum())
    rows = {}
    for k in keys:
        up, down = high[k], low[k]
        tie = abs(up - down) <= 1e-14
        rows[k] = dict(
            score=max(up, down),
            score_up=up,
            score_down=down,
            direction="tie" if tie else "higher" if up > down else "lower",
            null_score=ref_high[k] if up >= down else ref_low[k],
        )
    return rows, high, low


def direct(d, requested):
    from .inference import direct_tests

    keys = [name[4:] for name in DIRECT if name in requested]
    plan = d.bin_device if isinstance(d.bin_device, tuple) else None
    out = {"raw_" + k: [] for k in keys}
    for c in d.features:
        x = ordered_values(d, c)
        if x is not None:
            pos, neg = partitioned_scores(x, d.y, plan) if plan else grouped_scores(x, d.y)
            results, high, low = bidirectional_scores(pos, neg, keys, d.cfg)
            if d.infer:
                tests = direct_tests(d, x, pos, neg, high, low, keys)
        for k in keys:
            row = dict(
                feature=c,
                metric="raw_" + k,
                conditioning="marginal",
                device=plan if plan and x is not None else "cpu",
                n_scored=d.n if x is not None else 0,
            )
            if x is None:
                row.update(
                    score=np.nan,
                    score_up=np.nan,
                    score_down=np.nan,
                    direction=None,
                    null_score=np.nan,
                    unavailable="unordered_category",
                )
            else:
                row.update(results[k])
                if d.infer:
                    row.update(tests[k])
            out["raw_" + k].append(row)
    return out
