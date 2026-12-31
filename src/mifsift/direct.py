"""Direct binary ranking. No target encoding, fitting, CV or baseline adjustment."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype

from .devices import map_rows, torch_module
from .metrics import _curve, _rank_counts

DIRECT = ("raw_roc_auc", "raw_ap", "raw_pr_auc")


def _values(d, name, track_missing):
    s = d.frame[name]
    if isinstance(s.dtype, pd.CategoricalDtype) and s.cat.ordered:
        x = s.cat.codes.to_numpy(dtype=float)
        x[x < 0] = np.nan
    elif name not in d.cats or is_bool_dtype(s.dtype):
        x = d.ordered_numeric(name)
    else:
        return None, None
    missing = np.isnan(x)
    restore = None
    if missing.any():
        if missing.all():
            median = 0.0
        else:
            observed = x[~missing]
            i, j = (len(observed) - 1) // 2, len(observed) // 2
            observed.partition((i, j))
            a, b = observed[i], observed[j]
            median = a + (b - a) * 0.5 if np.signbit(a) == np.signbit(b) else (a + b) * 0.5
        if track_missing:
            # Direct ranks impute the median. Ordered filters place missing
            # first. Keep three counts so one sort can serve both conventions.
            events = int(d.y[missing].sum())
            restore = (np.count_nonzero(x < median), events, int(missing.sum()) - events)
        x = np.where(missing, median, x)
    return x, restore


def ordered_values(d, name):
    return _values(d, name, False)[0]


def grouped_scores(x, y):
    """Counts of positives and negatives, in ascending score order."""
    if not len(x):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if len(x) >= 4096 and x.dtype.kind in "biuf":
        head = x[:64]
        if (
            np.all(np.abs(head.astype(float)) < 2**31)
            and np.equal(head, head.astype(np.int32)).all()
        ):
            lo, hi = float(x.min()), float(x.max())
            if -(2**31) <= lo <= hi < 2**31 and hi - lo <= 4095:
                # Verify every value. A single fractional tail score requires
                # the ordinary sort, even on a nearly binary column.
                codes = x.astype(np.int32)
                if np.equal(x, codes).all():
                    codes -= int(lo)
                    sizes = np.bincount(codes)
                    pos = np.bincount(codes[y == 1], minlength=len(sizes))
                    used = sizes > 0
                    return pos[used], (sizes - pos)[used]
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


def _ordered(pos, neg, restore, methods):
    from .kolmogorov import grouped_statistics

    sizes = pos + neg
    if restore is not None:
        before, hit, other = restore
        i = np.searchsorted(np.cumsum(sizes), before, side="right")
        pos = np.r_[hit, pos]
        sizes = np.r_[hit + other, sizes]
        pos[i + 1] -= hit
        sizes[i + 1] -= hit + other
        if not sizes[i + 1]:
            pos = np.delete(pos, i + 1)
            sizes = np.delete(sizes, i + 1)
    hits = np.cumsum(pos)
    return grouped_statistics(hits, np.cumsum(sizes) - 1, sizes, hits[-1], methods)


def direct(d, requested, *, share_order=False):
    from .inference import direct_tests
    from .kolmogorov import _METRICS, ORDERED

    keys = [name[4:] for name in DIRECT if name in requested]
    plan = d.bin_device if isinstance(d.bin_device, tuple) else None
    out = {"raw_" + k: [] for k in keys}
    ordered = tuple(m for m in ORDERED if share_order and m in requested)
    out.update({m: [] for m in ordered})
    for c in d.features:
        x, restore = _values(d, c, share_order)
        if x is not None:
            pos, neg = partitioned_scores(x, d.y, plan) if plan else grouped_scores(x, d.y)
            results, high, low = bidirectional_scores(pos, neg, keys, d.cfg)
            if ordered:
                scores = _ordered(pos, neg, restore, ordered)
            if d.infer:
                tests = direct_tests(d, x, pos, neg, high, low, keys)
        for m in ordered:
            row = dict(
                feature=c,
                metric=_METRICS[m],
                conditioning="marginal",
                device="cpu",
                strata=1,
                n_scored=d.n,
            )
            if x is None:
                row.update(unavailable="unordered_category", score=np.nan)
            else:
                row.update(score=min(1.0, scores[m]))
            out[m].append(row)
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
