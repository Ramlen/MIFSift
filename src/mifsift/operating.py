"""Rare-event operating points. Keep exploratory envelopes separate from frozen decisions."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import average_precision_score

from .history import _NAT, time_ns


def _aligned(*vectors):
    indices = [s.index for s in vectors if isinstance(s, (pd.Series, pd.DataFrame))]
    if any(not idx.equals(indices[0]) for idx in indices[1:]):
        raise ValueError("Misaligned input indices")


def _scores(s, n=None):
    v = np.asarray(s, float)
    if v.ndim != 1 or not np.isfinite(v).all() or (n is not None and len(v) != n):
        raise ValueError("Require one finite score per observation")
    return v


def _inputs(y, s):
    if isinstance(y, pd.Series) and isinstance(s, pd.Series) and not y.index.equals(s.index):
        raise ValueError("Misaligned scores")
    y = np.asarray(y)
    if y.ndim != 1 or not len(y) or not np.isin(y, [0, 1]).all():
        raise ValueError("Binary labels required")
    return y.astype(int), _scores(s, len(y))


def _envelope(y, s, levels):
    order = np.argsort(-s, kind="stable")
    last = np.r_[np.flatnonzero(np.diff(s[order]) != 0), len(s) - 1]
    pos = np.r_[0, np.cumsum(y[order])[last]]
    neg = np.r_[0, last + 1] - pos
    thresholds = np.r_[np.inf, s[order][last]]
    for f in levels:
        if not np.isfinite(f) or not 0 <= f <= 1:
            raise ValueError("Invalid FPR limit")
        idx = np.searchsorted(neg / neg[-1], f, side="right") - 1
        yield float(thresholds[idx]), int(pos[idx]), int(neg[idx])


def low_fpr(y, score, *, blocks=None, grid=(0.0001, 0.001, 0.01), target_prior=None):
    """Achievable same-block TPR at bounded FPR. Ties are kept intact."""
    _aligned(y, score, blocks)
    y, s = _inputs(y, score)
    if target_prior is not None and not 0 < target_prior < 1:
        raise ValueError("target_prior must lie in (0,1)")
    if blocks is None:
        blocks = np.zeros(len(y), int)
    if np.shape(blocks) != y.shape or np.any(pd.isna(blocks)):
        raise ValueError("Provide complete block assignments")
    grid = tuple(grid)
    if not grid or not all(0 <= f <= 1 for f in grid):
        raise ValueError("Invalid FPR grid")
    rows = []
    for block, ix in pd.Series(np.arange(len(y))).groupby(np.asarray(blocks), sort=False):
        a, b = y[ix.values], s[ix.values]
        n = len(a)
        m = int(a.sum())
        ap = common = np.nan
        if 0 < m < n:
            ap = average_precision_score(a, b)
            if target_prior is not None:
                weights = np.where(a, target_prior / m, (1 - target_prior) / (n - m))
                common = average_precision_score(a, b, sample_weight=weights)
            points = _envelope(a, b, grid)
        else:
            points = [(np.nan, np.nan, np.nan)] * len(grid)
        for f, (cut, tp, fp) in zip(grid, points):
            rows.append(
                dict(
                    block=block,
                    rows=n,
                    positives=m,
                    prevalence=m / n,
                    ap=ap,
                    target_prior=target_prior,
                    common_ap=common,
                    limit=f,
                    threshold=cut,
                    fpr=fp / (n - m) if n != m else np.nan,
                    tpr=tp / m if m else np.nan,
                    kind="diagnostic",
                )
            )
    return pd.DataFrame(rows)


def calibrate_cutoff(negative_scores, limit, *, available_at=None, cutoff=None):
    """Freeze a threshold on independent negatives with outcomes known before cutoff."""
    _aligned(negative_scores, available_at)
    s = _scores(negative_scores)
    if (available_at is None) != (cutoff is None):
        raise ValueError("Supply both cutoff and negative availability")
    if available_at is not None:
        r, zone = time_ns(available_at, allow_nat=True, return_aware=True)
        end, tz = time_ns([cutoff], return_aware=True)
        if len(r) != len(s) or zone != tz:
            raise ValueError("Check negative calibration time alignment")
        s = s[(r != _NAT) & (r < end[0])]
    if not len(s):
        raise ValueError("No mature calibration negatives")
    if not 0 <= limit <= 1:
        raise ValueError("Invalid FPR limit")
    # Use the smallest feasible floating point threshold ABOVE the first excluded tie.
    k = int(np.searchsorted(np.arange(len(s) + 1) / len(s), limit, side="right") - 1)
    if k == len(s):
        return -np.inf
    return float(np.nextafter(np.partition(s, len(s) - k - 1)[len(s) - k - 1], np.inf))


def _cp(k, n, delta):
    if not n:
        return np.nan, np.nan
    return (
        beta.ppf(delta / 2, k, n - k + 1) if k else 0.0,
        beta.ppf(1 - delta / 2, k + 1, n - k) if k < n else 1.0,
    )


def audit_cutoff(
    y,
    score,
    threshold,
    *,
    reference_score=None,
    reference_threshold=None,
    independent=False,
    confidence_level=0.95,
):
    """Evaluate frozen thresholds on a disjoint mature future audit. Intervals require iid units."""
    if not isinstance(independent, (bool, np.bool_)):
        raise ValueError("independent requires a boolean assertion")
    _aligned(y, score, reference_score)
    a, b = _inputs(y, score)
    if not 0 < confidence_level < 1 or np.isnan(threshold):
        raise ValueError("Invalid confidence level or threshold")
    if (reference_score is None) != (reference_threshold is None):
        raise ValueError("Supply both reference scores and their frozen threshold")
    n = int((a == 0).sum())
    m = len(a) - n
    called = b >= threshold
    tp = int(called[a == 1].sum())
    fp = int(called[a == 0].sum())
    delta = 1 - confidence_level
    lo, hi = _cp(fp, n, delta) if independent else (np.nan, np.nan)
    rlo, rhi = _cp(tp, m, delta) if independent else (np.nan, np.nan)
    gain = low = h = prior_fpr = prior_recall = np.nan
    if reference_score is not None:
        if np.isnan(reference_threshold):
            raise ValueError("Invalid reference threshold")
        base = _scores(reference_score, len(a)) >= reference_threshold
        prior_fpr = base[a == 0].mean() if n else np.nan
        if m:
            prior_recall = base[a == 1].mean()
            gain = tp / m - prior_recall
            if independent:
                error = np.sqrt(2 * np.log(2 / delta) / m)
                low, h = max(-1, gain - error), min(1, gain + error)
    return pd.DataFrame(
        [
            dict(
                threshold=threshold,
                positives=m,
                negatives=n,
                tp=tp,
                fp=fp,
                fpr=fp / n if n else np.nan,
                recall=tp / m if m else np.nan,
                fpr_low=lo,
                fpr_high=hi,
                recall_low=rlo,
                recall_high=rhi,
                reference_fpr=prior_fpr,
                reference_recall=prior_recall,
                paired_gain=gain,
                gain_low=low,
                gain_high=h,
                confidence_level=confidence_level if independent else np.nan,
            )
        ]
    )
