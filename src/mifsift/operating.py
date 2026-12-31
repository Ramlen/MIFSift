"""Rare-event operating points. Keep exploratory envelopes separate from frozen decisions."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta, binom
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


def _mature(n, available_at, cutoff):
    if (available_at is None) != (cutoff is None):
        raise ValueError("Supply both cutoff and label availability")
    if available_at is None:
        return slice(None)
    r, zone = time_ns(available_at, allow_nat=True, return_aware=True)
    end, tz = time_ns([cutoff], return_aware=True)
    if len(r) != n or (zone is not None and zone != tz):
        raise ValueError("Check label availability alignment and timezones")
    return (r != _NAT) & (r < end[0])


def _rate(value, name, *, endpoints=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} requires a numeric scalar")
    if not (0 <= value <= 1 if endpoints else 0 < value < 1):
        raise ValueError(f"Invalid {name}")
    return float(value)


def _admissible(k, n, limit, confidence):
    if confidence >= 0.5:
        return binom.cdf(k, n, limit) <= 1 - confidence
    return binom.sf(k, n, limit) >= confidence


def _minimum_negatives(limit, confidence):
    if confidence is None or limit == 1:
        return 1
    if limit == 0:
        return np.inf
    # The first feasible rule sits above the sample maximum, k=0.
    with np.errstate(over="ignore"):
        n = np.log1p(-confidence) / np.log1p(-limit)
    if n > 2**53:
        return np.ceil(n)
    # Check the integer near the crossing directly. Rounding the logarithms
    # alone can turn an exact equality into an extra required observation.
    nearest = max(1, round(n))
    if nearest > 1 and _admissible(0, nearest - 1, limit, confidence):
        return nearest - 1
    return nearest if _admissible(0, nearest, limit, confidence) else nearest + 1


def _allowed(n, limit, confidence):
    # Reproduce searchsorted(arange(n+1)/n, limit, 'right')-1 without O(n) space.
    k = int(n * limit)
    k += int(k < n and (k + 1) / n <= limit) - int(k / n > limit)
    if confidence is None or limit == 1:
        return k
    # Maximal feasible count, also capped by the empirical budget. Searching the
    # integer CDF explicitly handles equality at a jump of the binomial CDF.
    lo, hi = -1, k + 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if _admissible(mid, n, limit, confidence):
            lo = mid
        else:
            hi = mid
    return lo


def calibrate_cutoff(
    negative_scores,
    limit,
    *,
    available_at=None,
    cutoff=None,
    confidence_level=None,
    return_report=False,
):
    """Freeze a threshold on independent negatives with outcomes known before cutoff.

    By default enforce the empirical FPR cap. Supplying confidence_level also
    bounds the risk of exceeding the population cap for a fixed score on iid
    negatives from an unchanged distribution. Use return_report for a one-row
    diagnostic, including insufficient calibration support (no threshold).
    """
    _aligned(negative_scores, available_at)
    if not isinstance(return_report, (bool, np.bool_)):
        raise ValueError("return_report requires a boolean")
    limit = _rate(limit, "FPR limit", endpoints=True)
    if confidence_level is not None:
        confidence_level = _rate(confidence_level, "confidence_level")
    s = _scores(negative_scores)
    size = len(s)
    s = s[_mature(size, available_at, cutoff)]
    n = len(s)
    k = _allowed(n, limit, confidence_level) if n else -1
    threshold = np.nan
    if k < 0:
        if not return_report:
            if confidence_level is None:
                raise ValueError("No mature calibration negatives")
            if limit == 0:
                raise ValueError("No finite calibration size supports a zero population FPR limit")
            minimum = _minimum_negatives(limit, confidence_level)
            raise ValueError(f"Insufficient mature negatives: got {n}, require at least {minimum}")
    elif k == n:
        threshold = -np.inf
    else:
        # Keep the entire boundary tie below the first feasible float64 threshold.
        boundary = np.partition(s, n - k - 1)[n - k - 1]
        with np.errstate(over="ignore"):
            threshold = float(np.nextafter(boundary, np.inf))
    if not return_report:
        return threshold
    fp = int(np.count_nonzero(s >= threshold)) if k >= 0 else np.nan
    risk = np.nan
    if k >= 0 and confidence_level is not None:
        # Use the predetermined k, never the realized number of tied exceedances.
        risk = 0.0 if limit == 1 else float(binom.cdf(k, n, limit))
    return pd.DataFrame(
        [
            dict(
                status="ok" if k >= 0 else "insufficient",
                threshold=threshold,
                limit=limit,
                negatives=n,
                excluded=size - n,
                minimum_negatives=_minimum_negatives(limit, confidence_level),
                allowed_fp=k if k >= 0 else np.nan,
                fp=fp,
                calibration_fpr=fp / n if n else np.nan,
                confidence_level=confidence_level if confidence_level is not None else np.nan,
                violation_bound=risk,
            )
        ]
    )


def _cp(k, n, delta):
    lo = np.where(k == 0, 0.0, beta.ppf(delta / 2, k, n - k + 1))
    hi = np.where(k == n, 1.0, beta.isf(delta / 2, k + 1, n - k))
    return np.where(n, lo, np.nan), np.where(n, hi, np.nan)


def _rates(count, total):
    return np.divide(count, total, out=np.full(len(total), np.nan), where=total > 0)


def audit_cutoff(
    y,
    score,
    threshold,
    *,
    reference_score=None,
    reference_threshold=None,
    independent=False,
    confidence_level=0.95,
    blocks=None,
    limit=None,
    available_at=None,
    cutoff=None,
):
    """Evaluate one frozen threshold on disjoint future blocks, never refitting it.

    Only outcomes strictly available before cutoff contribute. With limit, flag
    empirical overshoots. With independent=True, also report pointwise intervals
    and one-sided tests against limit, Bonferroni-adjusted across the declared
    blocks. This assumes iid units within each block and prespecified comparisons.
    """
    if not isinstance(independent, (bool, np.bool_)):
        raise ValueError("independent requires a boolean assertion")
    _aligned(y, score, reference_score, blocks, available_at)
    confidence_level = _rate(confidence_level, "confidence_level")
    if limit is not None:
        limit = _rate(limit, "FPR limit", endpoints=True)
    if (reference_score is None) != (reference_threshold is None):
        raise ValueError("Supply both reference scores and their frozen threshold")
    for value in (threshold, reference_threshold):
        if value is not None and (
            not np.isscalar(value)
            or not isinstance(value, (int, float, np.floating, np.integer))
            or np.isnan(value)
        ):
            raise ValueError("Invalid threshold")
    if threshold is None:
        raise ValueError("Invalid threshold")
    labels = np.asarray(y)
    if labels.ndim != 1 or not len(labels):
        raise ValueError("Binary labels required")
    size = len(labels)
    mature = _mature(size, available_at, cutoff)
    labels = labels[mature]
    if pd.isna(labels).any() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Binary labels required for all mature observations")
    positive = labels.astype(bool)
    called = _scores(score, size)[mature] >= threshold
    if blocks is None:
        names = np.array([0])
        group = None
        rows = np.array([size])
    else:
        if np.shape(blocks) != (size,) or np.any(pd.isna(blocks)):
            raise ValueError("Provide complete block assignments")
        ids, names = pd.factorize(np.asarray(blocks), sort=False)
        rows = np.bincount(ids)
        group = ids[mature]

    def count(mask):
        if group is None:
            return np.array([np.count_nonzero(mask)])
        return np.bincount(group[mask], minlength=len(rows))

    m, n = count(positive), count(~positive)
    tp, fp = count(called & positive), count(called & ~positive)
    delta = 1 - confidence_level
    fpr, recall = _rates(fp, n), _rates(tp, m)
    lo, hi = _cp(fp, n, delta) if independent else (np.nan, np.nan)
    rlo, rhi = _cp(tp, m, delta) if independent else (np.nan, np.nan)
    gain = low = high = prior_fpr = prior_recall = np.nan
    if reference_score is not None:
        base = _scores(reference_score, size)[mature] >= reference_threshold
        prior_fpr = _rates(count(base & ~positive), n)
        prior_recall = _rates(count(base & positive), m)
        gain = recall - prior_recall
        if independent:
            error = np.sqrt(_rates(2 * np.log(2 / delta), m))
            low, high = np.maximum(-1, gain - error), np.minimum(1, gain + error)
    result = pd.DataFrame(
        dict(
            threshold=threshold,
            positives=m,
            negatives=n,
            tp=tp,
            fp=fp,
            fpr=fpr,
            recall=recall,
            fpr_low=lo,
            fpr_high=hi,
            recall_low=rlo,
            recall_high=rhi,
            reference_fpr=prior_fpr,
            reference_recall=prior_recall,
            paired_gain=gain,
            gain_low=low,
            gain_high=high,
            confidence_level=confidence_level if independent else np.nan,
        )
    )
    if blocks is not None or available_at is not None or limit is not None:
        result.insert(0, "block", names)
        result["rows"] = rows
        result["excluded"] = rows - n - m
    if limit is not None:
        result["limit"] = limit
        result["over_limit"] = pd.array(fpr > limit, dtype="boolean")
        result.loc[n == 0, "over_limit"] = pd.NA
        p = (
            np.where(n, binom.sf(fp - 1, n, limit), np.nan)
            if independent
            else np.full(len(rows), np.nan)
        )
        result["p_value"] = p
        result["p_adjusted"] = np.minimum(1.0, p * len(rows))
        result["alarm"] = pd.array(result.p_adjusted <= delta, dtype="boolean")
        result.loc[np.isnan(p), "alarm"] = pd.NA
    return result
