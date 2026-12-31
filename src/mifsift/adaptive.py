"""Recalibrate on a prespecified schedule using strictly past mature negatives."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .history import _NAT, _check_zone, time_ns
from .operating import _aligned, _minimum_negatives, _rate, _scores, calibrate_cutoff


def _positive_integer(value, name):
    if (
        isinstance(value, (bool, np.bool_, np.timedelta64))
        or not isinstance(value, (int, np.integer))
        or value <= 0
    ):
        raise ValueError(f"{name} requires a positive integer")
    return int(value)


def _window(window):
    if window is None:
        return None, None
    if isinstance(window, (str, pd.Timedelta)):
        try:
            duration = pd.Timedelta(window).value
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("Invalid window duration") from exc
        if duration <= 0:
            raise ValueError("A window duration must be positive")
        return None, duration
    return _positive_integer(window, "window"), None


def _recent(clock, release, cutoff, size, duration):
    """Positions among event-ordered negatives. Include boundary ties in full."""
    end = int(np.searchsorted(clock, cutoff))
    if duration is not None:
        left = max(_NAT + 1, int(cutoff) - duration)
        start = int(np.searchsorted(clock, left))
    elif size is None:
        start = 0
    else:
        # Late labels may create holes. Grow only until we have enough mature
        # negatives, then include every mature event at the boundary instant.
        span = size
        while True:
            start = max(0, end - span)
            ready = np.flatnonzero(release[start:end] < cutoff)
            if len(ready) >= size:
                start = int(np.searchsorted(clock, clock[start + ready[-size]]))
                break
            if not start:
                break
            span *= 2
    return start + np.flatnonzero(release[start:end] < cutoff)


def _audit(labels, score, threshold, limit):
    pos, neg = labels == 1, labels == 0
    m, n = int(pos.sum()), int(neg.sum())
    fp = tp = fpr = recall = np.nan
    if not np.isnan(threshold):
        called = score >= threshold
        fp = int(np.count_nonzero(called & neg))
        tp = int(np.count_nonzero(called & pos))
        fpr = fp / n if n else np.nan
        recall = tp / m if m else np.nan
    return dict(
        rows=len(labels),
        excluded=len(labels) - m - n,
        positives=m,
        negatives=n,
        tp=tp,
        fp=fp,
        fpr=fpr,
        recall=recall,
        over_limit=fpr > limit if np.isfinite(fpr) else pd.NA,
    )


def adaptive_cutoff(
    y,
    score,
    limit,
    *,
    time,
    available_at,
    cutoffs,
    window=10_000,
    min_negatives=1,
    confidence_level=0.95,
    on_insufficient="skip",
    initial_threshold=None,
    audit_at=None,
):
    """Return one threshold per strictly increasing decision time in cutoffs.

    Supply out-of-training scores from the same frozen model. At each cutoff
    both event and label times must be strictly earlier. Missing release times
    never qualify. An integer window takes the last N eligible negatives by
    event time including all boundary ties. A duration is backward from the
    cutoff, None uses all history. By default insufficient support returns a
    missing threshold. With 'hold', carry the last usable threshold, optionally
    seeded by initial_threshold. Inspect status before applying a decision.

    For live use pass cutoffs=[now]. For replay, audit_at adds descriptive FPR
    and recall for each [cutoff, next) interval, ending the last at audit_at.
    Outcomes released at or after audit_at do not enter these metrics. Any
    calibration confidence is per update and requires stationary iid negatives.
    It does not cover drift, the whole sequence, or the realized audit FPR.
    """
    _aligned(y, score, time, available_at)
    limit = _rate(limit, "FPR limit", endpoints=True)
    if confidence_level is not None:
        confidence_level = _rate(confidence_level, "confidence_level")
    minimum = max(
        _positive_integer(min_negatives, "min_negatives"),
        _minimum_negatives(limit, confidence_level),
    )
    size, duration = _window(window)
    if not isinstance(on_insufficient, str) or on_insufficient not in ("skip", "hold"):
        raise ValueError("on_insufficient must be 'skip' or 'hold'")
    previous = np.nan
    if initial_threshold is not None:
        if (
            on_insufficient != "hold"
            or isinstance(initial_threshold, (bool, np.bool_))
            or not isinstance(initial_threshold, (int, np.integer, float, np.floating))
            or np.isnan(initial_threshold)
        ):
            raise ValueError("A numeric initial_threshold requires on_insufficient='hold'")
        previous = float(initial_threshold)

    cuts, aware = time_ns(cutoffs, return_aware=True)
    if not len(cuts) or (cuts[1:] <= cuts[:-1]).any():
        raise ValueError("Provide nonempty strictly increasing cutoffs")
    clock, zone = time_ns(time, return_aware=True)
    _check_zone(aware, zone)
    released, zone = time_ns(available_at, return_aware=True, allow_nat=True)
    _check_zone(aware, zone)
    n = len(clock)
    s = _scores(score, n)
    if np.shape(y) != (n,) or len(released) != n:
        raise ValueError("Align y, time and available_at")
    stop = cuts[-1]
    if audit_at is not None:
        end, zone = time_ns([audit_at], return_aware=True)
        _check_zone(aware, zone)
        stop = end[0]
        if stop <= cuts[-1]:
            raise ValueError("audit_at must follow the final cutoff")
    # Keep incomplete outcomes out of arithmetic, including nullable pandas labels.
    known = (clock < stop) & (released != _NAT) & (released < stop)
    visible = np.asarray(y)[known]
    if pd.isna(visible).any() or not np.isin(visible, [0, 1]).all():
        raise ValueError("Binary labels required for all mature observations")
    labels = np.full(n, -1, dtype=np.int8)
    labels[known] = visible
    if (clock[1:] < clock[:-1]).any():
        order = np.argsort(clock, kind="stable")
        clock, released, labels, s = (v[order] for v in (clock, released, labels, s))
    negatives = np.flatnonzero((labels == 0) & (released < cuts[-1]) & (clock < cuts[-1]))
    dates, ready = clock[negatives], released[negatives]
    edges = np.searchsorted(clock, np.r_[cuts, stop])
    times = pd.to_datetime(cuts, unit="ns", utc=aware)
    updated = pd.NaT
    rows = []
    for i, cut in enumerate(cuts):
        recent = _recent(dates, ready, cut, size, duration)
        threshold, allowed = np.nan, np.nan
        status = "insufficient"
        if len(recent) >= minimum:
            cal = calibrate_cutoff(
                s[negatives[recent]], limit, confidence_level=confidence_level, return_report=True
            ).iloc[0]
            if cal.status == "ok":
                threshold, allowed = cal.threshold, cal.allowed_fp
                previous, updated, status = threshold, times[i], "ok"
        if status != "ok" and on_insufficient == "hold" and not np.isnan(previous):
            threshold, status = previous, "held"
        row = dict(
            cutoff=times[i],
            status=status,
            threshold=threshold,
            updated_at=updated if status != "insufficient" else pd.NaT,
            limit=limit,
            confidence_level=confidence_level if confidence_level is not None else np.nan,
            calibration_negatives=len(recent),
            minimum_negatives=minimum,
            allowed_fp=allowed,
        )
        if audit_at is not None:
            block = slice(edges[i], edges[i + 1])
            row.update(_audit(labels[block], s[block], threshold, limit))
        rows.append(row)
    result = pd.DataFrame(rows)
    if audit_at is not None:
        result["over_limit"] = result.over_limit.astype("boolean")
    return result
