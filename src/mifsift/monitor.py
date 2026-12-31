"""Time-local diagnostics of a frozen decision rule and its rolling challenger."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .adaptive import _audit, _positive_integer, adaptive_cutoff
from .history import _NAT, _check_zone, time_ns
from .operating import _rate, low_fpr


def _evidence(fixed, best, enough, limit, target):
    if not enough:
        return "insufficient"
    if fixed["fpr"] <= limit and fixed["recall"] >= target:
        return "target_met"
    if best < target:
        return "ranking_shortfall"
    return "threshold_miss"


def _action(signal, streak, successes, patience):
    if signal == "insufficient":
        return "insufficient"
    if signal == "target_met":
        return "keep"
    if streak < patience:
        return "watch"
    if signal == "ranking_shortfall":
        return "review_model"
    return "recalibrate" if successes >= patience else "review_threshold"


def diagnose_drift(
    y,
    score,
    threshold,
    *,
    max_fpr,
    min_recall,
    time,
    available_at,
    cutoffs,
    audit_at,
    window=10_000,
    min_negatives=1,
    confidence_level=0.95,
    min_audit_negatives=100,
    min_positives=20,
    min_coverage=0.9,
    patience=2,
) -> pd.DataFrame:
    """Compare a frozen cutoff with a rolling rule and same-block recall ceiling.

    Supply binary outcomes, finite out-of-training scores and the threshold
    fixed before monitoring. Decisions call scores >= threshold. Each period
    starts at cutoff and ends just before decision_at (next cutoff or audit_at).
    Only outcomes available strictly before decision_at enter that period's
    diagnostics. Later releases may inform future calibrations, never revisions
    of earlier signals. Adaptive cutoffs use mature negatives strictly before
    each period starts. window, min_negatives and confidence_level follow
    adaptive_cutoff. Missing release times never qualify.

    The fixed rule must meet both max_fpr and min_recall. With sufficient
    coverage and class counts, patience consecutive failures of the same kind
    prompt review of ranking or threshold. Recalibration is suggested only
    when the rolling rule met both targets throughout the last patience such
    periods. best_recall is a retrospective tied-score envelope. Actions are
    descriptive prompts, without a test of drift or automatic model changes.
    """
    if (
        isinstance(threshold, (bool, np.bool_, np.timedelta64))
        or not isinstance(threshold, (int, float, np.integer, np.floating))
        or np.isnan(threshold)
    ):
        raise ValueError("Invalid threshold")
    threshold = float(threshold)
    limit = _rate(max_fpr, "max_fpr", endpoints=True)
    target = _rate(min_recall, "min_recall", endpoints=True)
    coverage_min = _rate(min_coverage, "min_coverage", endpoints=True)
    neg_min = _positive_integer(min_audit_negatives, "min_audit_negatives")
    pos_min = _positive_integer(min_positives, "min_positives")
    patience = _positive_integer(patience, "patience")
    cuts, aware = time_ns(cutoffs, return_aware=True)
    end, zone = time_ns([audit_at], return_aware=True)
    _check_zone(aware, zone)
    if not len(cuts) or end[0] <= cuts[-1]:
        raise ValueError("audit_at must follow the final cutoff")

    # The audit option in adaptive_cutoff uses a single retrospective horizon.
    # Request thresholds only, then audit each period as known at its own end.
    updates = adaptive_cutoff(
        y,
        score,
        limit,
        time=time,
        available_at=available_at,
        cutoffs=cutoffs,
        window=window,
        min_negatives=min_negatives,
        confidence_level=confidence_level,
    )
    clock = time_ns(time)
    release = time_ns(available_at, allow_nat=True)
    labels, scores = np.asarray(y), np.asarray(score, float)
    order = None
    if (clock[1:] < clock[:-1]).any():
        order = np.argsort(clock, kind="stable")
        clock = clock[order]
    bounds = np.r_[cuts, end]
    edges = np.searchsorted(clock, bounds)
    decisions = pd.to_datetime(bounds[1:], unit="ns", utc=aware)

    rows = []
    previous = None
    streak = successes = 0
    for i, update in enumerate(updates.itertuples(index=False)):
        block = slice(edges[i], edges[i + 1])
        ix = block if order is None else order[block]
        released = release[ix]
        mature = (released != _NAT) & (released < bounds[i + 1])
        a, b = labels[ix][mature], scores[ix][mature]
        if pd.isna(a).any() or not np.isin(a, [0, 1]).all():
            raise ValueError("Binary labels required for all mature observations")
        a = a.astype(np.int8, copy=False)
        fixed = _audit(a, b, threshold, limit)
        adaptive = _audit(a, b, update.threshold, limit)
        m, n = fixed["positives"], fixed["negatives"]
        coverage = len(a) / len(mature) if len(mature) else np.nan
        enough = m >= pos_min and n >= neg_min and coverage >= coverage_min
        best = low_fpr(a, b, grid=[limit]).tpr.iloc[0] if m and n else np.nan
        signal = _evidence(fixed, best, enough, limit, target)
        streak = streak + 1 if signal == previous else 1
        previous = signal
        if signal == "insufficient":
            streak = 0
        if signal == "threshold_miss" and adaptive["fpr"] <= limit and adaptive["recall"] >= target:
            successes += 1
        else:
            successes = 0
        rows.append(
            dict(
                cutoff=update.cutoff,
                decision_at=decisions[i],
                rows=len(mature),
                excluded=len(mature) - len(a),
                coverage=coverage,
                positives=m,
                negatives=n,
                max_fpr=limit,
                min_recall=target,
                fixed_threshold=threshold,
                adaptive_threshold=update.threshold,
                calibration_status=update.status,
                calibration_negatives=update.calibration_negatives,
                minimum_negatives=update.minimum_negatives,
                **{f"fixed_{k}": fixed[k] for k in ("tp", "fp", "fpr", "recall")},
                **{f"adaptive_{k}": adaptive[k] for k in ("tp", "fp", "fpr", "recall")},
                best_recall=best,
                signal=signal,
                streak=streak,
                adaptive_successes=successes,
                action=_action(signal, streak, successes, patience),
            )
        )
    return pd.DataFrame(rows)
