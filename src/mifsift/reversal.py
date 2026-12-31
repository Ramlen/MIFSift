"""A narrow escape for a binary probe whose score stopped ranking in the right direction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .auto_policy import _codes, _gain, block_scores
from .auto_search import _periods
from .history import _NAT
from .metrics import ap_only
from .pair_guide import discovery_halves


def _mature(local, p, release):
    # The outer split already imposed maturity at the end of tuning.
    stop = local[-1] + 1
    if release is not None and stop < len(p.y) - p.start:
        dates = release[local + p.start]
        local = local[(dates != _NAT) & (dates < p.time[stop])]
    return local


def _fallback(search, raw, clock, release, early, left, report):
    """Require independent chronological support before trying a single field."""
    p = search.probe
    first, later = discovery_halves(p.start, 8192, clock, release)
    if min(np.bincount(p.y[idx], minlength=2).min() for idx in (first, later)) < 6:
        return None
    fit = len(first)
    rows = np.r_[first, later]
    y = p.y[rows]
    prior = np.bincount(y[:fit], minlength=2) / fit
    gate = float(np.log(20 * max(1, len(search.values))))
    replicating = {}
    for name in raw:
        codes = _codes(search.values[name], fit, rows)
        gain = _gain(codes, y, fit, prior)
        if gain > gate:
            replicating[name] = gain
    report.update(supported=len(replicating), gain_threshold=gate)

    # At most three new fits. Reserve the right part of the last block for a check.
    hits = p.y[p.start :]
    leader, best = None, 0.5
    for name in sorted(replicating, key=replicating.get, reverse=True)[:3]:
        seen = p.predict([name])[:, 1]
        lower = min(roc_auc_score(hits[idx], seen[idx]) for idx in (early, left))
        if lower > best:
            best, leader = lower, name
    return leader


def protect(search, live, origins, excluded, mode, clock, release, *, operating=False):
    """Diagnostic stress rule. No reorientation or feature choice on audit labels."""
    p = search.probe
    report = dict(
        features=tuple(live),
        candidate=None,
        supported=0,
        gain_threshold=np.nan,
        first_auc=np.nan,
        last_auc=np.nan,
        last_ap=np.nan,
        prior=np.nan,
        candidate_ap=np.nan,
        accepted=False,
    )

    def finish(reason):
        report["reason"] = reason
        return ([report["candidate"]] if report["accepted"] else live), pd.DataFrame([report])

    if mode == "off" or operating:
        return finish("policy" if operating else "disabled")
    if (
        not live
        or not p.valid
        or len(p.keys) != 2
        or p.train_weight is not None
        or len(p.groups) != 3
        or len(p.groups[-1]) < 120
    ):
        return finish("limited")
    hits = p.y[p.start :]
    last = p.groups[-1]
    end_ap = block_scores(p, live)[-1]
    report.update(last_ap=end_ap, prior=float(hits[last].mean()))
    if not end_ap < report["prior"]:
        return finish("no_loss")
    halves = _periods(len(last), None if p.time is None else p.time[last], 2)
    if len(halves) != 2:
        return finish("limited")
    early, left, right = (
        _mature(idx, p, release) for idx in (p.groups[0], last[halves[0]], last[halves[1]])
    )
    if min(np.bincount(hits[part], minlength=2).min() for part in (early, left, right)) < 8:
        return finish("limited")
    current = p.predict(live)[:, 1]
    first_auc = float(roc_auc_score(hits[early], current[early]))
    last_auc = float(roc_auc_score(hits[last], current[last]))
    report.update(first_auc=first_auc, last_auc=last_auc)
    if (
        first_auc < 0.6
        or last_auc > 0.4
        or any(roc_auc_score(hits[idx], current[idx]) >= 0.5 for idx in (left, right))
    ):
        return finish("no_reversal")
    raw = [
        c
        for c in dict.fromkeys([*live, *search.shortlist, *origins])
        if origins[c] == "input" and c not in excluded
    ][:24]
    candidate = _fallback(search, raw, clock, release, early, left, report)
    if candidate is None or tuple(live) == (candidate,):
        return finish("no_alternative")
    challenger = p.predict([candidate])[:, 1]
    report.update(candidate=candidate, candidate_ap=ap_only(hits[last], challenger[last]))
    # Check the model actually used in selection, not just its univariate screen.
    for idx in (left, right):
        if roc_auc_score(hits[idx], challenger[idx]) <= 0.5 or ap_only(
            hits[idx], challenger[idx]
        ) <= max(hits[idx].mean(), ap_only(hits[idx], current[idx])):
            return finish("failed_check")
    if mode != "auto":
        return finish("report_only")
    report["accepted"] = True
    return finish("recent_alternative")
