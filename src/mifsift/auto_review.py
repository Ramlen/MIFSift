"""Bounded family and within-family refits. All comparisons stop before audit."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from .auto_search import _paired_error, _periods, _Probe
from .auto_stability import _windows, temporal_screen
from .history import _NAT

_CHECKS = [
    "kind",
    "family",
    "before",
    "removed",
    "added",
    "candidate",
    "baseline_ap",
    "candidate_ap",
    "contribution",
    "block_se",
    "last_contribution",
    "log_contribution",
    "log_se",
    "accepted",
    "reason",
    "rows",
]
_BUDGET = {"light": 1, "medium": 3, "heavy": 6}


def _comparison(probe, before, after, kind, family):
    """Positive contribution is the loss when dropping a group."""
    _, old, parts = probe.evaluate(before, include_blocks=True)
    _, new, other = probe.evaluate(after, include_blocks=True)
    delta = parts - other
    labels = probe.y[probe.start :]
    at = np.arange(len(labels)), labels
    full, smaller = probe.predict(before), probe.predict(after)
    log_change = np.log(np.maximum(1e-15, full[at])) - np.log(np.maximum(1e-15, smaller[at]))
    block_log = [log_change[g].mean() for g in probe.groups]
    error = _paired_error(
        probe.y[probe.start :],
        full,
        smaller,
        probe.time,
        probe.eval_weight,
    )
    row = dict(
        kind=kind,
        family=family,
        before=before,
        removed=tuple(c for c in before if c not in after),
        added=tuple(c for c in after if c not in before),
        candidate=after,
        baseline_ap=old,
        candidate_ap=new,
        contribution=old - new,
        block_se=error,
        last_contribution=delta[-1],
        log_contribution=log_change.mean(),
        log_se=np.std(block_log) / np.sqrt(len(block_log) - 1) if len(block_log) > 1 else np.nan,
        accepted=False,
        reason="keep",
        rows=len(probe.y) - probe.start,
    )
    return row, delta


def _recent_probe(search, clock, releases, memory, late=False):
    """Train and validate a suspected new regime on disjoint tuning subperiods."""
    p = search.probe
    blocks = [rows for phase, _, rows in _windows(p, clock, releases) if phase == "tuning"]
    if len(blocks) != 2 or min(map(len, blocks)) < 48:
        return None
    fit, test = blocks
    if late:
        groups = _periods(len(test), None if clock is None else clock[test], 4)
        if len(groups) != 4:
            return None
        fit, test = test[groups[2]], test[groups[3]]
        if releases is not None:
            fit = fit[(releases[fit] != _NAT) & (releases[fit] < clock[test[0]])]
        if min(len(fit), len(test)) < 32:
            return None
    if any(
        np.bincount(p.y[ix], minlength=len(p.keys)).min() < (3 if late else 6) for ix in (fit, test)
    ):
        return None
    rows = np.r_[fit, test]

    # Populate lazily to avoid slicing the full candidate matrix.
    class Values:
        def __getitem__(self, c):
            return search.values[c].iloc[rows]

    return _Probe(
        Values(),
        p.y[rows],
        len(fit),
        len(rows),
        memory // 4,
        None if clock is None else clock[test],
    )


def _eligible(row, delta, baseline, weak):
    if not row["candidate"]:
        return "reference"
    valid = delta[np.isfinite(delta)]
    error = row["block_se"]
    if len(valid) < 2 or not np.isfinite(delta[-1]) or not np.isfinite(error):
        return "limited"
    lift = row["candidate_ap"] - baseline
    if lift <= 0:
        return "no_lift"
    # Allow a small loss only for a group without evidence across time.
    slack = min(error, 0.06 * lift) if weak else 0
    if row["contribution"] > 0 and delta[-1] > 0:
        return "persistent_gain"
    if row["contribution"] > slack or np.median(valid) > slack or delta[-1] > 2 * slack:
        return "keep"
    return "simplify"


def review(search, proposed, origins, policy, effort, mode, clock, releases, memory):
    """Compare a family to its complement and then refine suspicious members."""
    p = search.probe
    raw = [c for c in origins if origins[c] == "input"]
    names = [*proposed, *policy.pair, *policy.supported, *search.shortlist, *raw]
    active = mode != "off"
    state, blocks, shadow, info = temporal_screen(
        search, names if active else [], effort, clock, releases, memory
    )
    budget = _BUDGET[effort] if active else 0
    if not active:
        info["reason"] = "disabled"
    if len(p.y) > 32000 or memory < 64 << 20:
        budget = min(budget, 2)
    if not p.valid or not proposed or p.train_weight is not None or info["reason"] == "memory":
        budget = 0
    if budget and any(
        np.bincount(part, minlength=len(p.keys)).min() < 6
        for part in (p.y[: p.start], p.y[p.start :])
    ):
        budget = 0
    original = tuple(proposed)
    checks = []
    live = original
    fits = 0
    by_name = {r.feature: r for r in state.itertuples()}
    tail = dict(zip(shadow.feature, shadow.shadow_tail))
    base = p.score(())[1] if budget else np.nan

    def accept(row, reason):
        nonlocal live
        row["reason"] = reason
        if reason in ("simplify", "recent_gain"):
            if mode == "auto":
                live = row["candidate"]
                row["accepted"] = True
            else:
                row["reason"] = "report_only"
        checks.append(row)

    # A marginal association that appeared late needs a model trained in the
    # new regime. A comparison trained before the change would be uninformative.
    fresh = [
        c
        for c, r in by_name.items()
        if origins[c] == "input"
        and r.status == "emerging"
        and (r.late_peak or tail[c] <= 1 / (info["permutations"] + 1))
    ]
    retired = {
        c for c in live if c in by_name and by_name[c].status == "fading" and origins[c] == "input"
    }
    if budget and fresh and (retired or set(fresh) - set(live)):
        fresh.sort(key=lambda c: (not by_name[c].late_peak, tail[c]))
        candidate = tuple(dict.fromkeys([c for c in live if c not in retired] + fresh[:2]))
        if (
            any(by_name[c].late_peak for c in fresh[:2])
            and policy.kind == "weak_signal"
            and all(origins[c] == "input" and by_name[c].hits < 2 for c in live if c in by_name)
        ):
            candidate = tuple(fresh[:2])
        if candidate != live:
            recent = _recent_probe(
                search, clock, releases, memory, any(by_name[c].late_peak for c in fresh[:2])
            )
            if recent is not None and recent.valid:
                row, delta = _comparison(recent, live, candidate, "refresh", "input")
                wins = delta[np.isfinite(delta)]
                gain = -row["contribution"]
                ok = (
                    len(wins) >= 2
                    and np.median(wins) < 0
                    and delta[-1] <= 0
                    and gain > row["block_se"]
                    and row["candidate_ap"] > recent.score(())[1]
                )
                accept(row, "recent_gain" if ok else "keep")
                fits += recent.fits
                del recent

    protected = set(policy.pair).union(policy.trends, policy.supported)
    for c, r in by_name.items():
        if r.status in ("emerging", "stable", "reversed") or r.recent == 2:
            protected.add(c)

    def weak(c):
        return (
            c in by_name
            and c not in protected
            and by_name[c].status != "limited"
            and ((by_name[c].hits <= 1 and tail[c] > 0.1) or by_name[c].status == "fading")
        )

    compared = set()

    def attempt(kind, family, cols):
        if len(checks) >= budget or (
            checks and checks[0]["kind"] == "refresh" and checks[0]["accepted"]
        ):
            return
        drop = set(cols).intersection(live)
        after = tuple(c for c in live if c not in drop)
        if not drop or (live, after) in compared:
            return
        compared.add((live, after))
        row, delta = _comparison(p, live, after, kind, family)
        reason = _eligible(row, delta, base, all(weak(c) for c in drop))
        # With very few events, a handful of tied ranks can dominate AP.
        # Compare probability quality of the two refits on the same rows,
        # keeping explicit guards on AP loss, including the latest block.
        if (
            len(p.keys) == 2
            and 0 < base < 0.015
            and len(p.y) >= 16000
            and after
            and all(weak(c) or (not by_name and origins[c] == "input") for c in drop)
            and row["baseline_ap"] > base
            and row["candidate_ap"] - base >= 0.75 * (row["baseline_ap"] - base)
            and np.isfinite(delta).all()
            and row["contribution"] <= 1.64 * row["block_se"]
            and delta[-1] <= 2.5 * row["block_se"]
            and row["log_contribution"] <= row["log_se"]
        ):
            reason = "simplify"
        if drop.intersection(protected) and reason == "simplify":
            reason = "protected"
        if set(row["added"]) or any(c in row["removed"] for c in fresh):
            reason = "protected"
        accept(row, reason)

    if budget:
        groups = defaultdict(list)
        for c in live:
            groups[origins[c]].append(c)
        # Priority to a group that could remove several unsupported columns.
        order = sorted(groups, key=lambda g: (-sum(weak(c) for c in groups[g]), g != "input"))
        if len(groups) > 1:
            for family in order:
                attempt("family", family, groups[family])
                if len(checks) >= max(1, budget // 2):
                    break
        for family in order:
            columns = [c for c in groups[family] if weak(c)]
            if columns and len(columns) < len(live):
                attempt("subset", family, columns)
        if effort != "light":
            for family in order:
                attempt("family", family, groups[family])
        for c in sorted(live, key=lambda c: (not weak(c), c in protected, -tail.get(c, 0))):
            if len(live) > 1 and (weak(c) or effort == "heavy"):
                attempt("field", origins[c], [c])
        if not checks and live and len(groups) == 1:
            attempt("family", order[0], live)
    info.update(mode=mode, comparison_limit=budget, comparisons=len(checks), recent_fits=fits)
    return list(live), state, blocks, shadow, pd.DataFrame(checks, columns=_CHECKS), info
