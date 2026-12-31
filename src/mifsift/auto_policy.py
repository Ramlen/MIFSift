"""Bounded chronological evidence for deciding which automatic searches to run."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import ndtri

from .auto_schema import numeric
from .auto_search import _metric, _paired_error
from .pair_guide import guide

_SIGNAL = ["feature", "log_gain", "partner", "joint_gain", "extra_gain", "supported", "trend"]
_CHECK = [
    "stage",
    "method",
    "previous",
    "candidate",
    "delta",
    "block_se",
    "last_delta",
    "accepted",
    "reason",
    "permutation_wins",
    "permutations",
]


def _numeric_values(s):
    """Keep the early numeric interpretation when later rows introduce text."""
    try:
        return s.to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError):
        return pd.to_numeric(s, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _codes(series, fit, rows):
    """Learn a small alphabet on the earlier rows, including a missing/other bucket."""
    if numeric(series.iloc[rows[:fit]]):
        x = _numeric_values(series.iloc[rows])
        known = x[:fit]
        known = known[np.isfinite(known)]
        if not len(known):
            return np.zeros(len(rows), dtype=np.int32)
        edges = np.unique(np.quantile(known, [0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975]))
        bins = np.searchsorted(edges, x, side="left").astype(np.int32)
        bins[~np.isfinite(x)] = 8
        return bins
    s = series.iloc[rows]
    levels = s.iloc[:fit].value_counts().nlargest(7)
    return (levels[levels > 0].index.get_indexer(s) + 1).astype(np.int32)


def _gain(codes, y, cut, prior):
    """Total log score improvement over the early class prior on later discovery rows."""
    k = len(prior)
    cells = codes * k + y
    length = (int(codes.max()) + 1) * k
    first = np.bincount(cells[:cut], minlength=length).reshape(-1, k)
    later = np.bincount(cells[cut:], minlength=length).reshape(-1, k)
    pred = (first + 8 * prior) / (first.sum(axis=1, keepdims=True) + 8)
    return float((later * np.log(pred / prior)).sum())


def _trend(s, rows, labels, cut, threshold):
    """Conservative protection for a weak numeric trend in both time slices."""
    if labels.max() != 1 or not numeric(s.iloc[rows[:cut]]):
        return False
    x = _numeric_values(s.iloc[rows])
    stats = []
    for segment in (slice(None, cut), slice(cut, None)):
        a = x[segment]
        valid = np.isfinite(a)
        if valid.sum() < 12:
            return False
        a = a[valid]
        b = labels[segment][valid]
        scale = np.max(np.abs(a))
        if scale == 0:
            return False
        a = a / scale
        denom = a.std() * b.std()
        if denom == 0:
            return False
        stats.append(float(np.mean((a - a.mean()) * (b - b.mean())) * np.sqrt(len(a)) / denom))
    return bool(
        stats[0] * stats[1] > 0
        and min(map(abs, stats)) >= 1
        and abs(sum(stats)) >= threshold * np.sqrt(2)
    )


def _evidence(search, raw, clock, released, memory):
    """Return bounded diagnostics. Never use the outer audit, even for feature order."""
    y = search.y
    fields = list(dict.fromkeys([c for c in search.shortlist if c in raw][:8] + list(raw)))[:16]
    empty = pd.DataFrame(columns=_SIGNAL)
    if not fields or len(y) < 80 or search.probe.train_weight is not None:
        return empty, "limited_support"
    mid = len(y) // 2
    first = np.arange(mid)
    if clock is not None:
        first = first[clock[:mid] < clock[mid]]
        if released is not None:
            first = first[
                (released[first] != np.iinfo(np.int64).min) & (released[first] < clock[mid])
            ]
    limit = min(65536, memory // 256)
    if limit < 128 or not len(first):
        return empty, "limited_support"

    def take(ix):
        if len(ix) <= limit // 2:
            return ix
        return ix[np.linspace(0, len(ix) - 1, limit // 2, dtype=int)]

    first = take(first)
    cut = len(first)
    rows = np.r_[first, take(np.arange(mid, len(y)))]
    k = int(y.max()) + 1
    labels = y[rows].astype(np.int32)
    count = np.bincount(labels[:cut], minlength=k)
    if min(count.min(), np.bincount(labels[cut:], minlength=k).min()) < 6:
        return empty, "limited_support"
    prior = count / cut
    encoded = {c: _codes(search.values[c], cut, rows) for c in fields}
    single = {c: _gain(x, labels, cut, prior) for c, x in encoded.items()}
    paired = {c: (None, -np.inf, -np.inf) for c in fields}
    for a, b in combinations(fields, 2):
        score = _gain(encoded[a] * 9 + encoded[b], labels, cut, prior)
        extra = score - max(0, single[a], single[b])
        for c, other in ((a, b), (b, a)):
            if extra > paired[c][2]:
                paired[c] = (other, score, extra)
    gate = np.log(20 * len(raw))
    # Calibrate for the original search width, not the size of the shortlist.
    trend_gate = max(3.0, -ndtri(0.025 / len(raw)))
    joint_gate = np.log(20 * max(1, len(fields) * (len(fields) - 1) // 2))
    records = []
    for c in fields:
        other, joint, extra = paired[c]
        supported = single[c] > gate or extra > joint_gate
        records.append(
            (
                c,
                single[c],
                other,
                joint if other is not None else np.nan,
                extra if other is not None else np.nan,
                bool(supported),
                _trend(search.values[c], rows, labels, cut, trend_gate) if not supported else False,
            )
        )
    frame = pd.DataFrame(records, columns=_SIGNAL)
    frame.attrs.update(
        early_rows=cut,
        later_rows=len(rows) - cut,
        threshold=gate,
        pair_threshold=joint_gate,
        trend_threshold=trend_gate,
    )
    n = int(frame.supported.sum())
    if frame.extra_gain.gt(joint_gate).any():
        return frame, "interaction"
    if n > 1:
        return frame, "multiple_signals"
    if n == 1:
        return frame, "single_signal"
    return frame, "weak_signal"


def block_scores(probe, names):
    if not probe.valid:
        return np.full(len(probe.groups), np.nan)
    if tuple(names) in getattr(probe, "evaluations", {}):
        return probe.evaluate(names, include_blocks=True)[2]
    p = probe.predict(names)
    y = probe.y[probe.start :]
    w = probe.eval_weight
    return np.array([_metric(y[i], p[i], None if w is None else w[i]) for i in probe.groups])


def _wins(probe, base, extras, pred):
    """Rank the observed joint contribution against time-local permutations."""
    truth = probe.y[probe.start :]

    def log_score(p):
        return np.average(
            np.log(np.maximum(1e-15, p[np.arange(len(truth)), truth])), weights=probe.eval_weight
        )

    observed = log_score(pred)
    wins = total = 0
    for shuffled in probe.shuffled(base, extras):
        total += 1
        wins += int(observed > log_score(shuffled) + 1e-12)
    return wins, total


class GenerationPolicy:
    """Track decisions at the same scope as the tournament, without retaining its data."""

    def __init__(self, mode, mixed=False):
        self.mode = mode
        self.mixed = mixed
        self.tried = set()
        self.actions = []
        self.checks = []
        self.evidence = pd.DataFrame(columns=_SIGNAL)
        self.kind = "limited_support"
        self.supported = []
        self.trends = []
        self.pair = []
        self.pair_plan = (pd.DataFrame(), {})
        self.saturated = False

    def assess(self, search, raw, clock, released, memory, *, pair_effort=None):
        if self.mode != "auto" or not raw or not search.probe.valid:
            return
        self.evidence, self.kind = _evidence(search, raw, clock, released, memory)
        if not self.evidence.empty:
            self.supported = self.evidence.loc[self.evidence.supported, "feature"].tolist()
            self.trends = self.evidence.loc[self.evidence.trend, "feature"].tolist()
            if self.kind == "interaction":
                best = self.evidence.loc[self.evidence.extra_gain.idxmax()]
                self.pair = [best.feature, best.partner]
        if search.best is not None:
            self.saturated = search.best["tune_ap"] >= 1 - 1e-12
        if (
            pair_effort
            and len(raw) > 1
            and not self.saturated
            and search.probe.train_weight is None
        ):
            self.pair_plan = guide(
                search.values, raw, search.y, pair_effort, memory, clock=clock, released=released
            )
            pairs, _ = self.pair_plan
            if not pairs.empty and pairs.supported.iloc[0]:
                best = pairs.iloc[0]
                if not self.pair or best.extra_gain > self.evidence.extra_gain.max():
                    self.pair = [best.left, best.right]
                    self.kind = "interaction"
                    self.supported = list(dict.fromkeys([*self.pair, *self.supported]))

    def allow(self, stage, family, search):
        run, reason = True, self.kind
        geometry = family.startswith("geometry_")
        table = family.startswith("tabular_") or family in ("hybrid", "beam_mdl")
        if self.mode == "off":
            run, reason = False, "disabled"
        elif self.mode == "always":
            reason = "forced"
        elif not (geometry or table):
            # Raw attributes do not represent event order or graph topology.
            reason = "history"
        elif not search.probe.valid:
            run, reason = False, "no_tuning"
        elif self.saturated:
            run, reason = False, "saturated"
        elif self.kind == "single_signal":
            run = False
        elif self.kind == "weak_signal":
            # Higher-order structure can be invisible in every marginal and pair.
            run = geometry or (self.mixed and family in ("hybrid", "beam_mdl"))
            if geometry:
                reason = "geometry_probe"
            elif run:
                reason = "mixed_history"
        elif self.kind == "limited_support" and np.bincount(search.y).min() < 12:
            run, reason = False, "rare_support"
        self.actions.append([stage, family, "run" if run else "skip", reason])
        return run

    def finish(self):
        plan = pd.DataFrame(self.actions, columns=["stage", "family", "action", "reason"])
        checks = pd.DataFrame(self.checks, columns=_CHECK)
        return plan, checks

    def compact(self, search, origins):
        """Compare a predeclared compact set with the ordinary winner on tuning only."""
        old = search.best
        probe = search.probe
        if self.mode != "auto" or old is None or not probe.valid:
            return
        base = old["features"]
        if base in self.tried or any(
            origins[c] != "input" and not origins[c].startswith("tabular_") for c in base
        ):
            return
        self.tried.add(base)
        formulas = [c for c in base if origins[c] != "input"]
        if not self.supported:
            if self.kind == "weak_signal" and len(base) > 1 and not formulas:
                first = next(
                    (
                        r
                        for r in search.trials
                        if r["size"] == 1 and origins[r["features"][0]] == "input"
                    ),
                    None,
                )
                if first is not None:
                    prior = probe.score(())[1]
                    se = _paired_error(
                        probe.y[probe.start :],
                        probe.predict(base),
                        probe.predict(()),
                        probe.time,
                        probe.eval_weight,
                    )
                    if np.isfinite(se) and old["tune_ap"] - prior <= 1.64 * se:
                        search.best = first
                        self.checks.append(
                            (
                                search.stage,
                                "fallback",
                                base,
                                first["features"],
                                first["tune_ap"] - old["tune_ap"],
                                np.nan,
                                np.nan,
                                True,
                                "weak_signal",
                                0,
                                0,
                            )
                        )
            return
        core = self.supported
        if self.kind == "interaction" and len(core) == 2:
            core = self.pair
        core = list(dict.fromkeys([*core, *(c for c in self.trends if c in base), *formulas]))
        if formulas and not set(core) < set(base):
            return
        if len(core) > 4 or set(core) == set(base):
            return
        subset = set(core) < set(base)
        if not subset and self.kind != "interaction":
            return
        picked = next((r for r in search.trials if set(r["features"]) == set(core)), None)
        if picked is None:
            search.offer(core, "replicated")
            picked = search.trials[-1]
            search.best = old
        new = picked["features"]
        after = probe.predict(new)
        before = probe.predict(base)
        change = picked["tune_ap"] - old["tune_ap"]
        se = _paired_error(probe.y[probe.start :], after, before, probe.time, probe.eval_weight)
        baseline = probe.score(())[1]
        delta = block_scores(probe, new) - block_scores(probe, base)
        valid = delta[np.isfinite(delta)]
        gain = picked["tune_ap"] - baseline
        # A simplification may give up at most one paired SE and 5% of
        # its lift. A change of inputs has to win outright.
        tolerance = min(se, max(0, 0.05 * gain)) if subset else -se
        passed = bool(
            np.isfinite(se)
            and gain > 0
            and change >= -tolerance
            and len(valid) >= 2
            and np.median(valid) >= -max(0, tolerance)
            and delta[-1] >= -max(0, 2 * tolerance)
        )
        wins = total = 0
        reason = "compact" if passed else "keep_incumbent"
        if subset and gain > 0 and np.isfinite(se) and len(valid) >= 2 and np.isfinite(delta[-1]):
            # A few tied scores can make AP volatile. Test the columns as a
            # group on the same fitted model, also guarding useful residuals.
            outside = set(base) - set(new)
            if gain >= 0.6 * (old["tune_ap"] - baseline) and len(new) <= 3:
                wins, total = _wins(probe, base, outside, before)
                if wins == total and change < se:
                    passed, reason = False, "extra_signal"
                elif (
                    wins <= total - 2
                    and change >= -max(1.64 * se, 0.15 * gain)
                    and block_scores(probe, new)[-1] >= block_scores(probe, ())[-1]
                ):
                    passed, reason = True, "weak_extras"
        if passed:
            search.best = picked
        self.checks.append(
            (
                search.stage,
                "replicated",
                base,
                new,
                change,
                se,
                delta[-1],
                passed,
                reason,
                wins,
                total,
            )
        )
