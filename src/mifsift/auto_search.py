"""Nested proposals, out-of-time comparison and one final automatic audit."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from .api import select
from .cost_search import cost_search
from .data import Config
from .metrics import ap_only
from .temporal import UnconfirmedSelectionWarning

LEVELS = ("light", "medium", "heavy")


def _metric(y, prob, weights=None):
    """Average precision of the event (encoded as 1), or macro AP for multiple classes."""
    if not len(y):
        return np.nan
    if prob.shape[1] == 2:
        if weights is not None:
            if len(np.unique(y)) < 2:
                return np.nan
            return float(average_precision_score(y, prob[:, 1], sample_weight=weights))
        return ap_only(y, prob[:, 1])
    scores = [ap_only(y == i, p) for i, p in enumerate(prob.T)]
    return float(np.mean(scores)) if np.isfinite(scores).all() else np.nan


def _periods(n, time, parts):
    if time is None:
        return np.array_split(np.arange(n), min(parts, n))
    bounds = np.r_[0, np.flatnonzero(time[1:] != time[:-1]) + 1, n]
    return [
        np.arange(bounds[g[0]], bounds[g[-1] + 1])
        for g in np.array_split(np.arange(len(bounds) - 1), min(parts, len(bounds) - 1))
    ]


def _delete_scores(y, pred, time, weights=None):
    """AP after deleting each whole time block, in chronological order."""
    groups = _periods(len(y), time, 8) if len(y) else []
    if len(groups) < 2:
        return np.empty(0)
    if weights is not None or pred.shape[1] != 2:
        # Preserve sklearn's weighted summation order and multiclass conventions.
        scores = []
        for group in groups:
            keep = np.ones(len(y), dtype=bool)
            keep[group] = False
            w = None if weights is None else weights[keep]
            scores.append(_metric(y[keep], pred[keep], w))
        return np.asarray(scores)

    # Deletion preserves the relative order of remaining rows. Rank once,
    # then recompute tie endpoints and the positive denominator after each
    # deletion. A whole tie group can vanish. Use O(n) scratch, not n x 8.
    order = np.argsort(pred[:, 1], kind="stable")[::-1]
    ranked = pred[order, 1]
    labels = y[order]
    scores = np.full(len(groups), np.nan)
    for i, group in enumerate(groups):
        keep = (order < group[0]) | (order > group[-1])
        values = ranked[keep]
        ends = np.r_[np.flatnonzero(values[1:] != values[:-1]), len(values) - 1]
        hits = np.cumsum(labels[keep], dtype=np.int64)[ends]
        if 0 < hits[-1] < len(values):
            scores[i] = np.diff(np.r_[0.0, hits / hits[-1]]) @ (hits / (ends + 1))
    return scores


def _paired_se(changes):
    if len(changes) < 2 or not np.isfinite(changes).all():
        return np.nan
    return float(np.std(changes) * np.sqrt(len(changes) - 1))


def _paired_error(y, left, right, time, weights=None):
    """Delete whole time blocks, preserving the pairing of the two predictions."""
    return _paired_se(
        _delete_scores(y, left, time, weights) - _delete_scores(y, right, time, weights)
    )


def _column(s, n):
    if pd.api.types.is_numeric_dtype(s):
        dtype = getattr(s.dtype, "numpy_dtype", s.dtype)
        compact = dtype.kind in "bifu" and (dtype.itemsize <= 2 or dtype == np.dtype("float32"))
        x = s.to_numpy(dtype=np.float32 if compact else float, na_value=np.nan)
        if not np.isfinite(x).all():
            x = np.where(np.isfinite(x), x, np.nan)
        return x, False
    # Categories seen only in future are missing to the comparison model.
    levels = s.iloc[:n].value_counts()
    keys = levels[levels > 0].nlargest(64).index
    codes = keys.get_indexer(s).astype(float)
    codes[codes < 0] = np.nan
    return codes, True


class _Probe:
    """Fixed proxy with bounded encodings and a small cache of recent predictions."""

    def __init__(self, values, y, start, end, budget, time=None, weights=None, *, preview=False):
        self.values = values
        self.preview = preview
        self.y = y[:end]
        self.start = start
        self.train_weight = None if weights is None else weights[:start] / np.mean(weights[:start])
        self.eval_weight = None if weights is None else weights[start:end]
        self.keys = np.unique(y[:start])
        self.cache = {}
        self.limit = budget // 8
        self.valid = (
            self.keys[0] >= 0
            and len(self.keys) > 1
            and np.array_equal(self.keys, np.unique(y[start:end]))
        )
        self.scored = {}
        self.recent = {}
        self.recent_bytes = 0
        self.evaluations = {}
        self.fits = 0
        self.reused = 0
        self.last = None
        self.model_bytes = min(8 << 20, budget // 64)
        # Exact predictions, local to this train/tune boundary. Bound both
        # payload bytes and entry count, even for tiny validation periods.
        self.prediction_bytes = min(6 << 20, budget // 32)
        self.incumbent = None
        self.time = time
        self.groups = _periods(end - start, time, 3) if end > start else []

    def _remember(self, key, predictions):
        stored = predictions
        if predictions.shape[1] == 2 and np.array_equal(predictions[:, 0], 1 - predictions[:, 1]):
            # Store a copy, not a view retaining both columns. Reconstruct
            # the complement only when that operation is exactly lossless.
            stored = predictions[:, 1].copy()
        if stored.nbytes > self.prediction_bytes:
            return
        while len(self.recent) >= 64 or self.recent_bytes + stored.nbytes > self.prediction_bytes:
            # Preserve recent proposals for local comparisons. Older high
            # scorers and the incumbent are frequently used again in review.
            older = list(self.recent)[: max(1, len(self.recent) // 2)]
            victim = min(
                older, key=lambda k: (k == self.incumbent, self.evaluations.get(k, (-np.inf,))[0])
            )
            self.recent_bytes -= self.recent.pop(victim).nbytes
        self.recent[key] = stored
        self.recent_bytes += stored.nbytes

    def predict(self, names, residual=None):
        s = self.start
        key = tuple(names)
        if residual is None and key in self.recent:
            self.reused += 1
            predictions = self.recent.pop(key)
            self.recent[key] = predictions
            if predictions.ndim == 1:
                return np.column_stack((1 - predictions, predictions))
            return predictions
        if not names and residual is None:
            prior = np.bincount(self.y[:s], weights=self.train_weight) / s
            return np.broadcast_to(prior, (len(self.y) - s, len(prior)))
        model, x = self._fit(names, residual)
        predictions = model.predict_proba(x)
        if residual is None and predictions[:, 0].nbytes <= self.prediction_bytes:
            self._remember(key, predictions)
        return predictions

    def _fit(self, names, residual=None):
        s = self.start
        if self.last is not None and residual is None and tuple(names) == self.last[0]:
            self.reused += 1
            return self.last[1:]
        self.last = None
        cols = []
        cats = []
        for c in names:
            item = self.cache.get(c)
            if item is None:
                item = _column(self.values[c].iloc[: len(self.y)], s)
                if item[0].nbytes <= self.limit:
                    self.cache[c] = item
                    self.limit -= item[0].nbytes
            cols.append(item[0])
            cats.append(item[1])
        if residual is not None:
            cols.append(residual)
            cats.append(False)
        x = np.column_stack(cols)
        model = HistGradientBoostingClassifier(
            max_iter=7 if self.preview else 28,
            max_leaf_nodes=5 if self.preview else 9,
            max_bins=64 if self.preview else 255,
            learning_rate=0.12,
            min_samples_leaf=max(3, min(20, s // 50)),
            categorical_features=cats,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42,
        )
        model.fit(x[:s], self.y[:s], sample_weight=self.train_weight)
        self.fits += 1
        if residual is None and x[s:].nbytes + (len(self.keys) << 17) <= self.model_bytes:
            self.last = tuple(names), model, x[s:].copy()
        return model, x[s:]

    def shuffled(self, names, extras, repeats=7):
        """Break alignment only inside tuning blocks. Shuffle extra columns together."""
        model, x = self._fit(names)
        columns = [i for i, c in enumerate(names) if c in extras]
        rng = np.random.default_rng(42)
        shuffled = x.copy()
        for _ in range(repeats):
            for block in self.groups:
                shuffled[np.ix_(block, columns)] = x[np.ix_(rng.permutation(block), columns)]
            yield model.predict_proba(shuffled)

    def score(self, names):
        # The order of inputs is fixed on the first evaluation of each set.
        key = frozenset(names)
        if key not in self.scored:
            self.scored[key] = self.evaluate(names)
        return self.scored[key]

    def evaluate(self, names, residual=None, *, include_blocks=False):
        """Cache exact ordered fits separately from order-insensitive tournament scores."""
        if not self.valid:
            return np.nan, np.nan
        key = tuple(names)
        if residual is None and key in self.evaluations:
            self.reused += 1
            saved = self.evaluations[key]
            return saved if include_blocks else saved[:2]
        y = self.y[self.start :]
        p = self.predict(names) if residual is None else self.predict(names, residual)
        metric = _metric(y, p, self.eval_weight)
        # Penalize reliance on a single lucky section of tuning data.
        blocks = [
            _metric(y[b], p[b], None if self.eval_weight is None else self.eval_weight[b])
            for b in self.groups
        ]
        robust = (
            metric
            if not np.isfinite(blocks).all()
            else 0.7 * metric + 0.3 * float(np.median(blocks))
        )
        # Small multiplicative complexity penalty. Score the whole set,
        # including incumbent proposals, by the same fixed criterion.
        result = (robust / (1 + 0.02 * np.log(max(1, len(names)))), metric)
        full = (*result, np.asarray(blocks))
        if residual is None:
            self.evaluations[key] = full
        return full if include_blocks else result


def _mix(lists, limit):
    seen = {}
    for row in zip(*[list(r[:limit]) + [None] * max(0, limit - len(r)) for r in lists]):
        for c in row:
            if c is not None:
                seen.setdefault(c, None)
        if len(seen) >= limit:
            break
    return list(seen)[:limit]


class Tournament:
    """Classical screening remains a candidate at every subsequent effort."""

    def __init__(
        self,
        values,
        y,
        a,
        b,
        budget,
        time=None,
        *,
        weights=None,
        device="cpu",
        feature_batch_size=4,
        search_mode="adaptive",
    ):
        self.values = values
        self.y = y[:a]
        self.probe = _Probe(values, y, a, b, budget, time, weights)
        self.device = device
        self.horizons = {}
        self.records = []
        self.orders = []
        self.trials = []
        self.unique = set()
        self.best = None
        self.anchor = None
        self.shortlist = []
        self.stage = "light"
        self.stop_expansion = False
        self.search_budget = 32
        self.search_mode = search_mode
        self.memory = budget
        self.previews = []
        self.preview_fits = 0
        self.specialists = []
        self.cfg = Config(
            classic_max_rows=4096,
            bins=12,
            max_categories=32,
            iterations=20,
            extra_metrics=False,
            feature_batch_size=feature_batch_size,
            pair_memory_mb=max(4, min(48, budget >> 23)),
        )
        self.batch = max(4, min(64, budget // (max(1, a) * 128)))
        self.fast_sample = np.linspace(0, a - 1, min(a, 16384), dtype=int)
        if len(np.unique(self.y[self.fast_sample])) != len(np.unique(self.y)):
            self.fast_sample = np.arange(a)

    def rank(self, names, methods):
        if not names:
            return []
        parts = []
        joint = any(m in {"mrmr", "jmi", "extra_trees", "pair_mi"} for m in methods)
        size = len(names) if joint else self.batch
        for start in range(0, len(names), size):
            fields = names[start : start + size]
            rows = self.fast_sample if joint else np.arange(len(self.y))
            df = pd.DataFrame({c: self.values[c].iloc[rows] for c in fields}, copy=False)
            report = select(
                df,
                self.y[rows],
                method=methods,
                top_k=12 if joint else None,
                config=self.cfg,
                device=self.device,
            )
            parts.extend(
                report[["feature", "method", "score", "rank", "reason"]].to_dict("records")
            )
        orders = []
        for method in methods:
            entries = [p for p in parts if p["method"] == method and np.isfinite(p["score"])]
            if not joint:
                entries.sort(key=lambda p: -p["score"])
            for rank, p in enumerate(entries, 1):
                p.update(rank=rank, stage=self.stage)
                self.records.append(p)
            order = [p["feature"] for p in entries if p["reason"] not in ("constant", "redundant")]
            if order:
                orders.append(order)
                self.orders.append((method, order))
        return orders

    def offer(self, names, method):
        if not names:
            return self.probe.score(())[0]
        key = frozenset(names)
        score, ap = self.probe.score(names)
        if key not in self.unique:
            self.unique.add(key)
            row = dict(
                stage=self.stage,
                method=method,
                features=tuple(names),
                size=len(names),
                tune_ap=ap,
                score=score,
            )
            self.trials.append(row)
            # Keep the incumbent on ties unless a cheaper subset is equally good.
            if self.best is None or (score, -len(names)) > (self.best["score"], -self.best["size"]):
                self.best = row
        return score

    def stage_search(self, stage, new):
        previous = self.best
        self.probe.incumbent = previous["features"] if previous is not None else None
        before = len(self.trials)
        self._proposals(stage, new)
        if stage == "light" and self.probe.valid and self.best is not None:
            # A classical union is safer than collapsing to one field on a weak
            # tuning period. Require evidence for replacing it, even in light.
            previous = self.anchor
        if previous is None or self.best is previous or not self.probe.valid:
            return

        # Wider searches produce more lucky maxima. Scale the one-SE guard
        # by the Gaussian maximum bound for additional proposals. The models
        # are dependent and selected adaptively: this is not a hypothesis test.
        challenger = self.best
        delta = challenger["tune_ap"] - previous["tune_ap"]
        se = _paired_error(
            self.probe.y[self.probe.start :],
            self.probe.predict(challenger["features"]),
            self.probe.predict(previous["features"]),
            self.probe.time,
            self.probe.eval_weight,
        )
        count = len(self.trials) - before
        if stage == "heavy":
            # Cheap proposals also saw tuning labels, so count them in
            # the search-width guard even if rejected before a full fit.
            count += sum(not p["promoted"] for p in self.previews)
        factor = 1.0 if stage == "light" else max(1.0, float(np.sqrt(2 * np.log(max(count, 1)))))
        threshold = factor * se
        passed = bool(
            (np.isfinite(threshold) and delta > threshold)
            or (
                stage != "light"
                and set(challenger["features"]) < set(previous["features"])
                and delta >= 0
            )
        )
        challenger.update(
            advance_gain=delta, advance_se=se, advance_threshold=threshold, advanced=passed
        )
        if not passed:
            self.best = previous
        elif stage != "light" and challenger["size"] >= 4:
            # A large improvement over a weak incumbent may be explained
            # entirely by a much smaller candidate from the very same round.
            smaller = [
                r
                for r in self.trials[before:]
                if 2 * r["size"] <= challenger["size"]
                and r["tune_ap"] - previous["tune_ap"] > threshold
            ]
            if smaller:
                short = max(smaller, key=lambda row: row["score"])
                pred = self.probe.predict(short["features"])

                def paired(other):
                    return _paired_error(
                        self.probe.y[self.probe.start :],
                        pred,
                        self.probe.predict(other["features"]),
                        self.probe.time,
                        self.probe.eval_weight,
                    )

                gap = challenger["tune_ap"] - short["tune_ap"]
                # The smaller model must still deliver at least 90% of the
                # observed gain and clear the same multiplicity-adjusted test.
                if gap <= min(se, 0.1 * delta):
                    increase = short["tune_ap"] - previous["tune_ap"]
                    error = paired(previous)
                    if increase > factor * error:
                        self.best = short
                        challenger["advanced"] = False
                        short.update(
                            advance_gain=increase,
                            advance_se=error,
                            advance_threshold=factor * error,
                            advanced=True,
                        )

    def challenge(self, names, alternatives):
        """Compare generated sets with the unchanged incumbent on tuning only."""
        if not names and not alternatives:
            return
        previous = self.best
        if previous is None or not self.probe.valid:
            return
        base = list(previous["features"])
        before = len(self.trials)
        limit = {"light": 1, "medium": 2, "heavy": 4}[self.stage]
        if names:
            self.offer(names[:1], "formula_single")
            self.offer(base + names[:limit], "formula_join")
            if limit > 1:
                self.offer(names[:limit], "formula_compact")
                self.offer(list(dict.fromkeys(names[:limit] + self.shortlist[:3])), "formula_mix")
        # A monotone copy may be a useful replacement, but should never
        # displace the next distinct signal in the shortlist.
        used = set()
        for c, rep in alternatives.items():
            if rep in base and rep not in used and len(used) < limit:
                self.offer([c if x == rep else x for x in base], "group_swap")
                used.add(rep)
        if self.best is previous:
            return
        challenger = self.best
        gain = challenger["tune_ap"] - previous["tune_ap"]
        pred, original = self.probe.predict(challenger["features"]), self.probe.predict(base)
        y = self.probe.y[self.probe.start :]
        w = self.probe.eval_weight
        se = _paired_error(y, pred, original, self.probe.time, w)
        threshold = max(1.0, np.sqrt(2 * np.log(max(1, len(self.trials) - before)))) * se

        def stable(candidate):
            changes = []
            for part in self.probe.groups:
                weights = w[part] if w is not None else None
                changes.append(
                    _metric(y[part], candidate[part], weights)
                    - _metric(y[part], original[part], weights)
                )
            finite = [v for v in changes if np.isfinite(v)]
            return len(finite) >= 2 and np.median(finite) > 0 and changes[-1] >= 0

        passed = bool(
            np.isfinite(threshold)
            and gain > threshold
            and challenger["tune_ap"] > self.probe.score(())[1]
            and stable(pred)
        )
        challenger.update(
            advance_gain=gain, advance_se=se, advance_threshold=threshold, advanced=passed
        )
        if not passed:
            self.best = previous
        elif challenger["method"] == "formula_join":
            # A larger model can clear the paired threshold with a small SE
            # even when an already evaluated subset dominates it on both
            # tuning criteria. Allow simplification, never a new search here.
            smaller = [
                row
                for row in self.trials[:before]
                if row["tune_ap"] >= challenger["tune_ap"]
                and row["score"] >= challenger["score"]
                and set(row["features"]) < set(base)
            ]
            if smaller:
                short = max(smaller, key=lambda row: (row["score"], -row["size"]))
                simple = self.probe.predict(short["features"])
                if stable(simple):
                    self.best = short
                    challenger["advanced"] = False
                    short.update(
                        advance_gain=short["tune_ap"] - previous["tune_ap"],
                        advance_se=_paired_error(y, simple, original, self.probe.time, w),
                        advance_threshold=0.0,
                        advanced=True,
                    )

    def _explore(self, shortlist, limit):
        """Only full-budget fits can enter trials or become the incumbent."""
        from .auto_preview import promote

        for strategy, budget in (("stochastic", 12), ("pareto", 20)):
            if strategy == "pareto" and self.search_mode == "adaptive":
                promoted = promote(self, shortlist, limit, budget)
                if promoted is not None:
                    for names in promoted:
                        self.offer(names, strategy)
                    continue
            cost_search(
                shortlist,
                lambda names, strategy=strategy: self.offer(names, strategy),
                strategy=strategy,
                top_k=limit,
                search_budget=budget,
                random_state=42,
            )

    def _proposals(self, stage, new):
        self.stage = stage
        if not new and not self.shortlist:
            return
        start = len(self.orders)
        methods = ["mi", "anova"]
        basic = self.rank(new, methods)
        extra = []
        for label, order in self.horizons.get(stage, []):
            self.orders.append((label, order))
            self.offer(order[:1], label)
            extra.append(order)
        if len(extra) > 1:
            self.offer(_mix(extra, len(extra)), "cross_horizon")
        pool = _mix(basic + extra + [self.shortlist], 36)
        if not pool:
            return
        more = []
        if stage != "light" and len(pool) > 1:
            selectors = ["mrmr", "extra_trees"]
            if stage == "heavy":
                selectors += ["jmi", "pair_mi", "sklearn_mi"]
            more = self.rank(pool, selectors)

        consensus = _mix(more + basic + extra + [self.shortlist], 32)
        self.shortlist = consensus
        limit = min(12, len(consensus), max(4, round(np.sqrt(len(consensus)) * 1.7)))
        # Singleton, consensus, top-k and an unscreened guard for narrow tables.
        for method, names in self.orders[start:]:
            self.offer(names[:limit], method)
        if stage == "light":
            combined = list(dict.fromkeys(c for order in basic for c in order[:4]))
            self.offer(combined, "mi+anova")
            self.anchor = next(row for row in self.trials if set(row["features"]) == set(combined))
        self.offer(consensus[:1], "single")
        if len(consensus) >= 3:
            self.offer(consensus[:3], "compact")
        self.offer(consensus[:limit], "combined")
        if len(pool) <= 12:
            self.offer(pool, "all")
        if not self.probe.valid or stage == "light":
            return
        for order in basic[:1]:
            self.offer(order[:1], "new_single")
            self.offer(order[:3], "new_compact")
        if self.best is not None:
            carried = list(self.best["features"])
            self.offer(_mix([carried, consensus], limit), "joint")
        for k in (2, 3, 8):
            if k <= len(consensus):
                self.offer(consensus[:k], "prefix")
        if stage == "heavy":
            if self.stop_expansion:
                self.search_budget = 0
                return
            if self.specialists:
                self.offer(self.specialists, "replicated_xi")
                if self.best is not None:
                    self.offer(
                        _mix([self.specialists, list(self.best["features"])], limit), "joint_xi"
                    )
            # The shortlist is capped independently of the number of raw columns.
            shortlist = consensus[:16]
            self._explore(shortlist, limit)
            if self.best is not None:
                # Backward elimination only sees the tuning outcomes.
                for c in reversed(self.best["features"]):
                    self.offer([v for v in self.best["features"] if v != c], "prune")


def audit(
    values,
    y,
    b,
    chosen,
    budget,
    time=None,
    *,
    weights=None,
    threads=2,
    on_unconfirmed="warn",
    contest=None,
):
    """Audit a single locked proposal. Uncertainty uses a delete-block jackknife."""
    start = b if contest is None else contest.a
    clock = None if time is None else time[b:]
    model = _Probe(
        values, y, start, len(y), budget, None if time is None else time[start:], weights
    )
    audit_weights = None if weights is None else weights[b:]
    replay = None
    metric = "ap" if len(np.unique(y[:b])) == 2 else "macro_ap"
    baseline = actual = se = margin = np.nan
    reason = "no_candidates" if not chosen else "insufficient_classes"
    confirmed = False
    if (
        chosen
        and contest is not None
        and contest.prediction is not None
        and len(np.unique(y[b:])) < 2
    ):
        with threadpool_limits(limits=threads):
            replay = model.predict(chosen)
    elif chosen and model.valid:
        with threadpool_limits(limits=threads):
            truth = y[b:]
            ref = model.predict(())[b - start :]
            replay = model.predict(chosen)
            p = replay[b - start :]
            baseline = _metric(truth, ref, audit_weights)
            actual = _metric(truth, p, audit_weights)
            se = _paired_error(truth, p, ref, clock, audit_weights)
            reason = "insufficient_blocks"
            if np.isfinite(se):
                margin = actual - baseline - 1.64 * se
                confirmed = bool(margin > 0)
                reason = (
                    "accepted"
                    if confirmed
                    else "no_gain"
                    if actual <= baseline
                    else "unstable_gain"
                )
    if contest is not None:
        failure = contest.audit(y[b:], replay)
        if chosen and failure:
            confirmed = False
            reason = failure
    if not confirmed and on_unconfirmed == "raise":
        raise ValueError(f"Automatic proposal is unconfirmed ({reason}). Validate on new data.")
    if chosen and not confirmed:
        warnings.warn(
            f"Automatic proposal is unconfirmed ({reason}). Validate it on new data.",
            UnconfirmedSelectionWarning,
            stacklevel=3,
        )
    return pd.DataFrame(
        [
            dict(
                metric=metric,
                features=tuple(chosen),
                baseline=baseline,
                score=actual,
                gain=actual - baseline,
                block_se=se,
                margin=margin,
                confirmed=confirmed,
                fallback=bool(chosen and not confirmed),
                decision="confirmed" if confirmed else "provisional" if chosen else "empty",
                reason=reason,
                n_rows=len(y) - b,
            )
        ]
    )
