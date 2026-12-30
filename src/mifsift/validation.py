"""Disjoint discovery, tuning and audit samples for binary recommendations."""

from __future__ import annotations

from copy import copy
from importlib.util import find_spec

import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from .asof import subset_encoding
from .data import _indices
from .devices import cat_device, describe
from .inference import adjusted
from .metrics import ap_only, evaluate
from .models import _cat_frame, _design, _fit, _varies, binary, cat_classifier
from .paired import combine, model_evidence, prepare
from .temporal import periods


def partitions(d, split):
    """User positions are absolute. Unused rows are allowed, for example time gaps."""
    if split is None:
        if d.temporal:
            rows = np.arange(d.n, dtype=np.int32 if d.n < 2**31 else np.int64)
            a, b = 3 * d.n // 5, 4 * d.n // 5
            split = (rows[:a], rows[a:b], rows[b:])
        elif d.groups is None:
            rows = np.arange(d.n, dtype=np.int32 if d.n < 2**31 else np.int64)
            try:
                work, audit = train_test_split(
                    rows, test_size=0.2, stratify=d.y, random_state=d.seed
                )
                screen, tune = train_test_split(
                    work, test_size=0.25, stratify=d.y[work], random_state=d.seed
                )
            except ValueError as exc:
                raise ValueError(
                    "Too few observations for three stratified splits. Supply split explicitly"
                ) from exc
            split = [np.sort(x) for x in (screen, tune, audit)]
        else:
            count = min(5, int(d.groups.max()) + 1, int(np.bincount(d.y).min()))
            if count < 3:
                raise ValueError("Need at least three groups and three examples of each class")
            folds = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=d.seed)
            parts = [va for _, va in folds.split(d.frame, d.y, d.groups)]
            split = (np.sort(np.concatenate(parts[2:])), parts[1], parts[0])
    if len(split) != 3:
        raise ValueError("split must contain three arrays: screen, tune, audit")
    seen = np.zeros(d.n, dtype=bool)
    units = None if d.groups is None else np.zeros(int(d.groups.max()) + 1, bool)
    result = []
    total = 0
    for part in split:
        idx = _indices(part, d.n)
        if d.temporal and (np.any(idx[1:] <= idx[:-1]) or (result and result[-1][-1] >= idx[0])):
            raise ValueError(
                "Temporal encoding needs sorted, chronological screen, tune and audit rows"
            )
        seen[idx] = True
        total += len(idx)
        if int(seen.sum()) != total:
            raise ValueError("Overlapping or duplicate rows in split")
        if units is not None:
            if units[d.groups[idx]].any():
                raise ValueError("Groups overlap across screen, tune and audit")
            units[d.groups[idx]] = True
        if not (0 < d.y[idx].sum() < len(idx)):
            raise ValueError("Each split must contain both classes. Supply split explicitly")
        result.append(idx)
    return tuple(result)


def model_plan(name, device):
    if name not in ("auto", "boost", "catboost"):
        raise ValueError("final_model must be auto, boost or catboost")
    if name == "auto":
        name = "catboost" if find_spec("catboost") is not None else "boost"
    if name == "catboost":
        if find_spec("catboost") is None:
            raise ImportError("Install mifsift[catboost] or set final_model='boost'")
        return name, cat_device(device)
    return name, "cpu"


def stability_parts(d, va, requested):
    """Keep the original validation order or whole groups in disjoint blocks."""
    if requested <= 1:
        return []
    y = d.y[va]
    n = len(y)
    max_parts = min(requested, int(np.bincount(y).min()) // 5)
    order = np.arange(n)
    if d.groups is not None:
        groups = d.groups[va]
        order = np.argsort(groups, kind="stable")
        codes = groups[order]
        starts = np.r_[0, np.flatnonzero(codes[1:] != codes[:-1]) + 1, n]
        max_parts = min(max_parts, len(starts) - 1)
    for count in range(max_parts, 1, -1):
        if d.groups is None:
            parts = np.array_split(order, count)
        else:
            breaks = starts[np.arange(1, count) * (len(starts) - 1) // count]
            parts = np.split(order, breaks)
        if all(np.bincount(y[ids], minlength=2).min() >= 5 for ids in parts):
            return parts
    return []


def _measure(d, metric, rows, prob):
    """The probabilities are already sliced. Labels and context use source positions."""
    if metric == "custom":
        return d.objective.score(d, rows, prob)
    return evaluate(d.y[rows], prob, d.cfg, metric != "logloss")[metric]


class Evaluator:
    """A fixed model family and a fixed split. Cache scalar scores, never candidate predictions."""

    def __init__(self, data, tr, va, model, plan, metric, blocks=1, time_windows=1):
        self.model, self.plan, self.metric = model, plan, metric
        self.source = data
        self.encoders = {}
        self._columns = {}
        self._column_budget = 64 * 1024**2
        self.rows = np.concatenate([tr, va])
        self.tr, self.va = np.arange(len(tr)), np.arange(len(tr), len(self.rows))
        self.validation = np.asarray(va)
        self.y = data.y[va]
        self.offset = None if data.base_margin is None else data.base_margin[self.rows]
        self.cache, self.by_block = {}, {}
        self.parts = stability_parts(data, va, blocks)
        self.windows = periods(data, va, time_windows)
        self.window_scores = {}
        self.weights = np.arange(1, len(self.windows) + 1, dtype=float)
        if self.windows:
            self.weights /= self.weights.sum()
        self.order = {name: i for i, name in enumerate(data.features)}
        self.reference = self.predict(())
        self.base = self._store((), self.reference)

    def canonical(self, names):
        return tuple(sorted(names, key=self.order.__getitem__))

    def predict(self, names):
        # Restrict materialization to the current subset. During tuning the audit rows
        # are never passed to a transformer or a fitted candidate model.
        cols = list(names) if self.offset is not None else self.source.given + list(names)
        d = copy(self.source)
        subset_encoding(self.source, d, self.rows)
        d.n = len(self.rows)
        d.y = self.source.y[self.rows]
        d.groups = None if self.source.groups is None else self.source.groups[self.rows]
        d.base_margin = self.offset
        if callable(d.cfg.cat_metric):
            d.metric_data = {k: v[self.rows] for k, v in self.source.metric_data.items()}
        tr, va = self.tr, self.va
        if self.model == "boost":
            # A column is fitted once per split. Keep only a bounded cache of
            # independent representations, never a cached candidate prediction.
            arrays, mask = [], []
            if self.offset is not None:
                arrays.append(self.offset[:, None].astype(np.float32))
                mask.append(False)
            for col in cols:
                if col in self._columns:
                    values, flags = self._columns[col]
                else:
                    d.frame = self.source.frame[col].iloc[self.rows].to_frame(name=col)
                    values, flags = _design(d, [col], tr, "boost", choices=self.encoders)
                    if values.nbytes <= self._column_budget:
                        self._columns[col] = (values, flags)
                        self._column_budget -= values.nbytes
                arrays.append(values)
                mask.extend(flags)
            if not arrays:
                return binary(np.full(len(va), d.y[tr].mean()))
            x = arrays[0] if len(arrays) == 1 else np.column_stack(arrays)
            return _fit(d, tr, va, (x, mask), "boost", predict_train=False)[1]
        from catboost import Pool

        d.frame = self.source.subset_frame(self.rows, cols)
        frame = _cat_frame(d, cols)
        if not cols or not _varies(frame, tr):
            if self.offset is not None:
                return binary(expit(self.offset[va]))
            return binary(np.full(len(va), d.y[tr].mean()))
        train = Pool(
            frame.iloc[tr],
            label=d.y[tr],
            cat_features=[i for i, c in enumerate(cols) if c in d.cats],
            baseline=None if self.offset is None else self.offset[tr],
            thread_count=d.cfg.threads,
        )
        clf = cat_classifier(d, self.plan, initial=self.offset is None).fit(train)
        raw = clf.predict(
            frame.iloc[va], prediction_type="RawFormulaVal", thread_count=d.cfg.threads
        )
        if self.offset is not None:
            raw = raw + self.offset[va]
        return binary(expit(raw))

    def measure(self, prob, idx=None):
        if idx is not None:
            prob = prob[idx]
        if self.metric == "ap":
            # Avoid computing unused curves on every block and subset.
            return ap_only(self.y if idx is None else self.y[idx], prob[:, 1])
        rows = self.validation if idx is None else self.validation[idx]
        return _measure(self.source, self.metric, rows, prob)

    def _store(self, key, prob):
        self.by_block[key] = np.array([self.measure(prob, idx) for idx in self.parts])
        if self.windows:
            scores = np.array([self.measure(prob, w) for w in self.windows])
            self.window_scores[key] = scores
            self.cache[key] = float(self.weights @ scores)
        else:
            self.cache[key] = self.measure(prob)
        return self.cache[key]

    def window_gains(self, names):
        if not self.windows:
            return (self.delta(names),)
        values = self.source.objective.delta(
            self.window_scores[()], self.window_scores[self.canonical(names)]
        )
        return tuple(float(x) for x in values)

    def spread(self, full, reduced):
        if not self.parts:
            return 0.0
        diff = self.by_block[self.canonical(full)] - self.by_block[self.canonical(reduced)]
        return float(diff.std(ddof=1) / np.sqrt(len(diff)))

    def score(self, names):
        key = self.canonical(names)
        if key not in self.cache:
            self._store(key, self.predict(key))
        return self.cache[key]

    def delta(self, names, base=()):
        before, after = self.score(base), self.score(names)
        return self.source.objective.delta(before, after)


def _ap_without_blocks(y, scores, blocks):
    """AP on each delete-one-block complement using one sort, including ties."""
    _, ids = np.unique(-scores, return_inverse=True)
    total = np.bincount(ids)
    pos = np.bincount(ids, weights=y, minlength=len(total))
    results = []
    for dropped in blocks:
        count = total - np.bincount(ids[dropped], minlength=len(total))
        hits = pos - np.bincount(ids[dropped], weights=y[dropped], minlength=len(total))
        support = hits.sum()
        if support == 0 or support == count.sum():
            return None
        precision = hits.cumsum() / np.maximum(count.cumsum(), 1)
        results.append(np.sum(precision * hits) / support)
    return np.asarray(results)


def _quick_check(row, d, audit, reference, actual):
    """A stability rule for a single frozen proposal. No search on the audit sample."""
    row.update(quick=True, quick_rejected=False, quick_reason=row["status"], quick_blocks=0)
    if row["status"] == "empty":
        return
    row["quick_rejected"] = True
    if row["gain"] <= 0:
        return
    if row.get("gain_vs_frozen", 1) <= 0:
        row["quick_reason"] = "no_gain_vs_frozen"
        return
    if d.groups is None:
        blocks = np.array_split(np.arange(len(audit)), min(10, len(audit)))
    else:
        _, ids = np.unique(d.groups[audit], return_inverse=True)
        order = np.argsort(ids, kind="stable")
        sizes = np.bincount(ids)
        bounds = np.arange(1, min(10, len(sizes))) * len(sizes) // min(10, len(sizes))
        blocks = np.split(order, sizes.cumsum()[bounds - 1])
    row.update(quick_blocks=len(blocks), quick_reason="insufficient_blocks")
    if len(blocks) < 2:
        return
    y = d.y[audit]
    if row["metric"] != "ap":
        positives = y.sum()
        for dropped in blocks:
            remaining = positives - y[dropped].sum()
            if remaining == 0 or remaining == len(y) - len(dropped):
                return

    def leave_out(prob):
        if row["metric"] == "ap":
            return _ap_without_blocks(y, prob[:, 1], blocks)
        # Re-evaluate the exact objective on every complement. Ranking metrics
        # and callbacks need not be additive, even over disjoint blocks.
        keep = np.ones(len(y), dtype=bool)
        scores = []
        for dropped in blocks:
            keep[dropped] = False
            scores.append(_measure(d, row["metric"], audit[keep], prob[keep]))
            keep[dropped] = True
        return np.asarray(scores)

    full = leave_out(actual)
    if full is None:
        return
    baselines = [("gain", reference)]
    if d.base_margin is not None:
        baselines.append(("gain_vs_frozen", binary(expit(d.base_margin[audit]))))
    margins = []
    for name, scores in baselines:
        gains = d.objective.delta(leave_out(scores), full)
        se = float(gains.std() * np.sqrt(len(blocks) - 1))
        row[name + "_block_se"] = se
        margins.append(row[name] - 1.64 * se)
    row["quick_margin"] = min(margins)
    row["quick_rejected"] = min(margins) <= 0
    row["quick_reason"] = "unstable_gain" if row["quick_rejected"] else "accepted"


def audit_fixed(d, train, audit, selected, model, plan, metric, *, quick=False):
    """Only the locked proposal and baseline get evaluated on the audit partition."""
    check = Evaluator(d, train, audit, model, plan, metric)
    actual = check.predict(check.canonical(selected)) if selected else check.reference
    before, after = check.base, check.measure(actual)
    delta = d.objective.delta(before, after)
    row = dict(
        model=model,
        metric=metric,
        baseline=before,
        score=after,
        gain=delta,
        status="empty" if not selected else "improved" if delta > 0 else "no_gain",
        features=tuple(selected),
        n_train=len(train),
        n_scored=len(audit),
        positives=int(check.y.sum()),
        **describe(plan),
    )
    if check.encoders:
        row["encoders"] = {c: spec[0] for c, spec in check.encoders.items()}
    if d.base_margin is not None:
        frozen = check.measure(binary(expit(d.base_margin[audit])))
        row.update(frozen_score=frozen, gain_vs_frozen=d.objective.delta(frozen, after))
    if quick:
        _quick_check(row, d, audit, check.reference, actual)
    if d.infer:
        d.cv = [(train, audit)]
        prepare(d)
        fold = model_evidence(d, audit, [check.reference], actual, {metric})[metric]
        row.update(combine(d, [fold], [delta], metric))
        adjusted(d, [row])
    return row
