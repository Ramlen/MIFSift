"""Supervised search over ordered categorical histories and displaced numeric intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .data import Config, _names
from .devices import describe, row_workers
from .discovery import DiscoveryScorer, target_proxy
from .history import _check_zone, time_ns
from .pattern_events import Limits
from .pattern_plan import layout, materialize, plan
from .sequence_features import AGGREGATIONS
from .sequence_labels import _release
from .sequence_plan import _windows
from .sequences import _fingerprint

_METHODS = ("patterns", "intervals")
_FEATURES = ("presence", "count", "recency")
_DEFAULT = ("mean", "min", "max", "std", "trend", "count")
_REPORT = [
    "feature",
    "rank",
    "score",
    "selected",
    "kind",
    "description",
    "support",
    "positives",
    "method",
    "metric",
    "source",
    "aggregation",
    "window",
    "offset",
    "pattern",
    "distill",
    "reason",
]


def _check_frame(frame):
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique or not len(frame):
        raise ValueError("Expected a nonempty DataFrame with unique column names")


def _list(values, name, choices=None):
    if values is not None and not isinstance(values, (list, tuple, str, np.ndarray, pd.Index)):
        raise ValueError(f"{name} must be a name or sequence of names")
    keys = _names(values)
    if not all(isinstance(s, str) and s and (choices is None or s in choices) for s in keys) or len(
        set(keys)
    ) != len(keys):
        raise ValueError(f"Unknown, empty or duplicate names in {name}")
    return keys


def _validate(selector, frame):
    p = selector
    _check_frame(frame)
    if p.config is not None and not isinstance(p.config, Config):
        raise ValueError("config must be a Config")
    for name in ("budget", "min_support", "max_length"):
        if type(getattr(p, name)) is not int or getattr(p, name) < 1:
            raise ValueError(f"{name} must be a positive integer")
    if p.top_k is not None and (type(p.top_k) is not int or p.top_k < 1):
        raise ValueError("top_k must be a positive integer or None")
    if not 2 <= p.max_length <= 16:
        raise ValueError("max_length must be in [2,16]")
    events = _list(p.events, "events")
    values = _list(p.values, "values")
    if isinstance(p.method, str) and p.method == "auto":
        methods = (["patterns"] if events else []) + (["intervals"] if values else [])
    else:
        methods = _list(p.method, "method", _METHODS)
    if (
        not methods
        or ("patterns" in methods and not events)
        or ("intervals" in methods and not values)
    ):
        raise ValueError("Supply events for patterns and values for intervals")
    if "patterns" not in methods:
        events = []
    if "intervals" not in methods:
        values = []
    keys = _list([p.entity, p.time], "entity and time")
    missing = set([*events, *values, *keys]) - set(frame.columns)
    if missing or set(keys).intersection(events + values):
        raise ValueError("Missing or reserved events, values, entity or time column")
    features = _list(p.pattern_features, "pattern_features", _FEATURES)
    aggs = _list(p.aggregations, "aggregations", AGGREGATIONS)
    if (events and not features) or (values and not aggs):
        raise ValueError("Choose at least one feature per requested method")
    return events, values, features, aggs


def _slice(value, frame, rows):
    if value is None or isinstance(value, (str, int, np.integer)):
        return value
    if isinstance(value, pd.Series):
        if not value.index.equals(frame.index):
            raise ValueError("Series index must match data.index in order")
        return value.iloc[rows]
    value = np.asarray(value)
    if value.shape != (len(frame),):
        raise ValueError("Expected a vector aligned with the full table")
    return value[rows]


def _training(frame, time, target, baseline, as_of, available, delay):
    """Keep earlier observations in history while purging unknown training labels."""
    if as_of is None:
        if available is not None or delay is not None:
            raise ValueError("Specify as_of with label_available_at or label_delay")
        return frame, frame, target, baseline, np.arange(len(frame))
    if available is not None and delay is not None:
        raise ValueError("Choose label_available_at or label_delay")
    if available is not None and (not isinstance(available, str) or available not in frame):
        raise ValueError("Unknown label_available_at column")
    at, aware = time_ns(frame[time], return_aware=True)
    when, zone = time_ns([as_of], return_aware=True)
    _check_zone(aware, zone)
    past = np.flatnonzero(at < when[0])
    history = frame.iloc[past]
    released = _release(at[past], aware, None if available is None else history[available], delay)
    rows = np.arange(len(past))
    if released is not None:
        rows = rows[(released != pd.NaT.value) & (released < when[0])]
    if not len(rows):
        raise ValueError("No labels available before as_of")
    score_rows = past[rows]
    return (
        history,
        frame.iloc[score_rows],
        _slice(target, frame, score_rows),
        _slice(baseline, frame, score_rows),
        rows,
    )


def _rank(records, top_k, min_support):
    records.sort(key=lambda r: -r["score"])
    seen = set()
    chosen = 0
    for rank, row in enumerate(records, 1):
        key = row.pop("_digest")
        if row.pop("_constant"):
            reason = "constant"
        elif row["support"] < min_support:
            reason = "low_support"
        elif row["score"] <= 0:
            reason = "below_threshold"
        elif key in seen:
            reason = "duplicate"
        elif top_k is not None and chosen >= top_k:
            reason = "outside_top_k"
        else:
            reason = "selected"
            seen.add(key)
            chosen += 1
        row.update(rank=rank, selected=reason == "selected", reason=reason)
    if not records:
        return pd.DataFrame(columns=_REPORT).astype({"selected": bool, "rank": int, "score": float})
    table = pd.DataFrame.from_records(records)
    return table.loc[:, _REPORT + [c for c in table if c not in _REPORT]]


class PatternSelector(TransformerMixin, BaseEstimator):
    """Find predictive event sequences and intervals in a long event table.

    Use events for discrete columns and values for numeric columns. The
    supervised search uses training data only. Evaluate its predictions on a
    separate later period. See docs/PATTERNS.md for timing and count semantics.
    """

    def __init__(
        self,
        *,
        entity,
        time,
        events=None,
        values=None,
        method="auto",
        max_length=3,
        max_gap=None,
        max_span=None,
        windows="auto",
        aggregations=_DEFAULT,
        pattern_features=_FEATURES,
        min_support=2,
        top_k=10,
        budget=128,
        conditional=None,
        baseline=None,
        baseline_kind="logit",
        score="auto",
        device="auto",
        positive_label=None,
        random_state=42,
        config=None,
    ):
        self.entity = entity
        self.time = time
        self.events = events
        self.values = values
        self.method = method
        self.max_length = max_length
        self.max_gap = max_gap
        self.max_span = max_span
        self.windows = windows
        self.aggregations = aggregations
        self.pattern_features = pattern_features
        self.min_support = min_support
        self.top_k = top_k
        self.budget = budget
        self.conditional = conditional
        self.baseline = baseline
        self.baseline_kind = baseline_kind
        self.score = score
        self.device = device
        self.positive_label = positive_label
        self.random_state = random_state
        self.config = config

    @row_workers
    def fit(self, X, y, *, baseline=None, as_of=None, label_available_at=None, label_delay=None):
        """Learn recipes. With as_of, use only earlier events with available labels."""
        for name in list(vars(self)):
            if name.endswith("_"):
                delattr(self, name)
        events, values, features, aggs = _validate(self, X)
        if self.baseline is not None and baseline is not None:
            raise ValueError("Pass baseline either at construction or in fit")
        base = self.baseline if baseline is None else baseline
        frame, train, target, base, rows = _training(
            X, self.time, y, base, as_of, label_available_at, label_delay
        )
        scorer = DiscoveryScorer(
            train,
            target,
            baseline=base,
            baseline_kind=self.baseline_kind,
            conditional=self.conditional,
            positive_label=self.positive_label,
            score=self.score,
            config=self.config,
            device=self.device,
            random_state=self.random_state,
        )
        sources = {self.entity, self.time, *events, *values}
        forbidden = scorer.reserved - set(scorer.data.given)
        if sources.intersection(forbidden) or label_available_at in sources.union(
            scorer.data.given
        ):
            raise ValueError(
                "Target, baseline and label release metadata cannot be history sources"
            )
        for name in sources.union(scorer.data.given):
            if target_proxy(train[name], scorer.y, numeric=name in values):
                raise ValueError("History columns must not be copies of the target")
        rules = Limits.parse(self.max_gap, self.max_span)
        h = layout(frame, self.entity, self.time)
        grid = self.windows
        if isinstance(grid, str) and grid == "auto":
            grid = [1, 2, 3, 5, 10, 20, 50]
        windows = _windows(h, grid, rows)
        if len(windows) > 64:
            raise ValueError("Use at most 64 window boundaries")
        candidates = plan(
            frame,
            h,
            scorer.y,
            events,
            values,
            windows,
            aggs,
            features,
            rules,
            self.max_length,
            self.budget,
            self.random_state,
            rows,
        )
        batch = scorer.cfg.row_batch_size
        # The observed and expected counts for a pattern describe the
        # rows containing it, even when the score uses recency or frequency.
        rates = None
        if events and scorer.z is not None:
            rates = np.bincount(scorer.z, weights=scorer.y) / np.bincount(scorer.z).clip(min=1)
        records = []
        if len({r.name for r in candidates}) != len(candidates):
            raise ValueError("Ambiguous event labels generated identical pattern names")
        for recipe, x, hit, alphabet in materialize(frame, None, h, candidates, rules, batch):
            if len(rows) != len(frame):
                x = x[rows]
                if hit is not None:
                    hit = hit[rows]
            penalty = np.log(self.budget) + max(0, len(recipe.pattern) - 1) * np.log(
                max(alphabet, 1)
            )
            result = scorer.evaluate(x, binary=recipe.aggregation == "presence", complexity=penalty)
            if hit is not None:
                count = int(hit.sum())
                positives = int(scorer.y[hit].sum())
                result.update(support=count, positives=positives)
                if scorer.method != "bias_scan":
                    expected = (
                        count * scorer.rate if rates is None else float(rates[scorer.z[hit]].sum())
                    )
                    result.update(observed=positives, expected=expected)
            constant = np.isnan(x).all() or bool(np.all(x == x[0]))
            records.append(
                dict(
                    **recipe.describe(),
                    **result,
                    **describe(scorer.device),
                    method=scorer.method,
                    n_scored=scorer.n,
                    _digest=_fingerprint(x),
                    _constant=constant,
                )
            )
        report = _rank(records, self.top_k, self.min_support)
        chosen = report.loc[report.selected.astype(bool), "feature"].tolist()
        recipes = {r.name: r for r in candidates}
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object).copy()
        self.report_ = report
        self.selected_features_ = chosen
        self._batch_ = batch
        self._rules_ = rules
        self._keys_ = (self.entity, self.time)
        self._recipes_ = tuple(recipes[name] for name in chosen)
        return self

    def transform(self, X, context=None):
        """Replay the selected definitions, optionally with strictly earlier context."""
        check_is_fitted(self, "_recipes_")
        _check_frame(X)
        h = layout(X, *self._keys_, context)
        columns = {
            r.name: x
            for r, x, _, _ in materialize(X, context, h, self._recipes_, self._rules_, self._batch_)
        }
        return pd.DataFrame(
            {r.name: columns[r.name] for r in self._recipes_}, index=X.index, copy=False
        )

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "_recipes_")
        if input_features is not None and not np.array_equal(
            input_features, self.feature_names_in_
        ):
            raise ValueError("input_features must match feature_names_in_")
        return np.asarray(self.selected_features_, dtype=object)


def discover_sequences(
    data, target, *, as_of=None, label_available_at=None, label_delay=None, baseline=None, **kwargs
):
    """Return a fitted PatternSelector with its ranked report and frozen recipes."""
    return PatternSelector(**kwargs).fit(
        data,
        target,
        baseline=baseline,
        as_of=as_of,
        label_available_at=label_available_at,
        label_delay=label_delay,
    )
