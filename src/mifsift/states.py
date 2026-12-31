"""Supervised selection of frozen Markov, hidden-state and shapelet features."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import chain
from urllib.parse import quote

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .devices import describe, row_workers
from .discovery import DiscoveryScorer, target_proxy
from .history import _cells
from .pattern_plan import layout
from .patterns import _check_frame, _list, _rank, _training
from .sequence_plan import Source, _windows, sources_for
from .sequences import _fingerprint
from .state_models import (
    alphabet,
    fit_hidden,
    fit_markov,
    hidden_features,
    markov_features,
    samples,
    shapelet_distance,
    shapelets,
)

_METHODS = ("markov", "hmm", "shapelets")


def _hist(frame, source, categorical, context):
    """Keep actual string tokens while reusing the checked numeric history layout."""
    name = source.column
    if name not in frame or (context is not None and name not in context):
        raise ValueError(f"Missing history source {name!r}")
    if not categorical:
        return source.build(frame, context)
    if source.entity is not None:
        h = layout(frame, source.entity, source.time, context)
        raw = frame[name].to_numpy(object)
        if context is not None:
            raw = np.concatenate((context[name].to_numpy(object), raw))
        return replace(h, values=raw[h._perm])
    arrays = list(_cells(frame[name], name=name, reverse=source.order == "newest_first"))
    raw = np.fromiter(chain.from_iterable(arrays), dtype=object)
    # A lightweight numeric placeholder delegates lengths, alignment, cutoff
    # and time-zone checks to the same implementation as numeric histories.
    stub = frame.copy(deep=False)
    stub[name] = [np.broadcast_to(np.int8(0), len(a)) for a in arrays]
    h = source.build(stub, context)
    return replace(h, values=raw)


def _check(params, data):
    _check_frame(data)
    for name, low, high in (
        ("budget", 1, None),
        ("min_support", 1, None),
        ("n_states", 2, 12),
        ("n_iter", 1, 100),
        ("max_symbols", 3, 256),
        ("max_train_events", 1, None),
        ("max_history", 1, 4096),
    ):
        value = getattr(params, name)
        if type(value) is not int or value < low or (high is not None and value > high):
            raise ValueError(f"Invalid {name}, expected a positive integer in range")
    if params.top_k is not None and (type(params.top_k) is not int or params.top_k < 1):
        raise ValueError("top_k must be a positive integer or None")
    lengths = params.shapelet_lengths
    if (
        not isinstance(lengths, (tuple, list))
        or not lengths
        or any(type(v) is not int or not 3 <= v <= 64 for v in lengths)
        or len(set(lengths)) != len(lengths)
    ):
        raise ValueError("shapelet_lengths must contain distinct integers from 3 to 64")
    if params.order not in ("oldest_first", "newest_first"):
        raise ValueError("Unknown history order")
    events = _list(params.events, "events")
    values = _list(params.values, "values")
    if not (events or values) or set(events) & set(values):
        raise ValueError("Supply disjoint events and/or values")
    if isinstance(params.method, str) and params.method == "auto":
        methods = list(_METHODS if values else _METHODS[:2])
    else:
        methods = _list(params.method, "method", _METHODS)
    if not methods or ("shapelets" in methods and not values):
        raise ValueError("Supply numeric values for shapelets and choose a method")
    if params.entity is not None and (params.time is None or params.timestamps is not None):
        raise ValueError("Long histories require entity and time, without timestamps")
    if params.timestamps is not None and params.time is None:
        raise ValueError("Array timestamps require time")
    if params.time is not None and params.time == params.entity:
        raise ValueError("Use distinct entity and time")
    sources = sources_for(
        data, events + values, params.entity, params.time, params.timestamps, params.order, None
    )
    keys = {v for s in sources for v in (s.time, s.entity, s.timestamps) if v is not None}
    if keys.intersection(events + values) or (
        params.time is not None and any(s.timestamps == params.time for s in sources)
    ):
        raise ValueError("Use distinct timestamps, time and history columns")
    requests = [
        (s, s.column in events, m)
        for m in methods
        for s in sources
        if m != "shapelets" or s.column in values
    ]
    return requests, keys, set(values)


def _bounds(history, window, cap):
    lo, hi = history.bounds(window)
    return np.maximum(lo, hi - cap), hi


@dataclass(frozen=True)
class _Bank:
    source: Source
    categorical: bool
    method: str
    alphabet: object
    model: object
    features: tuple
    train_events: int


def _calibrate(params, request, history, rows, y, budget, rng):
    source, categorical, method = request
    grid = params.windows
    if isinstance(grid, str) and grid == "auto":
        grid = (5, 10, 20)
    windows = _windows(history, grid, rows)
    if len(windows) > 64:
        raise ValueError("Use at most 64 distinct windows")
    if not history.timed and any(isinstance(w, str) for w in windows):
        raise ValueError("Duration windows require timestamps")
    if method == "shapelets":
        features = []
        for i, window in enumerate(windows[:budget]):
            limit = budget // len(windows) + int(i < budget % len(windows))
            lo, hi = _bounds(history, window, params.max_history)
            bank = shapelets(history, lo, hi, rows, y, params.shapelet_lengths, limit, rng)
            for j, template in enumerate(bank):
                features.append((window, f"rms_{len(template)}_{j}", template))
        return _Bank(source, categorical, method, None, None, tuple(features), 0)
    positions = samples(history, rows, params.max_train_events, rng)
    if not positions:
        return None
    sample = history.values[np.concatenate(positions)]
    symbols = alphabet(sample, categorical, params.max_symbols)
    codes = symbols.encode(sample)
    runs = np.split(codes, np.cumsum([len(pos) for pos in positions[:-1]], dtype=np.intp))
    if method == "markov":
        model = fit_markov(runs, symbols.size)
        names = ("last_surprisal", "mean_surprisal", "next_entropy", "switch_rate")
    else:
        model = fit_hidden(runs, symbols.size, params.n_states, params.n_iter, rng)
        names = (
            "state_0",
            "last_surprisal",
            "mean_surprisal",
            "state_entropy",
            *(f"state_{i}" for i in range(1, params.n_states)),
        )
    # The last transition and next-step entropy repeat across all count
    # windows that cover two events. Reserve the budget for distinct features.
    features = tuple(
        (w, name, None)
        for name in names
        for w in windows
        if not (
            method == "markov"
            and name in ("last_surprisal", "next_entropy")
            and isinstance(w, int)
            and w != max(v for v in windows if isinstance(v, int))
        )
    )[:budget]
    return _Bank(source, categorical, method, symbols, model, features, len(sample))


def _name(bank, window, agg):
    horizon = "all" if window is None else str(window)
    return f"{bank.method}__{quote(bank.source.column, safe='')}__{agg}__{horizon}"


def _retained_banks(banks, names):
    keep = set(names)
    for bank in banks:
        features = tuple(f for f in bank.features if _name(bank, f[0], f[1]) in keep)
        if features:
            yield replace(bank, features=features)


def _materialize(history, bank, cap):
    by_window = {}
    for window, agg, template in bank.features:
        by_window.setdefault(window, []).append((agg, template))
    if bank.alphabet is not None:
        codes = bank.alphabet.encode(history.values)
    for window, requested in by_window.items():
        lo, hi = _bounds(history, window, cap)
        if bank.method == "markov":
            columns = markov_features(codes, bank.model, lo, hi)
        elif bank.method == "hmm":
            columns = hidden_features(codes, bank.model, lo, hi)
        for agg, template in requested:
            x = (
                shapelet_distance(history, lo, hi, template)
                if template is not None
                else columns[agg]
            )
            yield _name(bank, window, agg), x, window, agg, template


class StateSelector(TransformerMixin, BaseEstimator):
    """Rank history features from fitted Markov chains, categorical HMMs and shapelets.

    Use events for symbols and values for numeric sequences. With no entity, each
    input cell is a separate past history. See docs/STATES.md for bounded windows,
    calibration, validation and delayed-label semantics.
    """

    def __init__(
        self,
        *,
        entity=None,
        time=None,
        events=None,
        values=None,
        method="auto",
        windows=(5, 10, 20),
        budget=32,
        top_k=5,
        random_state=42,
        timestamps=None,
        order="oldest_first",
        n_states=3,
        n_iter=8,
        max_symbols=32,
        max_train_events=50000,
        max_history=128,
        shapelet_lengths=(3, 5),
        min_support=2,
        score="auto",
        baseline=None,
        baseline_kind="logit",
        conditional=None,
        positive_label=None,
        config=None,
        device="auto",
    ):
        self.entity = entity
        self.time = time
        self.events = events
        self.values = values
        self.method = method
        self.windows = windows
        self.budget = budget
        self.top_k = top_k
        self.random_state = random_state
        self.timestamps = timestamps
        self.order = order
        self.n_states = n_states
        self.n_iter = n_iter
        self.max_symbols = max_symbols
        self.max_train_events = max_train_events
        self.max_history = max_history
        self.shapelet_lengths = shapelet_lengths
        self.min_support = min_support
        self.score = score
        self.baseline = baseline
        self.baseline_kind = baseline_kind
        self.conditional = conditional
        self.positive_label = positive_label
        self.config = config
        self.device = device

    @row_workers
    def fit(self, X, y, *, baseline=None, as_of=None, label_available_at=None, label_delay=None):
        """Calibrate on training histories and score columns on available labels only."""
        for attr in list(vars(self)):
            if attr.endswith("_"):
                delattr(self, attr)
        requests, keys, numeric = _check(self, X)
        if self.baseline is not None and baseline is not None:
            raise ValueError("Supply baseline only once")
        if as_of is not None and self.time is None:
            raise ValueError("as_of requires a time column")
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
        cols = {source.column for source, _, _ in requests} | keys
        given = set(scorer.data.given)
        if cols & (scorer.reserved - given) or label_available_at in cols | given:
            raise ValueError(
                "Target, baseline and label release metadata cannot be history sources"
            )
        for name in (cols if self.entity is not None else set()) | given:
            if target_proxy(train[name], scorer.y, numeric=name in numeric):
                raise ValueError("History columns must not be copies of the target")
        rng = np.random.default_rng(self.random_state)
        records, banks = [], []
        remaining = self.budget
        for i, request in enumerate(requests):
            if not remaining:
                break
            source, categorical, method = request
            count = len(requests) - i
            limit = (remaining + count - 1) // count
            history = _hist(frame, source, categorical, None)
            bank = _calibrate(self, request, history, rows, scorer.y, limit, rng)
            if bank is None or not bank.features:
                continue
            banks.append(bank)
            remaining -= len(bank.features)
            for name, x, window, agg, template in _materialize(history, bank, self.max_history):
                if len(rows) != len(frame):
                    x = x[rows]
                result = scorer.evaluate(x, complexity=np.log(self.budget))
                kind = "shapelet" if template is not None else method
                label = f"{kind} · {agg}"
                horizon = "past" if window is None else f"last {window}"
                records.append(
                    dict(
                        **result,
                        **describe(scorer.device),
                        feature=name,
                        kind=kind,
                        description=f"{source.column} · {label} · {horizon} (cap {self.max_history})",
                        support_label="finite",
                        method=scorer.method,
                        n_scored=scorer.n,
                        source=source.column,
                        aggregation=agg,
                        window=window,
                        offset=0,
                        pattern=(),
                        distill=label,
                        train_events=bank.train_events,
                        max_history=self.max_history,
                        template=tuple(template) if template is not None else (),
                        _digest=_fingerprint(x),
                        _constant=np.isnan(x).all() or bool(np.all(x == x[0])),
                    )
                )
        report = _rank(records, self.top_k, self.min_support)
        chosen = report.loc[report.selected.astype(bool), "feature"].tolist()
        self._banks_ = tuple(_retained_banks(banks, chosen))
        self._cap_ = self.max_history
        self._keys_ = (self.entity, self.time)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object).copy()
        self.n_features_in_ = X.shape[1]
        self.selected_features_ = chosen
        self.report_ = report
        return self

    def transform(self, X, context=None):
        """Apply frozen recipes. Provide any earlier journal as explicit context."""
        check_is_fitted(self, "_banks_")
        _check_frame(X)
        entity, time = self._keys_
        if entity is None and context is not None:
            raise ValueError("Array histories cannot use context")
        if entity is not None and not self._banks_:
            layout(X, entity, time, context)
        output = {}
        for bank in self._banks_:
            history = _hist(X, bank.source, bank.categorical, context)
            for name, x, _, _, _ in _materialize(history, bank, self._cap_):
                output[name] = x
        return pd.DataFrame(
            {name: output[name] for name in self.selected_features_}, index=X.index, copy=False
        )

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "_banks_")
        if input_features is not None and not np.array_equal(
            input_features, self.feature_names_in_
        ):
            raise ValueError("input_features must match feature_names_in_")
        return np.asarray(self.selected_features_, dtype=object)


def discover_states(
    data, target, *, as_of=None, label_available_at=None, label_delay=None, baseline=None, **kwargs
):
    """Fit and return a StateSelector with a ranked report and frozen recipes."""
    return StateSelector(**kwargs).fit(
        data,
        target,
        as_of=as_of,
        label_available_at=label_available_at,
        label_delay=label_delay,
        baseline=baseline,
    )
