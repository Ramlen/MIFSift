"""Discover strictly historical features on independent bipartite event graphs."""

from __future__ import annotations

from collections import defaultdict
from urllib.parse import quote

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from ._graph_stream import RISK, STRUCTURE, Stream
from .devices import describe, row_workers
from .discovery import DiscoveryScorer, target_proxy
from .patterns import _check_frame, _list, _rank, _training
from .sequence_plan import _duration
from .sequences import _fingerprint

_DEFAULT = ("1d", "7d")


def _windows(windows):
    if windows is None or isinstance(windows, str):
        windows = _DEFAULT if windows == "auto" else [windows]
    if not isinstance(windows, (tuple, list, np.ndarray, pd.Index)):
        raise ValueError("windows must be durations or None")
    result = {}
    for value in windows:
        duration = None if value is None else _duration(value)
        result.setdefault(duration, value)
    if not 1 <= len(result) <= 32:
        raise ValueError("Choose 1 to 32 distinct windows")
    return tuple(result.values())


def _validate(selector, frame, as_of):
    _check_frame(frame)
    p = selector
    for key in ("max_neighbors", "min_support", "top_k"):
        value = getattr(p, key)
        if key == "top_k" and value is None:
            continue
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    links = _list(p.links, "links")
    keys = _list([p.entity, p.time, *links], "graph keys")
    if not links or not set(keys) <= set(frame):
        raise ValueError("Supply distinct entity, time and links columns")
    risk = p.risk_label
    available = p.label_available_at
    if risk is not None and available is None:
        raise ValueError("risk_label requires an explicit label_available_at column")
    if available is not None and risk is None and as_of is None:
        raise ValueError("label_available_at requires risk_label or as_of")
    auxiliary = _list([v for v in (risk, available) if v is not None], "graph label metadata")
    if not set(auxiliary) <= set(frame) or set(auxiliary) & set(keys):
        raise ValueError("Graph label columns must exist and be distinct from graph keys")
    possible = (*STRUCTURE, *RISK) if risk is not None else STRUCTURE
    if isinstance(p.aggregations, str) and p.aggregations == "auto":
        metrics = list(possible)
    else:
        metrics = _list(p.aggregations, "aggregations", possible)
    if not metrics:
        raise ValueError("Choose graph aggregations")
    return links, _windows(p.windows), metrics


def _name(link, metric, window):
    return f"graph__{quote(link, safe='')}__{metric}__{window or 'all'}"


class GraphSelector(TransformerMixin, BaseEstimator):
    """Select temporal features for transactions between an entity and several link types.

    Each link column defines a separate bipartite graph. Counts, distinct degrees,
    shared neighbors and strictly increasing three-edge paths use only earlier
    transactions. A duration includes the left boundary and excludes the current
    instant. None uses the available past. max_neighbors caps each endpoint of
    indirect searches, ordered by most recent activity.

    Risk propagation requires both risk_label (an explicit copy of the outcome
    column or the target column itself) and label_available_at. Only outcomes
    released strictly before the query enter the graph. The transform input may
    omit labels. In that case only labeled context can update risk. No graph,
    training rows or outcome vectors are retained by fit. See docs/GRAPHS.md.
    """

    def __init__(
        self,
        *,
        entity,
        time,
        links,
        windows=_DEFAULT,
        aggregations="auto",
        max_neighbors=32,
        min_support=2,
        top_k=6,
        risk_label=None,
        label_available_at=None,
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
        self.links = links
        self.windows = windows
        self.aggregations = aggregations
        self.max_neighbors = max_neighbors
        self.min_support = min_support
        self.top_k = top_k
        self.risk_label = risk_label
        self.label_available_at = label_available_at
        self.conditional = conditional
        self.baseline = baseline
        self.baseline_kind = baseline_kind
        self.score = score
        self.device = device
        self.positive_label = positive_label
        self.random_state = random_state
        self.config = config

    @row_workers
    def fit(self, X, y, *, baseline=None, as_of=None):
        """Fit the ranking. With as_of, purge events and labels at or after the cutoff."""
        for attr in list(vars(self)):
            if attr.endswith("_"):
                delattr(self, attr)
        links, windows, metrics = _validate(self, X, as_of)
        if baseline is not None and self.baseline is not None:
            raise ValueError("Pass baseline only once")
        history, train, target, base, rows = _training(
            X,
            self.time,
            y,
            self.baseline if baseline is None else baseline,
            as_of,
            self.label_available_at if as_of is not None else None,
            None,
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
        given = set(scorer.data.given)
        sources = {self.entity, self.time, *links}
        if sources & (scorer.reserved - given) or given & {
            self.risk_label,
            self.label_available_at,
        }:
            raise ValueError("Target, baseline and label metadata cannot be graph inputs")
        for name in sources | given:
            if target_proxy(train[name], scorer.y):
                raise ValueError("Graph inputs must not be copies of the target")
        risk = None
        if set(RISK).intersection(metrics):
            labels = scorer.data.labels
            if not np.array_equal(pd.Index(labels).get_indexer(train[self.risk_label]), scorer.y):
                raise ValueError("risk_label must contain the target labels on the scoring rows")
            risk = self.risk_label, self.label_available_at, tuple(labels)
        stream = Stream(history, None, self.entity, self.time, risk)
        records = []
        penalty = np.log(len(links) * len(metrics) * len(windows))
        for link in links:
            requests = dict.fromkeys(windows, metrics)
            for window, metric, x in stream.columns(link, requests, self.max_neighbors):
                if len(rows) != len(history):
                    x = x[rows]
                result = scorer.evaluate(x, complexity=penalty)
                title = f"{metric} · {window or 'all'}"
                records.append(
                    dict(
                        feature=_name(link, metric, window),
                        kind="graph",
                        source=link,
                        aggregation=metric,
                        window=window,
                        distill=title,
                        description=f"{self.entity} → {link} · {title}",
                        method=scorer.method,
                        n_scored=scorer.n,
                        offset=0,
                        pattern=(),
                        active_rows=int(np.count_nonzero(x > 0)),
                        _constant=bool(np.isnan(x).all() or np.all(x == x[0])),
                        _digest=_fingerprint(x),
                        **describe(scorer.device),
                        **result,
                    )
                )
        report = _rank(records, self.top_k, self.min_support).drop(columns=["offset", "pattern"])
        report.attrs.update(
            max_neighbors=self.max_neighbors,
            mifsift=dict(
                n_rows=scorer.n, prevalence=scorer.rate, positive_label=scorer.data.labels[1]
            ),
        )
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object).copy()
        self.report_ = report
        self.selected_features_ = report.loc[report.selected, "feature"].tolist()
        self._recipes_ = tuple(
            (row.source, None if pd.isna(row.window) else row.window, row.aggregation)
            for row in report[report.selected].itertuples()
        )
        self._keys_ = (self.entity, self.time)
        self._cap_ = self.max_neighbors
        self._risk_ = risk if any(r[2] in RISK for r in self._recipes_) else None
        return self

    def transform(self, X, context=None):
        """Replay selected features in the original row order; context must be strictly older."""
        check_is_fitted(self, "_recipes_")
        _check_frame(X)
        if context is not None:
            _check_frame(context)
        stream = Stream(X, context, *self._keys_, self._risk_)
        requests = defaultdict(dict)
        for link, window, metric in self._recipes_:
            requests[link].setdefault(window, []).append(metric)
        columns = {}
        for link, plan in requests.items():
            for window, metric, x in stream.columns(link, plan, self._cap_):
                columns[_name(link, metric, window)] = x
        return pd.DataFrame(
            {name: columns[name] for name in self.selected_features_}, index=X.index, copy=False
        )

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "_recipes_")
        if input_features is not None and not np.array_equal(
            input_features, self.feature_names_in_
        ):
            raise ValueError("input_features must match feature_names_in_")
        return np.asarray(self.selected_features_, dtype=object)


def discover_graphs(data, target, *, baseline=None, as_of=None, **kwargs):
    """Fit a GraphSelector and return its frozen graph recipes and training report."""
    return GraphSelector(**kwargs).fit(data, target, baseline=baseline, as_of=as_of)
