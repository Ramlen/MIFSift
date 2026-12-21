"""Manual pair diagnostics and supervised removal of interchangeable predictors."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Real

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .api import select
from .auto_schema import numeric
from .auto_search import _metric, _periods, _Probe
from .data import Config, Data, _names
from .dependence import PARTIAL, scan
from .early_sample import Sample
from .history import time_ns
from .memory_guard import guard
from .metrics import evaluate
from .objective import Objective
from .redundancy import _ALL, _DEFAULT, _Check, _groups, _reduce
from .resources import memory_budget
from .sampling import take_rows


def _number(x):
    return isinstance(x, Real) and not isinstance(x, (bool, np.bool_)) and np.isfinite(x)


def _options(method, threshold, vif_threshold, config):
    if isinstance(method, str):
        methods = _DEFAULT if method == "auto" else (method,)
    elif isinstance(method, (list, tuple)):
        methods = tuple(method)
    else:
        raise ValueError("method must be a string or a sequence of names")
    available = _ALL + PARTIAL
    if not methods or any(m not in available for m in methods) or len(set(methods)) != len(methods):
        raise ValueError(f"Choose distinct methods from {available} or 'auto'")
    if not _number(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    if not _number(vif_threshold) or vif_threshold <= 1:
        raise ValueError("vif_threshold must be finite and greater than 1")
    if config is not None and not isinstance(config, Config):
        raise ValueError("config must be a Config")
    cfg = config or Config()
    return cfg, dict(
        methods=methods,
        threshold=threshold,
        vif_threshold=vif_threshold,
        bins=cfg.bins,
        max_categories=cfg.max_categories,
        memory_mb=cfg.pair_memory_mb,
    )


def _input(data, max_rows, random_state):
    if not isinstance(data, pd.DataFrame):
        if hasattr(data, "to_pandas"):
            data = data.to_pandas()
        else:
            array = np.asarray(data)
            if array.ndim != 2:
                raise ValueError("Expected 2D data")
            data = pd.DataFrame(array, copy=False)
    if data.empty or not data.columns.is_unique:
        raise ValueError("Expected nonempty data with unique columns")
    if max_rows is None:
        return data, None
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 2:
        raise ValueError("max_rows must be None or an integer >= 2")
    if len(data) <= max_rows:
        return data, None
    rng = np.random.default_rng(random_state)
    return data, np.sort(rng.choice(len(data), size=max_rows, replace=False))


def dependence_report(
    data,
    features=None,
    *,
    conditional=None,
    method="auto",
    categorical=None,
    threshold=0.95,
    vif_threshold=10.0,
    max_rows=32768,
    random_state=42,
    config=None,
) -> pd.DataFrame:
    """Find strong dependencies between predictors without reading a target.

    Explicitly exclude labels and identifiers from data or list the predictors in features.
    Records contain left, right, method, signed value, strength and component number.
    Read attrs['vif'] and attrs['high_vif'] for multivariate diagnostics, even if
    there are no pairwise hits. Set threshold=0 for all defined pairwise results.
    Conditional columns are omitted from pairs. With controls, auto adds partial
    Pearson and partial Spearman to the usual marginal diagnostics.
    """
    cfg, options = _options(method, threshold, vif_threshold, config)
    frame, rows = _input(data, max_rows, random_state)
    given = _names(conditional)
    if given:
        if method == "auto":
            options["methods"] += PARTIAL
        elif not set(options["methods"]).intersection(PARTIAL):
            raise ValueError("conditional requires auto, partial_pearson or partial_spearman")
    names = [c for c in frame if c not in given] if features is None else _names(features)
    columns = names + given
    cats = set(_names(categorical))
    if (
        not names
        or not set(columns).union(cats).issubset(frame.columns)
        or len(columns) != len(set(columns))
    ):
        raise ValueError(
            "Expected existing, unique features disjoint from conditional and known categorical columns"
        )
    if rows is not None:
        frame = take_rows(frame, rows, columns)
    cats.update(c for c in columns if not numeric(frame[c]) or pd.api.types.is_bool_dtype(frame[c]))
    controls = {c: frame[c] for c in given}
    frame = pd.DataFrame({c: frame[c] for c in names}, index=frame.index, copy=False)
    with threadpool_limits(limits=cfg.threads):
        edges, vif = scan(frame, categorical=cats, controls=controls, **options)
    _, groups = _groups(names, edges)
    table = pd.DataFrame(edges, columns=["left", "right", "method", "value", "strength"])
    table["cluster"] = [groups[e["left"]] for e in edges]
    table.attrs.update(
        vif=vif,
        high_vif=[c for c, v in vif.items() if v >= vif_threshold],
        discovery_rows=len(frame),
        conditional=tuple(given),
        clusters=groups,
        **options,
    )
    return table


class _ManualCheck(_Check):
    def __init__(self, d, values, start, objective):
        super().__init__(_Probe(values, d.y, start, d.n, memory_budget()))
        self.data = d
        self.rows = np.arange(start, d.n)
        self.objective = objective

    def _score(self, names, residual):
        prob = self.probe.predict(names, residual)
        obj = self.objective
        d = self.data
        if obj.fn is not None:
            value = obj.score(d, self.rows, prob)
        elif obj.key == "ap":
            value = _metric(d.y[self.rows], prob)
        else:
            value = evaluate(d.y[self.rows], prob, d.cfg)[obj.key]
        return np.nan, value

    def loss(self, before, after):
        return self.objective.delta(after, before)


def _priority(d, frame, names, strategy, costs, clock):
    if strategy == "cost":
        return {c: -float(costs[c]) for c in names}
    if strategy != "stability" and strategy != "relevance":
        return {}

    def information(rows):
        if len(np.unique(d.y[rows])) < 2:
            return np.zeros(len(names))
        result = select(
            frame.iloc[rows],
            d.y[rows],
            features=names,
            categorical=[c for c in names if c in d.cats],
            method="mi",
            config=d.cfg,
            device="cpu",
        )
        return result.set_index("feature").score.reindex(names).fillna(0).to_numpy()

    if strategy == "stability":
        blocks = _periods(len(frame), clock, 3)
        scores = np.stack([information(block) for block in blocks])
        values = scores.mean(axis=0) - scores.std(axis=0)
    else:
        values = information(np.arange(len(frame)))
    return dict(zip(names, values))


def prune_redundancy(
    data,
    target,
    features=None,
    conditional=None,
    *,
    method="auto",
    strategy="relevance",
    categorical=None,
    positive_label=None,
    threshold=0.95,
    vif_threshold=10.0,
    costs=None,
    time=None,
    validation_fraction=0.25,
    metric="ap",
    metric_data=None,
    greater_is_better=True,
    max_loss=0.0,
    max_rows=32768,
    random_state=42,
    selected_only=False,
    config=None,
) -> pd.DataFrame:
    """Propose removals on earlier rows and refit without each suspect on later rows.

    Data must already be in chronological order. A time column prevents splitting
    simultaneous observations. Conditional columns participate but cannot be removed.
    Explicit partial_pearson or partial_spearman compares numeric candidates
    after projecting out those protected columns on discovery rows.
    Strategy chooses which predictors to protect first (relevance, stability, cost,
    model or cluster). Each accepted removal respects max_loss against the previous
    and original sets. The tuning score is not an independent performance estimate.
    """
    cfg, options = _options(method, threshold, vif_threshold, config)
    if strategy not in ("relevance", "stability", "cost", "model", "cluster"):
        raise ValueError("Choose strategy from relevance, stability, cost, model, cluster")
    if not _number(max_loss) or max_loss < 0:
        raise ValueError("max_loss must be finite and non-negative")
    if not _number(validation_fraction) or not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if not isinstance(selected_only, (bool, np.bool_)):
        raise ValueError("selected_only must be boolean")
    objective = Objective(metric, greater_is_better)
    data, rows = _input(data, max_rows, random_state)
    n = len(data) if rows is None else len(rows)
    start = int(n * (1 - validation_fraction))
    clock = None
    if time is not None:
        if not isinstance(time, (str, int, np.integer)) or time not in data:
            raise ValueError("time must name an existing column")
        clock = time_ns(data[time] if rows is None else data[time].iloc[rows])
        if (clock[1:] < clock[:-1]).any():
            raise ValueError("Rows must be sorted by time")
        if start < n:
            start = int(clock.searchsorted(clock[start]))
    if min(start, n - start) < 2:
        raise ValueError("Need at least two rows on each side of the validation split")
    sample = None if rows is None else Sample(rows, (start,))
    guard("redundancy labels", n * 64)
    d = Data(
        data,
        target,
        features,
        conditional,
        categorical,
        positive_label,
        3,
        time,
        None,
        "logit",
        "cpu",
        random_state,
        cfg,
        metric_data=metric_data,
        defer_object_types=True,
        _sample=sample,
    )
    if (d.y < 0).any():
        raise ValueError("target contains missing values")
    if d.k > 2 and objective.key not in ("ap", "logloss", "custom"):
        raise ValueError("For multiclass targets use ap, logloss or a custom metric")
    d.resolve_types(slice(start))
    if strategy == "cost":
        if not isinstance(costs, Mapping) or not all(
            _number(costs.get(c)) and costs[c] >= 0 for c in d.features
        ):
            raise ValueError("costs must supply a finite non-negative value per candidate")
    elif costs is not None:
        raise ValueError("costs requires strategy='cost'")
    names = d.given + d.features
    guard("redundancy model", n * (64 * len(names) + 32 * d.k))
    values = {}
    for c in names:
        col = d.frame[c]
        if c in d.cats and pd.api.types.is_numeric_dtype(col):
            col = col.astype(object)
        if c in d.numeric_objects:
            col = pd.to_numeric(col, errors="coerce")
        values[c] = col
    frame = pd.DataFrame({c: values[c].iloc[:start] for c in names}, copy=False)
    if set(options["methods"]).intersection(PARTIAL):
        options["controls"] = {c: frame[c] for c in d.given}
    check = _ManualCheck(d, values, start, objective)

    def priority(cols):
        return _priority(d, frame, cols, strategy, costs, None if clock is None else clock[:start])

    with threadpool_limits(limits=cfg.threads):
        report = _reduce(
            frame, d.cats, options, d.features, set(d.given), check, strategy, priority, max_loss
        )
    report.attrs.update(
        metric="macro_ap" if d.k > 2 and objective.key == "ap" else objective.key,
        conditional=tuple(d.given),
        input_rows=len(data),
        max_loss=max_loss,
        **objective.metadata,
    )
    return report.loc[report.selected].reset_index(drop=True) if selected_only else report
