"""Supervised selection and reproducible transformation of transaction histories."""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Mapping
from dataclasses import replace
from inspect import signature
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .api import METHODS, _duplicates, _finalize, select
from .data import Config, Data, _indices, _names
from .devices import resolve, row_workers
from .inference import adjusted, contingency, screen_tests
from .information import Screen, info
from .models import external_margin
from .recommend import recommend
from .segments import parse_segments, segment_columns
from .sequence_labels import EventCV, label_inputs, temporal_split
from .sequence_plan import generate, materialize, period, sources_for


def select_sequences(
    data,
    target,
    sequences,
    conditional=None,
    *,
    entity=None,
    time=None,
    timestamps=None,
    order="oldest_first",
    current=None,
    windows="auto",
    aggregations="auto",
    feature_set="interpretable",
    segments=None,
    same_as_current=None,
    segment_aggregations="auto",
    segment_window="global",
    max_segments=5,
    method="auto",
    target_history=None,
    label_available_at=None,
    label_delay=None,
    label_lags=1,
    min_coverage=0.0,
    top_k=5,
    shortlist_size=24,
    final_methods=("mi", "mrmr", "extra_trees", "permutation"),
    final_model="boost",
    metric="ap",
    metric_data=None,
    greater_is_better=True,
    on_failure="warn",
    split=None,
    cv=3,
    baseline=None,
    baseline_kind="logit",
    positive_label=None,
    device="auto",
    random_state=42,
    p_value=False,
    n_bootstrap=999,
    confidence_level=0.95,
    filter_by_q=False,
    alpha=0.05,
    selected_only=False,
    columns="all",
    config=None,
):
    """Rank numeric history features from arrays or a long event table.

    With entity and time, histories contain strictly earlier events of the
    same entity. Otherwise each sequence cell contains its own prior values.
    Integer windows count operations, durations require timestamps, None uses
    the full history. Current comparisons require an explicit current column
    (or current=True on a long table). Only transfer_entropy uses past labels.

    segments selects frequent or specified categories and combinations.
    same_as_current matches the key of each current event. For count windows
    choose the last N events before filtering (global), after filtering
    (segment) or evaluate both. Each aggregation list can be keyed by source.

    auto screens by MI, compares proposals and checks one locked set on a
    later period. Other methods directly rank the generated columns. See
    docs/SEQUENCES.md for the availability, score and validation contracts.
    """
    return _run(SimpleNamespace(**locals()))[0]


class SequenceSelector(TransformerMixin, BaseEstimator):
    """Learn history recipes in fit. Rebuild only retained features in transform."""

    def __init__(
        self,
        sequences,
        *,
        conditional=None,
        entity=None,
        time=None,
        timestamps=None,
        order="oldest_first",
        current=None,
        windows="auto",
        aggregations="auto",
        feature_set="interpretable",
        segments=None,
        same_as_current=None,
        segment_aggregations="auto",
        segment_window="global",
        max_segments=5,
        method="auto",
        top_k=5,
        keep_conditional=False,
        device="auto",
        random_state=42,
        config=None,
        options=None,
    ):
        self.sequences = sequences
        self.conditional = conditional
        self.entity = entity
        self.time = time
        self.timestamps = timestamps
        self.order = order
        self.current = current
        self.windows = windows
        self.aggregations = aggregations
        self.feature_set = feature_set
        self.segments = segments
        self.same_as_current = same_as_current
        self.segment_aggregations = segment_aggregations
        self.segment_window = segment_window
        self.max_segments = max_segments
        self.method = method
        self.top_k = top_k
        self.keep_conditional = keep_conditional
        self.device = device
        self.random_state = random_state
        self.config = config
        self.options = options

    def fit(self, X, y, *, baseline=None, metric_data=None):
        """Learn recipes without retaining history rows or training labels."""
        return self._fit(X, y, baseline=baseline, metric_data=metric_data)

    def _fit_observed(self, X, y, rows, *, unique=False):
        """Screen only released outcomes y, retaining all events in the discovery history."""
        return self._fit(X, y, observed=rows, unique=unique)

    def _fit(self, X, y, *, baseline=None, metric_data=None, observed=None, unique=False):
        for key in list(vars(self)):
            if key.endswith("_"):
                delattr(self, key)
        if not isinstance(self.keep_conditional, (bool, np.bool_)):
            raise ValueError("keep_conditional must be boolean")
        if self.options is not None and not isinstance(self.options, Mapping):
            raise ValueError("options must be a mapping")
        params = self.get_params(deep=False)
        options = dict(params.pop("options") or {})
        params.pop("keep_conditional")
        if set(options) & (set(params) | {"baseline", "metric_data", "columns", "selected_only"}):
            raise ValueError("Reserved or duplicate parameter in options")
        call = signature(select_sequences).bind(
            X, y, baseline=baseline, metric_data=metric_data, **params, **options
        )
        call.apply_defaults()
        report, recipes, result = _run(
            SimpleNamespace(**call.arguments), observed=observed, unique=unique
        )
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object).copy()
        self.selected_features_ = [r.name for r in recipes]
        self.report_, self.recommendation_ = report, result
        self._given_ = _names(self.conditional) if self.keep_conditional else []
        self._batch_ = (self.config or Config()).row_batch_size
        self._recipes_ = tuple(recipes)
        return self

    def transform(self, X, *, context=None):
        """Apply frozen recipes. Pass context for earlier long-format events."""
        check_is_fitted(self, "_recipes_")
        _check_frame(X)
        if context is not None and self.entity is None:
            raise ValueError("context is only supported for long tables")
        generated = materialize(X, self._recipes_, self._batch_, context)
        if self._given_:
            return pd.concat([X.loc[:, self._given_], generated], axis=1)
        return generated

    def get_feature_names_out(self, input_features=None):
        """Names in the same order as the transformed columns."""
        check_is_fitted(self, "_recipes_")
        if input_features is not None and not np.array_equal(
            input_features, self.feature_names_in_
        ):
            raise ValueError("input_features must match feature_names_in_")
        return np.asarray(self._given_ + self.selected_features_, dtype=object)


def _check_frame(data):
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique or not len(data):
        raise ValueError("Expected a nonempty DataFrame with unique column names")


def _validate(p):
    _check_frame(p.data)
    if not isinstance(p.method, str) or p.method not in (
        *METHODS,
        "auto",
        "transfer_entropy",
        "conditional_mi",
    ):
        raise ValueError("Choose one select method, auto, conditional_mi or transfer_entropy")
    for key in ("p_value", "selected_only", "filter_by_q"):
        if not isinstance(getattr(p, key), (bool, np.bool_)):
            raise ValueError(f"{key} must be boolean")
    for key in ("top_k", "shortlist_size", "n_bootstrap"):
        value = getattr(p, key)
        if key == "top_k" and value is None and p.method != "auto":
            continue
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < (2 if key == "n_bootstrap" else 1)
        ):
            raise ValueError(f"Invalid {key}")
    if not 0 <= p.min_coverage <= 1:
        raise ValueError("min_coverage must be in [0,1]")
    if not 0 < p.alpha <= 1 or not 0 < p.confidence_level < 1:
        raise ValueError("Invalid alpha or confidence_level")
    if p.filter_by_q and not p.p_value:
        raise ValueError("filter_by_q requires p_value=True")
    if p.split is not None and p.method != "auto" and not hasattr(p.split, "training"):
        raise ValueError("split is for auto only, use cv for direct model scores")
    if p.on_failure not in ("warn", "reject"):
        raise ValueError("on_failure must be warn or reject")
    if p.order not in ("oldest_first", "newest_first"):
        raise ValueError("order must be oldest_first or newest_first")
    if p.config is not None and not isinstance(p.config, Config):
        raise ValueError("config must be a Config")
    for name in (p.label_available_at, p.target_history):
        if name is not None and name not in p.data:
            raise ValueError("Unknown label_available_at or target_history column")


def _input(p, sources):
    frame = p.data
    names = [s.column for s in sources]
    # A long-format amount can be both a current scalar in the baseline
    # and the source of a completely separate historical aggregate.
    inputs = names
    if p.entity is not None and set(names).intersection(_names(p.conditional)):
        marker = object()
        frame = frame.copy(deep=False)
        frame[marker] = np.int8(0)
        inputs = [marker]
    d = Data(
        frame,
        p.target,
        inputs,
        p.conditional,
        None,
        p.positive_label,
        p.cv,
        None,
        p.baseline,
        p.baseline_kind,
        p.device,
        p.random_state,
        p.config or Config(),
        defer_object_types=True,
        _plan=p.split if hasattr(p.split, "training") else None,
        metric_data=p.metric_data,
        greater_is_better=p.greater_is_better,
    )
    if p.method == "auto" and d.k != 2:
        raise ValueError("auto requires a binary target. Use method='mi' for multiclass")
    if p.method == "transfer_entropy" and p.baseline is not None:
        raise ValueError("Pass the frozen score as conditional to include it in transfer_entropy")
    protected = {p.label_available_at, p.target_history} - {None}
    if isinstance(p.target, (str, int)):
        protected.add(p.target)
    elif (
        isinstance(p.target, pd.Series)
        and p.target.name in frame
        and p.target.equals(frame[p.target.name])
    ):
        protected.add(p.target.name)
    if protected.intersection(
        [
            *names,
            *d.given,
            p.time,
            p.entity,
            *[s.current for s in sources],
            *segment_columns(p.rules),
        ]
    ):
        raise ValueError("Target and label metadata cannot be input features or current values")
    external_margin(d)
    return d


def _check_target_copies(d, sources, rows, rules):
    # A vector target may have lost its name. Reading a copy as a history
    # would expose the outcome before its declared release time.
    scalar = {s.current for s in sources} | set(d.given)
    scalar.update(col for rule in rules for col in rule.current)
    if sources[0].entity is not None:
        scalar.add(sources[0].entity)
        scalar.update(s.column for s in sources)
        scalar.update(segment_columns(rules))
    for name in scalar - {None}:
        column = d.frame[name]
        for start in range(0, len(rows), d.cfg.row_batch_size):
            part = rows[start : start + d.cfg.row_batch_size]
            values = column.iloc[part]
            if values.isna().any() or not np.array_equal(values.to_numpy(), d.labels[d.y[part]]):
                break
        else:
            raise ValueError(
                "A current, conditional, entity or sequence column must not be a copy of the target"
            )


def _frame(d, values, rows):
    # Use positional alignment even with a nonunique pandas index.
    frame = pd.DataFrame(values, copy=False)
    if d.given:
        protected = d.frame.loc[:, d.given].iloc[rows].reset_index(drop=True)
        frame = pd.concat([frame, protected], axis=1)
    return frame


def _slice(values, rows):
    return None if values is None else values[rows]


def _inference(p):
    return dict(
        p_value=p.p_value,
        n_bootstrap=p.n_bootstrap,
        alpha=p.alpha,
        confidence_level=p.confidence_level,
        filter_by_q=p.filter_by_q,
    )


def _screen_data(p, d, rows, lagged, folds):
    """Reuse the conditional strata across every block of history features."""
    marker = object()
    frame = _frame(d, {marker: np.zeros(len(rows), dtype=np.int8)}, rows)
    cfg = d.cfg
    given = list(d.given)
    if d.base_margin is not None and not given:
        key = "__mifsift_external_margin__"
        while key in frame:
            key += "_"
        frame[key] = d.base_margin[rows]
        given.append(key)
    if lagged is not None:
        if cfg.conditioning == "risk":
            raise ValueError("transfer_entropy requires joint conditioning")
        cfg = replace(cfg, conditioning="joint", max_categories=max(d.k + 1, cfg.max_categories))
        for j in range(p.label_lags):
            name = f"__mifsift_label_lag_{j + 1}__"
            while name in frame:
                name += "_"
            frame[name] = pd.Categorical(lagged[rows, j])
            given.append(name)
    local = Data(
        frame,
        d.labels[d.y[rows]],
        [marker],
        given,
        None,
        p.positive_label,
        folds,
        None,
        _slice(d.base_margin, rows),
        "logit",
        d.device,
        d.seed,
        cfg,
    )
    local.infer, local.alpha, local.level = p.p_value, p.alpha, p.confidence_level
    local.B, local.filter_by_q = p.n_bootstrap, p.filter_by_q
    local.prevalence = float(local.y.mean()) if d.k == 2 else None
    local.bin_device = resolve(d.device)
    screen = Screen(local, local.bin_device)
    local.frame = frame.drop(columns=[marker])
    return screen


def _incremental(screen, codes, prior):
    if prior is None:
        return np.nan
    key = prior if screen.z is None else screen.z.astype(np.int64) * 256 + prior
    z, levels = pd.factorize(key)
    # Never silently replace the preceding aggregate by a risk score.
    if len(levels) > screen.d.cfg.max_strata:
        return np.nan
    table = contingency(codes, screen.y, z, screen.d.k)
    return float(info(table[None])[0][0])


def _fingerprint(values):
    """Hash discovery values only. Canonicalize signed zeros and NaN payloads."""
    digest = hashlib.blake2b()
    for start in range(0, len(values), 131_072):
        x = values[start : start + 131_072].copy()
        x[x == 0] = 0.0
        x[np.isnan(x)] = np.nan
        digest.update(x)
    return digest.digest()


def _report_frame(records):
    """Keep integer segment identifiers exact when other rows have no fixed key."""
    out = pd.DataFrame(records)
    if "segment_value" in out:
        out["segment_value"] = pd.Series(
            [row.get("segment_value") for row in records], dtype=object
        )
    return out


def _mi_blocks(p, d, rows, lagged, folds, items):
    screen = _screen_data(p, d, rows, lagged, folds)
    local = screen.d
    base = local.frame
    if p.p_value:
        print(
            "MIFSift — включён расчёт p-value. Проверки и оценка неопределённости займут больше времени.",
            flush=True,
        )
    records, previous, duplicates = [], {}, set()
    last_source = None
    block = {}
    meta = {}
    while True:
        for _ in range(d.cfg.feature_batch_size):
            item = next(items, None)
            if item is None:
                break
            recipe, values, median = item
            block[recipe.name] = values
            meta[recipe.name] = (recipe, median)
        if not block:
            break
        local.features = list(block)
        local.frame = pd.concat([base, pd.DataFrame(block, copy=False)], axis=1)
        local._code_budget = 64 * 1024**2
        duplicates.update(_duplicates(local))
        batch = screen.mi(0, p.alpha)
        if p.p_value:
            screen_tests(screen, batch, "mi")
        for r in batch:
            if not p.p_value:
                r.pop("p_value", None)
            name = r["feature"]
            recipe, median = meta[name]
            identity = recipe.source, recipe.segment, recipe.segment_window
            if identity != last_source:
                previous.clear()
                last_source = identity
            family = "time" if isinstance(recipe.window, str) else "events"
            key = recipe.aggregation, family
            code = local.codes(name, rows=screen.rows)
            prev_window, prior = previous.pop(key, (None, None))
            r.update(
                recipe.describe(),
                median_events=median,
                coverage=float(np.isfinite(block[name]).mean()),
                previous_window=prev_window,
                incremental_mi=_incremental(screen, code, prior),
            )
            previous[key] = (recipe.window, code)
            if p.unique:
                r["_fingerprint"] = _fingerprint(block[name])
            if lagged is not None:
                r.update(
                    transfer_entropy=r["mi"],
                    label_lags=p.label_lags,
                    label_coverage=float(np.isfinite(lagged[rows, -1]).mean()),
                )
            # Keep small profiles for the final global ranking, never entire windows.
            local.profile(name)
            records.append(r)
        local.frame = base
        local._code_cache.clear()
        block.clear()
        meta.clear()
    if p.p_value:
        adjusted(local, records)
    ranked = _finalize(local, p.method, records, duplicates, None, 0.0, 1)
    return _report_frame(ranked)


def _direct(p, d, rows, folds, items):
    # A joint selector must see the whole feature matrix in one call.
    values, meta = {}, {}
    for recipe, column, median in items:
        values[recipe.name] = column
        meta[recipe.name] = dict(
            **recipe.describe(), median_events=median, coverage=float(np.isfinite(column).mean())
        )
    table = select(
        _frame(d, values, rows),
        d.labels[d.y[rows]],
        list(values),
        d.given,
        method=p.method,
        positive_label=p.positive_label,
        baseline=_slice(d.base_margin, rows),
        metric=p.metric,
        metric_data={k: v[rows] for k, v in d.metric_data.items()},
        greater_is_better=p.greater_is_better,
        config=d.cfg,
        cv=folds,
        device=d.device,
        random_state=d.seed,
        top_k=None,
        **_inference(p),
    )
    return table.merge(_report_frame(list(meta.values())), on="feature", validate="one_to_one")


def _period_values(d, recipes, times, parts):
    # Even the numerical algorithm used for a reduction can depend on the
    # amount of input. Future values must not choose it for an earlier period.
    sources = list(dict.fromkeys(r.source for r in recipes))
    extra = segment_columns(r.segment for r in recipes if r.segment is not None)
    n = sum(map(len, parts))
    values = {r.name: np.empty(n) for r in recipes}
    offset = 0
    for rows in parts:
        frame, index, context = period(d.frame, sources, times, rows, extra)
        generated = materialize(frame, recipes, d.cfg.row_batch_size, context)
        for name in values:
            values[name][offset : offset + len(rows)] = generated[name].to_numpy()[index]
        del frame, context, generated
        offset += len(rows)
    return values


def _distinct_windows(table):
    # One historical statistic may be identical on many overlapping windows.
    # Do not let these ties crowd other sources out of the model comparison.
    signatures = table.pop("_fingerprint")
    representatives = {}
    duplicate = {}
    for key, name, eligible in zip(signatures, table.feature, table.selected):
        if eligible:
            first = representatives.setdefault(key, name)
            if first != name:
                duplicate[name] = first
    table["duplicate_of"] = table.feature.map(duplicate)
    table.loc[table.duplicate_of.notna(), ["selected", "reason"]] = [False, "duplicate_window"]


def _choose(p, d, table, recipes, parts, folds, times):
    table["screen_rank"] = table["rank"]
    _distinct_windows(table)
    supported = table.loc[table.selected, "feature"].tolist()
    shortlist = supported[: max(p.shortlist_size, p.top_k)]
    table["shortlisted"] = table.feature.isin(shortlist)
    table.loc[table.selected & ~table.shortlisted, "reason"] = "outside_shortlist"
    result = None
    if shortlist:
        ordered = np.concatenate(parts)
        start = np.cumsum([len(x) for x in parts])[:-1]
        split = np.split(np.arange(len(ordered)), start)
        values = _period_values(d, [recipes[k] for k in shortlist], times, parts)
        result = recommend(
            _frame(d, values, ordered),
            d.labels[d.y[ordered]],
            shortlist,
            d.given,
            chronological=True,
            method=p.final_methods,
            split=split,
            cv=folds,
            top_k=p.top_k,
            shortlist_size=p.shortlist_size,
            final_model=p.final_model,
            final_metric=p.metric,
            metric=p.metric,
            metric_data={k: v[ordered] for k, v in d.metric_data.items()},
            greater_is_better=p.greater_is_better,
            positive_label=p.positive_label,
            baseline=_slice(d.base_margin, ordered),
            device=p.device,
            random_state=p.random_state,
            config=d.cfg,
            on_failure=p.on_failure,
            **_inference(p),
        )
        audit = result.audit.iloc[0].to_dict()
        final = result.ranking.set_index("feature")
        table["model_rank"] = table.feature.map(final["rank"])
        table.loc[table.shortlisted, "reason"] = table.feature.map(final.decision)[
            table.shortlisted
        ]
        proposed, chosen = result.selected_features, result.features_to_add
    else:
        audit = dict(decision="empty", gain=0.0, features=(), confirmed=False, n_scored=0)
        proposed, chosen = [], []
        table["model_rank"] = np.nan
    table["proposed"] = table.feature.isin(proposed)
    table["selected"] = table.feature.isin(chosen)
    table["decision"] = audit["decision"]
    table["audit_gain"] = audit["gain"]
    table.loc[table.proposed & ~table.selected, "reason"] = "audit_rejected"
    table.loc[table.selected, "reason"] = (
        "provisional" if audit["decision"] == "provisional" else "selected"
    )
    table = table.sort_values(
        ["selected", "proposed", "model_rank", "screen_rank"],
        ascending=[False, False, True, True],
        ignore_index=True,
    )
    table["rank"] = np.arange(1, len(table) + 1)
    table.attrs["audit"] = audit
    return table, result


def _display(table, p):
    first = [
        "method",
        "rank",
        "feature",
        "sequence",
        "aggregation",
        "window",
        "window_kind",
        "score",
        "metric",
        "coverage",
        "interpretable",
        "selected",
        "reason",
    ]
    if p.selected_only:
        table = table.loc[table.selected].reset_index(drop=True)
    if isinstance(p.columns, str):
        if p.columns == "all":
            keys = first + [k for k in table if k not in first]
        elif p.columns == "compact":
            keys = first + [
                k
                for k in (
                    "segment_by",
                    "segment_value",
                    "segment_mode",
                    "segment_window",
                    "match_rate",
                    "incremental_mi",
                    "audit_gain",
                    "decision",
                    "p_value",
                    "q_value",
                    "ci_low",
                    "ci_high",
                )
                if k in table
            ]
        else:
            raise ValueError("columns must be all, compact or a list of report fields")
    else:
        keys = list(p.columns)
        if not keys or len(set(keys)) != len(keys) or set(keys) - set(table):
            raise ValueError("Unknown, disabled or duplicate report columns")
    return table.loc[:, keys]


@row_workers
def _run(p, *, observed=None, unique=False):
    from .asof import AsOfSplit

    if isinstance(p.split, AsOfSplit):
        p.split._check(p.data)
        if (
            p.time != p.split.date_key
            or p.label_available_at not in (None, p.split.label_key)
            or p.label_delay is not None
        ):
            raise ValueError("Use the same time and label availability as AsOfSplit")
        if p.entity is not None and not p.split.visible.all():
            raise ValueError("Delayed event payloads require TemporalFeatures before selection")
        p.label_available_at = p.split.label_key
        p.cv = p.split.cv(n_splits=p.cv)
    p.unique = unique or p.method == "auto"
    _validate(p)
    history = p.data
    if observed is not None:
        if p.method != "mi":
            raise ValueError("Partial outcomes require method='mi'")
        observed = _indices(observed, len(history))
        if np.any(observed[1:] <= observed[:-1]):
            raise ValueError("Observed positions must be strictly increasing")
        # All target handling and scoring use the compact labelled table. Only
        # history construction needs the event positions before this restriction.
        p.data = history.iloc[observed]
    sources = sources_for(p.data, p.sequences, p.entity, p.time, p.timestamps, p.order, p.current)
    p.rules = parse_segments(p, sources)
    d = _input(p, sources)
    timestamps = sources[0].timestamps
    if p.method == "transfer_entropy" and len({s.timestamps for s in sources}) != 1:
        raise ValueError("target_history requires one shared timestamps column")
    times, released, lagged = label_inputs(
        p.data,
        d,
        p.entity,
        p.time,
        timestamps,
        p.order,
        p.target_history,
        p.label_available_at,
        p.label_delay,
        p.label_lags,
        p.method,
    )
    if p.method == "auto":
        parts = temporal_split(d.n, times, released, p.split)
        if any(len(np.unique(d.y[r])) < 2 for r in parts):
            raise ValueError(
                "All three periods require both classes. Adjust split or use method='mi'"
            )
        rows = parts[0]
    elif isinstance(p.split, AsOfSplit):
        rows = p.split[0]
    else:
        rows = np.argsort(times, kind="stable") if times is not None else np.arange(d.n)
    _check_target_copies(d, sources, rows, p.rules)
    if p.p_value and (p.entity is not None or lagged is not None):
        warnings.warn(
            "Overlapping histories may induce dependence. Row-based p-values and "
            "intervals are exploratory, including for transfer_entropy.",
            UserWarning,
            stacklevel=4,
        )
    folds = EventCV(p.cv, _slice(times, rows), _slice(released, rows))
    recipes = {}
    costs = {}

    def items():
        if p.method == "auto" or isinstance(p.split, AsOfSplit):
            frame, index, context = period(p.data, sources, times, rows, segment_columns(p.rules))
        elif observed is not None and p.entity is not None:
            frame, index, context = history, observed[rows], None
        else:
            frame, index, context = p.data, rows, None
        for recipe, values, count in generate(
            frame,
            sources,
            p.windows,
            p.aggregations,
            p.feature_set,
            index,
            d.cfg.row_batch_size,
            costs=costs,
            context=context,
            reserved=p.data.columns,
            rules=p.rules,
            segment_aggregations=p.segment_aggregations,
            segment_window=p.segment_window,
            max_segments=p.max_segments,
        ):
            recipes[recipe.name] = recipe
            yield recipe, values, count

    if p.method in ("mi", "conditional_mi", "auto", "transfer_entropy"):
        table = _mi_blocks(p, d, rows, lagged, folds, items())
    else:
        table = _direct(p, d, rows, folds, items())
    table["aggregation_ms"] = table.feature.map(costs)
    too_sparse = table.coverage < p.min_coverage
    table.loc[too_sparse, ["selected", "reason"]] = [False, "low_coverage"]
    result = None
    if unique:
        _distinct_windows(table)
    if p.method == "auto":
        table, result = _choose(p, d, table, recipes, parts, folds, times)
    elif p.top_k is not None:
        outside = table.selected & (table.selected.cumsum() > p.top_k)
        table.loc[outside, ["selected", "reason"]] = [False, "outside_top_k"]
    chosen = table.loc[table.selected, "feature"].tolist()
    table.attrs["features_to_add"] = chosen
    table.attrs["n_candidates"] = len(table)
    table.attrs["n_discovery"] = len(rows)
    if isinstance(p.split, AsOfSplit):
        table.attrs["coverage"] = p.split.report.to_dict("records")
    return _display(table, p), [recipes[key] for key in chosen], result
