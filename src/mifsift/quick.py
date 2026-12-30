"""One-call binary screening with bounded model training and a locked holdout."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .data import Config, Data
from .discovery_input import replay, validate_periods
from .early_sample import prepare
from .memory_guard import guard_table
from .objective import Objective
from .recommend import _run
from .validation import partitions


def _sample(y, positions, budget, rng):
    """Proportional sampling without replacement inside a single preassigned period."""
    if len(positions) <= budget:
        return positions
    labels = y[positions]
    k = max(1, min(budget - 1, round(float(labels.mean()) * budget)))
    picked = [
        rng.choice(np.flatnonzero(labels == label), size=n, replace=False)
        for label, n in ((0, budget - k), (1, k))
    ]
    return positions[np.sort(np.concatenate(picked))]


def _screen(report, limit):
    outside = report.selected & (report.selected.groupby(report.method).cumsum() > limit)
    report.loc[outside, ["selected", "reason"]] = [False, "outside_top_k"]


def quick_select(
    data,
    target,
    features=None,
    conditional=None,
    *,
    categorical=None,
    positive_label=None,
    baseline=None,
    baseline_kind="logit",
    top_k=5,
    metric="ap",
    metric_data=None,
    greater_is_better=True,
    strategy="auto",
    budget=None,
    classic_max_rows=8192,
    return_report=False,
    chronological=True,
    time_windows=3,
    on_failure="warn",
    max_rows=200_000,
    groups=None,
    split=None,
    device="auto",
    random_state=42,
    p_value: bool = False,
    n_bootstrap=999,
    filter_by_q=False,
    alpha=0.05,
    confidence_level=0.95,
    discovery=None,
    context=None,
):
    """Return up to top_k features for a binary target.

    discovery: optionally replay fitted rule/pattern generators on fresh rows.
    context: earlier events passed to fitted pattern generators.

    metric: built-in criterion or fn(y_true, y_score, **metric_data), default AP.
    Supply metric_data as a mapping of argument names to columns or row vectors.
    Callables are maximized unless greater_is_better=False.

    The default tournament screens once and fits one small model per distinct
    selector proposal. The auto pool is mi, anova, extra_trees,
    sklearn_mi, jmi, mrmr, hellinger. budget caps the number of methods from
    the start (default: 7 for auto or 5 for tournament).
    With enough tuning events auto subtracts one paired block standard error
    from the extra_trees and sklearn_mi gains against the best core proposal.
    With chronological=True and time_windows>1 those new proposals must also
    match or beat that reference on each of at least two tuning windows.
    Only extra_trees and sklearn_mi are capped by classic_max_rows (None disables).
    Use strategy="tournament" for the 0.7 pool or strategy="search" for 0.6
    subset search. The budget does not constrain that alternative.

    For selection from scratch, on_failure="warn" returns the locked proposal
    with UnconfirmedSelectionWarning if the audit fails. "reject" returns [].
    Additions to an existing baseline always require validation. time_windows
    sets the maximum number of chronological evaluation periods during tuning.

    Rows must be ordered from past to future unless chronological=False. Default
    partitions are 60/20/20 for discovery, subset choice and one final check.
    max_rows limits the sample across these stages. Use None for all rows.
    return_report=True returns a Recommendation compatible with visualize().
    Its features_to_add is the short answer. selected_features is the proposal
    fixed before the final check. No second proposal is tested on that check.
    A supplied score must also be beaten directly. Set positive_label explicitly
    when the event is not the larger of the two target labels.
    """
    pool = (
        ("mi", "anova", "extra_trees", "sklearn_mi", "jmi", "mrmr", "hellinger")
        if strategy == "auto"
        else ("mi", "anova", "jmi", "mrmr", "hellinger", "raw_ap")
    )
    if strategy not in ("auto", "search", "tournament"):
        raise ValueError("strategy must be auto, search or tournament")
    if budget is None:
        budget = len(pool) if strategy == "auto" else 5
    if not isinstance(budget, int) or isinstance(budget, bool) or not 1 <= budget <= len(pool):
        raise ValueError(f"budget must be an integer from 1 to {len(pool)}")
    for name, flag in (("chronological", chronological), ("return_report", return_report)):
        if not isinstance(flag, (bool, np.bool_)):
            raise ValueError(f"{name} must be boolean")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if max_rows is not None and (
        not isinstance(max_rows, int) or isinstance(max_rows, bool) or max_rows < 10
    ):
        raise ValueError("max_rows must be None or an integer >= 10")
    data, features, event_times = replay(data, target, features, discovery, context)
    if event_times and not chronological:
        raise ValueError("Pattern discovery requires chronological selection")
    objective = Objective(metric, greater_is_better)
    cfg = Config(
        classic_max_rows=classic_max_rows,
        iterations=14,
        depth=3,
        cat_order="time" if chronological else "random",
        conditioning="risk" if baseline is not None else "auto",
    )
    sample = None
    from .asof import AsOfSplit, split_features

    if isinstance(split, AsOfSplit):
        if not chronological:
            raise ValueError("AsOfSplit requires chronological=True")
        features = split_features(split, data, features, conditional, target, baseline, groups)
        if max_rows is not None and sum(map(len, split)) > max_rows:
            raise ValueError("Set max_rows=None or supply an explicitly smaller AsOfSplit")
    if (
        chronological
        and split is None
        and groups is None
        and discovery is None
        and max_rows is not None
    ):
        sample = prepare(data, target, max_rows, positive_label, random_state)
    if sample is None:
        guard_table("quick_select (full split)", data, 24)
    d = Data(
        data,
        target,
        features,
        conditional,
        categorical,
        positive_label,
        2,
        groups,
        baseline,
        baseline_kind,
        device,
        random_state,
        cfg,
        defer_object_types=True,
        _plan=split if isinstance(split, AsOfSplit) else None,
        metric_data=metric_data,
        greater_is_better=greater_is_better,
        _sample=sample,
    )
    d.objective = objective
    if d.k != 2:
        raise ValueError(
            "quick_select requires binary labels. For multiclass use select(method='mi')"
        )
    # Honor time even when every predictor is numeric.
    d.temporal = bool(chronological)
    if isinstance(split, AsOfSplit):
        d.asof = split
    if len(d.given) > 1 and baseline is None:
        d.cfg = replace(d.cfg, conditioning="risk")
    original_n = d.n if sample is None else len(data)
    parts = partitions(d, split) if sample is None else sample.parts
    if event_times:
        validate_periods(event_times, parts)
    original_rows = sum(map(len, parts))
    if max_rows is not None and original_rows > max_rows:
        rng = np.random.default_rng(random_state)
        a = 3 * max_rows // 5
        b = 4 * max_rows // 5
        parts = tuple(
            _sample(d.y, rows, budget, rng) for rows, budget in zip(parts, (a, b - a, max_rows - b))
        )
    screen = parts[0] if sample is None else sample.screen
    # Materialize the sample once, before model prediction or any column transformation.
    if sample is None and not isinstance(split, AsOfSplit) and sum(map(len, parts)) < original_n:
        rows = np.concatenate(parts)
        # Select only requested columns. Reuse the sampled index for all columns.
        d.frame = d.subset_frame(rows, d.features + d.given)
        d.y = d.y[rows]
        d.metric_data = {k: v[rows] for k, v in d.metric_data.items()}
        if d.groups is not None:
            d.groups = d.groups[rows]
        if d.base_margin is not None:
            d.base_margin = d.base_margin[rows]
        d.n = len(rows)
        parts = tuple(np.split(np.arange(d.n), [len(screen), len(screen) + len(parts[1])]))

    # For the fast path, use native splits for small vocabularies and a single
    # ordered column for larger ones. The decision never examines tuning or audit.
    history = parts[0]
    d.resolve_types(history)
    overrides = {
        col: "ordered"
        for col in d.features + d.given
        if col in d.cats and d.frame[col].iloc[history].nunique() >= d.cfg.max_categories
    }
    d.cfg = replace(d.cfg, cat_overrides=overrides, min_leaf=max(2, min(20, len(history) // 30)))
    result = _run(
        d,
        parts,
        strategy=strategy,
        method=pool[:budget] if strategy != "search" else ("mi", "hellinger", "raw_ap", "anova"),
        time_windows=time_windows,
        on_failure=on_failure,
        final_model="boost",
        final_metric=objective.key,
        top_k=top_k,
        shortlist_size=top_k if strategy != "search" else max(8, top_k),
        min_gain=0.0,
        stability=1.0,
        stability_blocks=5,
        p_value=p_value,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        filter_by_q=filter_by_q,
        alpha=alpha,
        selected_only=False,
        columns="all",
        screen_options={},
        screen_hook=_screen,
    )
    result._screen, result._n_rows = screen, original_n
    result.audit["chronological"] = chronological
    result.audit["budget"] = budget if strategy != "search" else None
    result.audit["classic_max_rows"] = classic_max_rows if strategy == "auto" else None
    result.audit["early_sample"] = sample is not None
    result.audit["n_input"] = original_n
    result.audit["n_used"] = sum(map(len, parts))
    return result if return_report else result.features_to_add
