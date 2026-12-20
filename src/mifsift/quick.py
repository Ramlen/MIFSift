"""One-call binary screening with bounded model training and a locked holdout."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from .data import Config, Data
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


def _screen(report, frame, y, limit):
    # A perfect two-level encoding merits a leakage check, not an automatic endorsement.
    probe = np.linspace(0, len(y) - 1, min(64, len(y)), dtype=int)
    probe = np.r_[probe, y.argmax(), y.argmin()]
    suspect = []
    positive = y.argmax()
    for name in report.feature.unique():
        column = frame[name]
        codes = pd.factorize(column.iloc[probe], use_na_sentinel=False)[0]
        if codes.max() == 1 and np.array_equal(codes == codes[-2], y[probe]):
            codes = pd.factorize(column, use_na_sentinel=False)[0]
            if codes.max() == 1 and np.array_equal(codes == codes[positive], y):
                suspect.append(name)
    blocked = report.feature.isin(suspect)
    report.loc[blocked, ["selected", "reason"]] = [False, "target_proxy"]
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
    return_report=False,
    chronological=True,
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
):
    """Return up to top_k features for a binary target, or [] without stable AP improvement.

    Rows must be ordered from past to future unless chronological=False. Default
    partitions are 60/20/20 for discovery, subset choice and one final check.
    max_rows limits the sample across these stages. Use None for all rows.
    return_report=True returns a Recommendation compatible with visualize().
    Its features_to_add is the short answer. selected_features is the proposal
    fixed before the final check. No second proposal is tested on that check.
    A supplied score must also be beaten directly. Set positive_label explicitly
    when the event is not the larger of the two target labels.
    """
    for name, flag in (("chronological", chronological), ("return_report", return_report)):
        if not isinstance(flag, (bool, np.bool_)):
            raise ValueError(f"{name} must be boolean")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if max_rows is not None and (
        not isinstance(max_rows, int) or isinstance(max_rows, bool) or max_rows < 10
    ):
        raise ValueError("max_rows must be None or an integer >= 10")
    cfg = Config(
        iterations=14,
        depth=3,
        cat_order="time" if chronological else "random",
        conditioning="risk" if baseline is not None else "auto",
    )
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
    )
    if d.k != 2:
        raise ValueError(
            "quick_select requires binary labels. For multiclass use select(method='mi')"
        )
    # Honor time even when every predictor is numeric.
    d.temporal = bool(chronological)
    if len(d.given) > 1 and baseline is None:
        d.cfg = replace(d.cfg, conditioning="risk")
    if chronological:
        d.cv = TimeSeriesSplit(n_splits=2)
    original_n = d.n
    parts = partitions(d, split)
    original_rows = sum(map(len, parts))
    if max_rows is not None and original_rows > max_rows:
        rng = np.random.default_rng(random_state)
        a = 3 * max_rows // 5
        b = 4 * max_rows // 5
        parts = tuple(
            _sample(d.y, rows, budget, rng) for rows, budget in zip(parts, (a, b - a, max_rows - b))
        )
    screen = parts[0]
    # Materialize the sample once, before model prediction or any column transformation.
    if sum(map(len, parts)) < original_n:
        rows = np.concatenate(parts)
        # Select only requested columns. Reuse the sampled index for all columns.
        d.frame = pd.DataFrame(
            {col: d.frame[col].array.take(rows) for col in d.features + d.given},
            index=d.frame.index.take(rows),
            copy=False,
        )
        d.y = d.y[rows]
        if d.groups is not None:
            d.groups = d.groups[rows]
        if d.base_margin is not None:
            d.base_margin = d.base_margin[rows]
        d.n = len(rows)
        parts = tuple(np.split(np.arange(d.n), [len(screen), len(screen) + len(parts[1])]))

    # For the fast path, use native splits for small vocabularies and a single
    # ordered column for larger ones. The decision never examines tuning or audit.
    history = parts[0]
    overrides = {
        col: "ordered"
        for col in d.features + d.given
        if col in d.cats and d.frame[col].iloc[history].nunique() >= d.cfg.max_categories
    }
    d.cfg = replace(d.cfg, cat_overrides=overrides, min_leaf=max(2, min(20, len(history) // 30)))
    result = _run(
        d,
        parts,
        method=("mi", "hellinger", "raw_ap"),
        final_model="boost",
        final_metric="ap",
        top_k=top_k,
        shortlist_size=max(8, top_k),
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
    result.audit["n_input"] = original_n
    result.audit["n_used"] = sum(map(len, parts))
    proxies = result.report.loc[result.report.reason == "target_proxy", "feature"]
    result.ranking.loc[result.ranking.feature.isin(proxies), "decision"] = "target_proxy"
    return result if return_report else result.features_to_add
