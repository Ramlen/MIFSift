"""Compare selectors and validate a small set of complementary predictors."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .api import RANKING, _display, select
from .consensus import FAMILY, aggregate, annotate
from .data import Config, Data
from .models import external_margin
from .validation import Evaluator, audit_fixed, model_plan, partitions


@dataclass
class Recommendation:
    """The audit evaluates an already locked list. It never silently edits this list."""

    selected_features: list
    ranking: pd.DataFrame
    overview: pd.DataFrame
    report: pd.DataFrame
    audit: pd.DataFrame
    search: pd.DataFrame
    _screen: np.ndarray | None = field(default=None, repr=False, compare=False)
    _n_rows: int | None = field(default=None, repr=False, compare=False)

    @property
    def features_to_add(self):
        """Keep the locked proposal only when the independent audit shows improvement."""
        row = self.audit.iloc[0]
        if row.status != "improved" or row.get("quick_rejected", False):
            return []
        return list(self.selected_features)


def _unique(frame, names):
    """Deduplicate using only discovery rows, confirming every match on all those rows."""
    sample = np.linspace(0, len(frame) - 1, min(len(frame), 64), dtype=int)
    lookup, duplicate = {}, {}
    for c in names:
        key = tuple(None if pd.isna(x) else x for x in frame[c].iloc[sample].tolist())
        for other in lookup.get(key, []):
            left, right = frame[c], frame[other]
            if (
                left.equals(right)
                or (
                    (left.astype(object).eq(right.astype(object)).fillna(False))
                    | (left.isna() & right.isna())
                ).all()
            ):
                duplicate[c] = other
                break
        else:
            lookup.setdefault(key, []).append(c)
    return duplicate


def _search(
    evaluator,
    report,
    ranking,
    duplicate,
    limit,
    shortlist_size,
    penalty,
    stability,
    *,
    single_pass=False,
):
    """Compare equal-budget proposals, greedy additions and backward pruning."""
    eligible = [c for c in ranking.loc[ranking.support > 0, "feature"] if c not in duplicate]
    pool = eligible[:shortlist_size]
    tested = set()
    overview = []
    trace = []

    def quality(names):
        return evaluator.delta(names) - penalty * len(names)

    def preferable(names):
        return (quality(names), -len(names))

    def record(action, names):
        tested.update(names)
        trace.append(
            dict(
                step=len(trace),
                action=action,
                features=tuple(names),
                score=evaluator.score(names),
                gain=evaluator.delta(names),
                penalized_gain=quality(names),
            )
        )

    def proposal(source, family, names, count):
        names = tuple(dict.fromkeys(duplicate.get(c, c) for c in names))[:limit]
        overview.append(
            dict(
                method=source,
                family=family,
                n_selected=count,
                features=names,
                size=len(names),
                metric=evaluator.metric,
                baseline=evaluator.base,
                score=evaluator.score(names),
                gain=evaluator.delta(names),
                penalized_gain=quality(names),
            )
        )
        record(source, names)
        return names

    alternatives = [()]
    for method, rows in report.groupby("method", sort=False):
        names = rows.loc[rows.selected, "feature"].tolist()
        alternatives.append(proposal(method, FAMILY.get(method, "diagnostic"), names, len(names)))
    alternatives.append(proposal("combined", "aggregate", eligible, len(eligible)))

    greedy = ()
    if single_pass:
        # Keep the number of forward trials linear in the shortlist length.
        for c in pool:
            tested.add(c)
            if quality(greedy + (c,)) > quality(greedy) + 1e-12:
                greedy += (c,)
                record("add", greedy)
                if len(greedy) == limit:
                    break
    else:
        tested.update(pool)
        while len(greedy) < min(limit, len(pool)):
            best = max((greedy + (c,) for c in pool if c not in greedy), key=preferable)
            if quality(best) <= quality(greedy) + 1e-12:
                break
            greedy = best
            record("add", greedy)
    alternatives.append(greedy)

    # Joint proposals may capture interactions that an add-one search would miss.
    chosen = max(alternatives, key=preferable)
    record("best_proposal", chosen)
    removed = {}
    contribution, spread = {}, {}
    while chosen:
        reduced = {c: tuple(x for x in chosen if x != c) for c in chosen}
        contribution = {c: evaluator.delta(chosen, subset) for c, subset in reduced.items()}
        spread = {c: evaluator.spread(chosen, subset) for c, subset in reduced.items()}
        margin = {c: contribution[c] - penalty - stability * spread[c] for c in chosen}
        weakest = min(chosen, key=margin.get)
        if margin[weakest] > 1e-12 and quality(chosen) > 1e-12:
            break
        if margin[weakest] > 1e-12:
            chosen = ()
            record("no_net_gain", chosen)
            break
        removed[weakest] = "unstable" if contribution[weakest] > penalty else "below_min_gain"
        chosen = reduced[weakest]
        record("remove", chosen)
        trace[-1].update(
            removed=weakest,
            loss_if_removed=contribution[weakest],
            block_se=spread[weakest],
            reason=removed[weakest],
        )

    rank = dict(zip(ranking.feature, ranking.combined_rank))
    selected = sorted(chosen, key=lambda x: (-contribution[x], rank[x]))
    proposal("final", "validated", selected, len(selected))
    ranking["recommended"] = ranking.feature.isin(selected)
    ranking["loss_if_removed"] = ranking.feature.map({c: contribution[c] for c in chosen})
    ranking["block_se"] = (
        ranking.feature.map({c: spread[c] for c in chosen}) if evaluator.parts else np.nan
    )
    ranking["duplicate_of"] = pd.Series([duplicate.get(c) for c in ranking.feature], dtype=object)
    ranking["decision"] = [
        "recommended"
        if c in selected
        else "duplicate"
        if c in duplicate
        else "no_support"
        if not n
        else removed[c]
        if c in removed
        else "not_retained"
        if c in tested
        else "outside_search"
        for c, n in zip(ranking.feature, ranking.support)
    ]
    ranking = ranking.sort_values(
        ["recommended", "loss_if_removed", "combined_rank"],
        ascending=[False, False, True],
        ignore_index=True,
    )
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    return selected, ranking, pd.DataFrame(overview), pd.DataFrame(trace)


def recommend(
    data,
    target,
    features=None,
    conditional=None,
    *,
    method=("mi", "raw_ap", "newton"),
    categorical=None,
    positive_label=None,
    baseline=None,
    baseline_kind="logit",
    cv=3,
    groups=None,
    device="auto",
    top_k=5,
    shortlist_size=12,
    final_metric="ap",
    final_model="auto",
    min_gain=0.0,
    stability=0.0,
    stability_blocks=5,
    split=None,
    p_value: bool = False,
    n_bootstrap=999,
    confidence_level=0.95,
    filter_by_q=False,
    alpha=0.05,
    selected_only=False,
    columns="all",
    random_state=42,
    config: Config | None = None,
    **screen_options,
) -> Recommendation:
    """Screen, tune and audit binary additions on three disjoint samples.

    split: positional (screen, tune, audit) indices or boolean masks. Internal cv is
        relative to the screening sample. Pass chronological splits for time series.
        With temporal categorical encoding, defaults are contiguous and chronological.
    top_k: maximum number of new features per proposal and final set.
    shortlist_size: limit for greedy search. Each method's top-k is also tested jointly.
    min_gain: penalty per retained feature in units of the final metric.
    stability: extra pruning threshold in units of paired block variability. Zero disables it.
    stability_blocks: maximum number of disjoint validation blocks.
    final_model: auto (CatBoost when installed), catboost or sklearn boost.
    final_metric: ap, logloss, pr_auc, roc_auc, precision_at_k or recall_at_fpr.
    Other selector arguments, including metric, control discovery only.
    """
    for key, value in (
        ("top_k", top_k),
        ("shortlist_size", shortlist_size),
        ("stability_blocks", stability_blocks),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not np.isfinite(min_gain) or min_gain < 0:
        raise ValueError("min_gain must be non-negative and finite")
    if not np.isfinite(stability) or stability < 0:
        raise ValueError("stability must be non-negative and finite")
    if final_metric not in ("logloss", *RANKING):
        raise ValueError("Invalid final_metric")
    if isinstance(columns, str):
        if columns not in ("all", "compact"):
            raise ValueError("columns must be all, compact or a list of output names")
    else:
        columns = list(columns)
        if not columns or len(columns) != len(set(columns)):
            raise ValueError("columns must contain unique output names")
    d = Data(
        data,
        target,
        features,
        conditional,
        categorical,
        positive_label,
        cv,
        groups,
        baseline,
        baseline_kind,
        device,
        random_state,
        config or Config(),
    )
    if d.k != 2:
        raise ValueError("recommend requires a binary target. Use select for multiclass screening")
    return _run(
        d,
        partitions(d, split),
        method=method,
        final_model=final_model,
        final_metric=final_metric,
        top_k=top_k,
        shortlist_size=shortlist_size,
        min_gain=min_gain,
        stability=stability,
        stability_blocks=stability_blocks,
        p_value=p_value,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        filter_by_q=filter_by_q,
        alpha=alpha,
        selected_only=selected_only,
        columns=columns,
        screen_options=screen_options,
    )


def _run(
    d,
    parts,
    *,
    method,
    final_model,
    final_metric,
    top_k,
    shortlist_size,
    min_gain,
    stability,
    stability_blocks,
    p_value,
    n_bootstrap,
    confidence_level,
    filter_by_q,
    alpha,
    selected_only,
    columns,
    screen_options,
    screen_hook=None,
):
    """Run on absolute row positions so subsampled reports retain their original scope."""
    screen, tune, audit = parts
    model, plan = model_plan(final_model, d.device)
    d.infer, d.B, d.level, d.alpha = p_value, n_bootstrap, confidence_level, alpha
    margin = external_margin(d)
    cols = d.features + d.given
    frame = d.frame.loc[:, cols].iloc[screen]
    report = select(
        frame,
        d.labels[d.y[screen]],
        d.features,
        d.given,
        method=method,
        categorical=d.cats.intersection(cols),
        positive_label=d.labels[1],
        baseline=None if margin is None else margin[screen],
        cv=d.cv,
        groups=None if d.groups is None else d.groups[screen],
        device=d.device,
        top_k=shortlist_size if screen_hook is None else None,
        p_value=p_value,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        filter_by_q=filter_by_q,
        alpha=alpha,
        random_state=d.seed,
        config=d.cfg,
        **screen_options,
    )
    if screen_hook is not None:
        screen_hook(report, frame, d.y[screen], shortlist_size)
    if screen_hook is not None or "combined_rank" not in report:
        ranking = aggregate(report, d.features)
        annotate(report, ranking)
    else:
        ranking = (
            report.drop_duplicates("feature")
            .loc[
                :,
                [
                    "feature",
                    "combined_rank",
                    "combined_score",
                    "support",
                    "family_support",
                    "available_families",
                ],
            ]
            .sort_values("combined_rank", ignore_index=True)
        )
    duplicate = _unique(frame, ranking.loc[ranking.support > 0, "feature"])
    del frame
    shown = _display(report, selected_only, columns, p_value)
    evaluator = Evaluator(
        d, screen, tune, model, plan, final_metric, stability_blocks if stability else 1
    )
    chosen, ranking, overview, trace = _search(
        evaluator,
        report,
        ranking,
        duplicate,
        top_k,
        shortlist_size,
        min_gain,
        stability,
        single_pass=screen_hook is not None,
    )
    overview["stability_blocks"] = len(evaluator.parts)
    overview["model"] = model
    overview["n_scored"] = len(tune)
    overview["positives"] = int(d.y[tune].sum())
    fits = len(evaluator.cache)
    del evaluator
    row = audit_fixed(
        d,
        np.concatenate([screen, tune]),
        audit,
        chosen,
        model,
        plan,
        final_metric,
        quick=screen_hook is not None,
    )
    row.update(n_screen=len(screen), n_tune=len(tune), n_subsets_evaluated=fits)
    if selected_only:
        ranking = ranking.loc[ranking.recommended].reset_index(drop=True)
    return Recommendation(chosen, ranking, overview, shown, pd.DataFrame([row]), trace, screen, d.n)
