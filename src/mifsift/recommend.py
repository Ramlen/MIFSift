"""Compare selectors and validate a small set of complementary predictors."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .api import _display, select
from .asof import AsOfSplit, split_features
from .consensus import FAMILY, aggregate, annotate
from .cost_search import CostModel, cost_search
from .data import Config, Data
from .discovery_input import replay, validate_periods
from .memory_guard import guard_table
from .models import external_margin
from .objective import Objective
from .temporal import ForwardCV, decision, mode, protect_target, within_time
from .tournament import budgeted, compete
from .validation import Evaluator, audit_fixed, model_plan, partitions

_COST_SEARCH = ("stochastic", "pareto")
_TOURNAMENT = ("tournament", "conditional_tournament")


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
        """The policy result. An unconfirmed proposal is flagged in audit.fallback."""
        if self.audit.iloc[0].get("fallback", False):
            return list(self.selected_features)
        return self.confirmed_features

    @property
    def confirmed_features(self):
        """Return only the locked set that passed validation, irrespective of policy."""
        row = self.audit.iloc[0]
        if not row.get(
            "confirmed", row.status == "improved" and not row.get("quick_rejected", False)
        ):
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
    allow_fallback=False,
    strategy="search",
    pricing=None,
    search_budget=64,
    random_state=42,
):
    """Compare equal-budget proposals, greedy additions and backward pruning."""
    eligible = [c for c in ranking.loc[ranking.support > 0, "feature"] if c not in duplicate]
    if pricing is not None:
        ranking["cost"] = [pricing.cost((c,)) for c in ranking.feature]
        eligible = [c for c in eligible if pricing.feasible((c,))]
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
                window_gains=evaluator.window_gains(names),
            )
        )

        if pricing is not None:
            trace[-1].update(
                strategy=strategy, cost=pricing.cost(names), pareto=False, search_trial=False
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
                window_gains=evaluator.window_gains(names),
            )
        )
        if pricing is not None:
            overview[-1].update(strategy=strategy, cost=pricing.cost(names))
        record(source, names)
        return names

    if pricing is not None:
        search = cost_search(
            pool,
            quality,
            strategy=strategy,
            top_k=limit,
            pricing=pricing,
            search_budget=search_budget,
            random_state=random_state,
        )
        frontier = set(search.frontier)
        for trial in search.trials:
            record(trial.action, trial.features)
            trace[-1].update(pareto=trial in frontier, search_trial=True)
        chosen = proposal(strategy, "cost_search", search.features, len(search.features))
    else:
        alternatives = [()]
        for method, rows in report.groupby("method", sort=False):
            names = rows.loc[rows.selected, "feature"].tolist()
            alternatives.append(
                proposal(method, FAMILY.get(method, "diagnostic"), names, len(names))
            )
        alternatives.append(proposal("combined", "aggregate", eligible, len(eligible)))

        if "within_time_mi" in ranking:
            local = (
                ranking.loc[ranking.within_time_mi > 0]
                .sort_values("within_time_mi", ascending=False, kind="stable")["feature"]
                .tolist()
            )
            if local:
                alternatives.append(proposal("within_time_mi", "temporal", local, len(local)))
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

    weak_tuning = False
    if not chosen and allow_fallback and eligible:
        # The winner is frozen here, before reading any audit outcome. Keep hard
        # screening constraints, including target-proxy, redundancy and q filters.
        viable = [names for names in evaluator.cache if names]
        if viable:
            chosen = max(viable, key=preferable)
            weak_tuning = True
            record("best_nonempty", chosen)
            reduced = {c: tuple(x for x in chosen if x != c) for c in chosen}
            contribution = {c: evaluator.delta(chosen, subset) for c, subset in reduced.items()}
            spread = {c: evaluator.spread(chosen, subset) for c, subset in reduced.items()}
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
    if pricing is not None and pricing.max_cost is not None:
        ranking.loc[ranking.cost > pricing.max_cost, "decision"] = "over_budget"
    ranking = ranking.sort_values(
        ["recommended", "loss_if_removed", "combined_rank"],
        ascending=[False, False, True],
        ignore_index=True,
    )
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    return selected, ranking, pd.DataFrame(overview), pd.DataFrame(trace), weak_tuning


def recommend(
    data,
    target,
    features=None,
    conditional=None,
    *,
    method=None,
    strategy="search",
    costs=None,
    resources=None,
    resource_costs=None,
    max_cost=None,
    search_budget=64,
    elimination=False,
    chronological=None,
    time_windows=3,
    on_failure="warn",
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
    metric_data=None,
    greater_is_better=True,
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
    discovery=None,
    context=None,
    **screen_options,
) -> Recommendation:
    """Screen, tune and audit binary additions on three disjoint samples.

    split: positional (screen, tune, audit) indices or boolean masks. Internal cv is
        relative to the screening sample. Pass chronological splits for time series.
        With ordered rows the defaults are contiguous and chronological.
    strategy: "search" compares proposals and individual changes. "tournament"
        refits each competing selector on expanding history and chooses one
        policy by its weighted future gains. Its last refit excludes the audit.
        "conditional_tournament" also checks several prefix sizes for each selector
        and requires a baseline or protected features. "stochastic" samples
        greedy additions. "pareto" evolves a frontier of gain versus cost.
    costs: non-negative direct prices for all candidates, default one per feature.
    resources: map features to resource names. Conditional resources are prepaid.
    resource_costs: one-off price for each shared resource in resources.
    max_cost: hard upper bound on additional cost. None means unlimited.
    search_budget: maximum nonempty trials for stochastic or pareto search.
        Excludes the baseline, backward checks and final audit.
    elimination: halve the field between windows, retaining ties and at least two
        finalists. Off by default. Available in both full tournament modes.
    chronological: None detects ordered explicit splits and uses time order by
        default on ungrouped data. False requests independent observations.
    time_windows: maximum tuning periods, weighted from 1 to n in time order.
        Use 1 for a pooled score. No audit labels participate in subset search.
    on_failure: "warn" allows a flagged provisional answer only when starting
        from scratch. "reject" always requires a successful independent audit.
    top_k: maximum number of new features per proposal and final set.
    shortlist_size: limit for greedy search. Each method's top-k is also tested jointly.
    min_gain: penalty per retained feature in units of the final metric.
    stability: extra pruning threshold in units of paired block variability. Zero disables it.
    stability_blocks: maximum number of disjoint validation blocks.
    final_model: auto (CatBoost when installed), catboost or sklearn boost.
    final_metric: built-in objective or fn(y_true, y_score, **metric_data).
    metric_data: map keyword names to columns or row-aligned vectors.
    greater_is_better: set False to minimize callable metrics, e.g. monetary loss.
    discovery: fitted RuleSelector, PatternSelector, or a list of them. Fit on
        earlier, separate data. Only generated columns and explicit features
        compete. Never pass a generator trained on tune or audit outcomes.
    context: strictly earlier raw events for frozen PatternSelector instances.
    Other selector arguments, including metric, control discovery only.
    """
    data, features, event_times = replay(data, target, features, discovery, context)
    if event_times:
        if chronological is not None and not chronological:
            raise ValueError("Pattern discovery requires chronological recommendation")
        chronological = True
    for key, value in (
        ("top_k", top_k),
        ("shortlist_size", shortlist_size),
        ("stability_blocks", stability_blocks),
        ("search_budget", search_budget),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not np.isfinite(min_gain) or min_gain < 0:
        raise ValueError("min_gain must be non-negative and finite")
    if not np.isfinite(stability) or stability < 0:
        raise ValueError("stability must be non-negative and finite")
    objective = Objective(final_metric, greater_is_better, parameter="final_metric")
    if isinstance(columns, str):
        if columns not in ("all", "compact"):
            raise ValueError("columns must be all, compact or a list of output names")
    else:
        columns = list(columns)
        if not columns or len(columns) != len(set(columns)):
            raise ValueError("columns must contain unique output names")
    guard_table("recommend", data, 32)
    features = split_features(split, data, features, conditional, target, baseline, groups)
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
        defer_object_types=True,
        _plan=split if isinstance(split, AsOfSplit) else None,
        metric_data=metric_data,
        greater_is_better=greater_is_better,
    )
    d.objective = objective
    if d.k != 2:
        raise ValueError("recommend requires a binary target. Use select for multiclass screening")
    if strategy not in ("search", *_TOURNAMENT, *_COST_SEARCH):
        raise ValueError(
            "strategy must be search, tournament, conditional_tournament, stochastic or pareto"
        )
    pricing = None
    if strategy in _COST_SEARCH:
        pricing = CostModel(
            d.features,
            costs=costs,
            resources=resources,
            resource_costs=resource_costs,
            max_cost=max_cost,
            conditional=d.given,
        )
    elif (
        any(v is not None for v in (costs, resources, resource_costs, max_cost))
        or search_budget != 64
    ):
        raise ValueError(
            "Cost parameters and search_budget require strategy='stochastic' or 'pareto'"
        )
    if not isinstance(elimination, (bool, np.bool_)):
        raise ValueError("elimination must be boolean")
    if elimination and strategy not in _TOURNAMENT:
        raise ValueError("elimination requires a tournament strategy")
    if strategy == "conditional_tournament" and baseline is None and not d.given:
        raise ValueError("conditional_tournament requires conditional features or a baseline")
    if method is None:
        method = {
            "tournament": ("mi", "mrmr", "jmi", "anova", "sklearn_mi", "extra_trees"),
            "conditional_tournament": ("mi", "jmi", "cmim", "anova", "extra_trees", "newton"),
            "search": ("mi", "raw_ap", "newton", "anova", "jmi", "sklearn_mi", "extra_trees"),
        }["search" if pricing is not None else strategy]
    elif not isinstance(method, str):
        method = tuple(method)
    d.temporal = mode(d, split, chronological)
    if isinstance(split, AsOfSplit):
        if not d.temporal or not isinstance(cv, int):
            raise ValueError("AsOfSplit requires chronological mode and an integer cv")
        d.asof = split
    parts = partitions(d, split)
    if event_times:
        validate_periods(event_times, parts)
    d.resolve_types(parts[0])
    if strategy in _TOURNAMENT:
        if not d.temporal:
            raise ValueError("A tournament requires chronological splits")
        if not isinstance(cv, int) and not hasattr(cv, "split"):
            d.cv = list(cv)
    return _run(
        d,
        parts,
        method=method,
        strategy=strategy,
        pricing=pricing,
        search_budget=search_budget,
        elimination=elimination,
        time_windows=time_windows,
        on_failure=on_failure,
        final_model=final_model,
        final_metric=objective.key,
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
    time_windows,
    on_failure,
    screen_hook=None,
    strategy="search",
    pricing=None,
    search_budget=64,
    elimination=False,
):
    """Run on absolute row positions so subsampled reports retain their original scope."""
    if (
        not isinstance(time_windows, int)
        or isinstance(time_windows, bool)
        or not 1 <= time_windows <= 32
    ):
        raise ValueError("time_windows must be an integer in [1,32]")
    if on_failure not in ("warn", "reject"):
        raise ValueError("on_failure must be 'warn' or 'reject'")
    screen, tune, audit = parts
    time_windows = time_windows if d.temporal else 1
    scratch = not d.given and d.base_margin is None and d.base_model is None
    allow_fallback = scratch and on_failure == "warn"

    model, plan = model_plan(final_model, d.device)
    d.infer, d.B, d.level, d.alpha = p_value, n_bootstrap, confidence_level, alpha
    margin = external_margin(d)
    cols = d.features + d.given

    def discover(rows, final, active=None):
        frame = d.subset_frame(rows, cols)
        # A later tournament refit must retain the original discovery schema.
        for col in d.numeric_objects:
            frame[col] = d.numeric_values(col, frame[col])
        proxies = protect_target(d.features, frame, d.y[rows])
        if proxies:
            # A target copy can suppress every other candidate on a greedy path.
            # Neutralize before the first selector sees it, preserving a report row.
            frame = frame.copy(deep=False)
            for col in proxies:
                frame[col] = 0
        report = select(
            frame,
            d.labels[d.y[rows]],
            d.features,
            d.given,
            method=method if active is None else active,
            categorical=d.cats.intersection(cols),
            positive_label=d.labels[1],
            baseline=None if margin is None else margin[rows],
            cv=d.asof.cv(rows, d.cv)
            if hasattr(d, "asof")
            else ForwardCV(d.cv)
            if d.temporal
            else d.cv,
            groups=None if d.groups is None else d.groups[rows],
            device=d.device,
            top_k=None
            if pricing is not None or (screen_hook is not None and strategy == "search")
            else shortlist_size,
            p_value=p_value if final or filter_by_q else False,
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            filter_by_q=filter_by_q,
            alpha=alpha,
            random_state=d.seed,
            config=d.cfg,
            metric_data={k: v[rows] for k, v in d.metric_data.items()}
            if callable(screen_options.get("metric")) or callable(d.cfg.cat_metric)
            else None,
            greater_is_better=d.greater_is_better,
            **screen_options,
        )
        if proxies:
            bad = report.feature.isin(proxies)
            report.loc[bad, ["selected", "reason"]] = [False, "target_proxy"]
            report.loc[bad, "score"] = np.nan
        if screen_hook is not None:
            screen_hook(report, shortlist_size)
        ranking = aggregate(report, d.features)
        annotate(report, ranking)
        eligible = ranking.loc[ranking.support > 0, "feature"].tolist()
        if pricing is not None:
            # Keep the cheapest standalone copy when the discovery values coincide.
            eligible.sort(key=lambda c: pricing.cost((c,)))
        duplicate = _unique(frame, eligible)
        return report, ranking, duplicate, proxies

    winner = None
    profile_rows = screen
    if strategy in ("auto", "tournament") and screen_hook is not None:
        chosen, ranking, overview, report, trace, winner, weak_tuning, fits = budgeted(
            d,
            screen,
            tune,
            discover,
            model,
            plan,
            top_k,
            time_windows,
            allow_fallback,
            guard=strategy == "auto",
        )
        n_windows = int(overview.time_windows.iloc[0])
        shown = _display(report, selected_only, columns, p_value)
    elif strategy in _TOURNAMENT:
        chosen, ranking, overview, report, trace, winner, weak_tuning, fits = compete(
            d,
            screen,
            tune,
            discover,
            model,
            plan,
            final_metric,
            top_k,
            time_windows,
            min_gain,
            stability,
            allow_fallback and min_gain == 0 and stability == 0,
            elimination=elimination,
            conditional=strategy == "conditional_tournament",
        )
        n_windows = int(overview.time_windows.iloc[0])
        shown = _display(report, selected_only, columns, p_value)
        profile_rows = np.concatenate((screen, tune))
    else:
        report, ranking, duplicate, proxies = discover(screen, True)
        eligible = ranking.loc[ranking.support > 0, "feature"].tolist()
        if pricing is None and time_windows > 1 and scratch and report.method.nunique() > 1:
            frame = d.subset_frame(screen, cols)
            scores = within_time(
                d, frame, screen, [c for c in eligible if c not in duplicate], time_windows
            )
            if scores:
                ranking["within_time_mi"] = ranking.feature.map(scores)
                report["within_time_mi"] = report.feature.map(scores)
            del frame
        shown = _display(report, selected_only, columns, p_value)
        evaluator = Evaluator(
            d,
            screen,
            tune,
            model,
            plan,
            final_metric,
            stability_blocks if stability else 1,
            time_windows=time_windows,
        )
        chosen, ranking, overview, trace, weak_tuning = _search(
            evaluator,
            report,
            ranking,
            duplicate,
            top_k,
            shortlist_size,
            min_gain,
            stability,
            single_pass=screen_hook is not None,
            strategy=strategy,
            pricing=pricing,
            search_budget=search_budget,
            random_state=d.seed,
            allow_fallback=allow_fallback
            and min_gain == 0
            and (not stability or screen_hook is not None),
        )
        ranking.loc[ranking.feature.isin(proxies), "decision"] = "target_proxy"
        overview["stability_blocks"] = len(evaluator.parts)
        n_windows = max(1, len(evaluator.windows))
        overview["time_windows"] = n_windows
        overview["window_weights"] = [tuple(evaluator.weights) or (1.0,)] * len(overview)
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
    if hasattr(d, "asof"):
        row.update(
            {
                name + "_coverage": float(rate)
                for name, rate in zip(d.asof.report.stage, d.asof.report.coverage)
            }
        )
    row.update(
        strategy=strategy,
        winner=winner,
        elimination=bool(elimination),
        n_eliminated=int(overview.eliminated.sum()) if elimination else 0,
        winning_prefix=int(overview.loc[overview.winner, "prefix"].item()) if winner else None,
        n_selector_evaluations=int(
            len(report.method.unique())
            if screen_hook is not None or strategy not in _TOURNAMENT
            else trace[["method", "window"]].drop_duplicates().shape[0] + report.method.nunique()
        ),
        chronological=d.temporal,
        time_windows=n_windows,
        screen_prevalence=float(d.y[screen].mean()),
        tune_prevalence=float(d.y[tune].mean()),
        audit_prevalence=float(d.y[audit].mean()),
        on_failure=on_failure,
    )
    if pricing is not None:
        row.update(
            cost=pricing.cost(chosen),
            max_cost=pricing.max_cost,
            search_budget=search_budget,
            search_evaluations=int(trace.search_trial.sum()) - 1,
        )
    if d.objective.metadata:
        row.update(d.objective.metadata)
        for table in (overview, trace):
            table["metric"] = final_metric
            for key, value in d.objective.metadata.items():
                table[key] = value
    decision(row, allow_fallback, weak_tuning)
    if selected_only:
        ranking = ranking.loc[ranking.recommended].reset_index(drop=True)
    return Recommendation(
        chosen, ranking, overview, shown, pd.DataFrame([row]), trace, profile_rows, d.n
    )
