"""One public entry point and one tidy report across all feature selectors."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .association import ASSOCIATION, association
from .classical import CLASSICAL, classical
from .consensus import aggregate, annotate
from .data import Config, Data
from .dependence import PARTIAL
from .devices import describe, resolve, row_workers, torch_module
from .direct import DIRECT, direct
from .discovery_input import replay
from .forest import extra_trees
from .inference import FIELDS, adjusted, greedy_tests, screen_tests
from .information import ForwardCache, Screen, forward
from .interactions import interactions
from .kolmogorov import ORDERED, ordered_scores
from .memory_guard import guard_methods, guard_table
from .metrics import statistics
from .models import cat_extension, predictive, report_predictive
from .normalization import MODES
from .objective import RANKING, Objective
from .paired import prepare

CORRELATIONS = ("pearson", "spearman", "kendall")
FILTERS = ("mi", "stats", "entropy", *CORRELATIONS)
FORWARD = ("mrmr", "jmi", "cmim")
PROBES = (
    "tree",
    "boost",
    "newton",
    "catboost",
    "catboost_batch",
    "permutation",
    "loco",
    "oof_bins",
)
NEURAL = ("mine", "minerva", "masked_mine")
VECTOR = ("unique_mi", "shapley_mi")
METHODS = (
    FILTERS
    + ASSOCIATION
    + CLASSICAL
    + ("extra_trees", "pair_mi", *ORDERED)
    + FORWARD
    + DIRECT
    + RANKING
    + PROBES
    + NEURAL
    + VECTOR
    + PARTIAL
)


def _equal_nonmissing(a, b):
    for offset in range(0, len(a), 131072):
        x = a.iloc[offset : offset + 131072]
        y = b.iloc[offset : offset + 131072]
        seen = x.notna()
        if (
            not seen.equals(y.notna())
            or not x[seen].astype(object).eq(y[seen].astype(object)).all()
        ):
            return False
    return True


def _duplicates(d):
    if not d.given:
        return set()
    # Test cheap samples first. Confirm equality on all rows, never on a sample alone.
    idx = np.linspace(0, d.n - 1, min(d.n, 64), dtype=int)
    lookup = {}

    def signature(c):
        return tuple(None if pd.isna(x) else x for x in d.frame[c].iloc[idx].tolist())

    for col in d.given:
        lookup.setdefault(signature(col), []).append(col)
    dup = set()
    for col in d.features:
        for old in lookup.get(signature(col), []):
            a, b = d.frame[col], d.frame[old]
            if a.equals(b) or _equal_nonmissing(a, b):
                dup.add(col)
                break
    return dup


def _filter(rows, method):
    out = []
    for r in rows:
        rec = r.copy()
        if method not in ("mi", "stats"):
            for key in ("p_value", "q_value", "passes_fdr"):
                rec.pop(key, None)
            if "mi_normalization" in rec:
                rec.pop("mi_normalization")
                rec.pop("mi_denominator")
                for mode in MODES:
                    rec.pop("score_" + mode, None)
        if method in CORRELATIONS:
            nominal = "eta" in r
            key = "eta" if nominal else method
            rec.update(metric="eta" if nominal else "abs_" + method, score=abs(r[key]))
        elif method == "entropy":
            rec.update(metric="feature_entropy", score=r["feature_entropy"])
        out.append(rec)
    return out


def _finalize(d, method, rows, duplicates, top_k, min_score, min_positive_folds):
    for row in rows:
        name = row["feature"]
        row.update(describe(row.get("device", "cpu")))
        row.update(d.profile(name), method=method, duplicate_of_conditional=name in duplicates)
        if not row.get("unavailable") and not np.isfinite(row["score"]):
            raise FloatingPointError(f"Nonfinite {method} score for {name!r}")
        if d.k == 2:
            row.update(positive_label=d.labels[1], prevalence=d.prevalence)
    if method not in FORWARD:
        rows.sort(key=lambda r: np.inf if r.get("unavailable") else -r["score"])
    keep = []
    chosen = 0
    for rank, row in enumerate(rows, 1):
        if row.get("unavailable"):
            reason = row["unavailable"]
        elif row["constant"]:
            reason = "constant"
        elif row["duplicate_of_conditional"] or row.get("redundant", False):
            reason = "redundant"
        elif method == "entropy":
            reason = "diagnostic_only"
        elif method in DIRECT and row["score"] <= row["null_score"] + 1e-14:
            reason = "no_lift"
        elif row["score"] <= min_score:
            reason = "below_threshold"
        elif method in ("catboost_batch", "permutation") and row["batch_" + row["metric"]] <= 0.0:
            reason = "batch_no_gain"
        elif (
            row["metric"] == "delta_logloss"
            and row.get("calibrated_delta_logloss", np.inf) <= 1e-12
        ):
            reason = "calibration_only"
        elif d.filter_by_q and not row.get("passes_fdr", False):
            reason = "fdr" if np.isfinite(row.get("q_value", np.nan)) else "no_test"
        elif "positive_folds" in row and row["positive_folds"] < min_positive_folds:
            reason = "unstable"
        elif not row.get("selected", True) or (top_k is not None and chosen >= top_k):
            reason = "outside_top_k"
        else:
            reason = "selected"
            chosen += 1
        row.update(rank=rank, selected=reason == "selected", reason=reason)
        keep.append(row)
    return keep


@row_workers
def select(
    data,
    target,
    features=None,
    conditional=None,
    *,
    method: str | Sequence[str] = "mi",
    categorical=None,
    positive_label=None,
    baseline=None,
    baseline_kind="logit",
    cv=3,
    groups=None,
    device="auto",
    top_k=None,
    min_score=0.0,
    min_positive_folds=1,
    selected_only=False,
    metric="logloss",
    metric_data=None,
    greater_is_better=True,
    p_value: bool = False,
    n_bootstrap: int = 999,
    confidence_level: float = 0.95,
    filter_by_q: bool = False,
    n_permutations=0,
    alpha=0.05,
    columns="all",
    random_state=42,
    config: Config | None = None,
    discovery=None,
    context=None,
    split=None,
) -> pd.DataFrame:
    """Rank classification features. See README for the score definitions and examples.

    discovery: fitted rules or patterns from separate data. context supplies earlier raw events.
    data: pandas DataFrame, 2D array, or object supporting to_pandas().
    target: column name, column index of an array, or aligned one-dimensional labels.
    features/conditional: candidates and protected predictors (names or integer array columns).
    method: selector name or ordered sequence. Each method has its own ranking and cutoff.
    chi2/g_test/hellinger: rank by bias-corrected Cramer's V, normalized G or Hellinger distance.
    iv/balanced_js: smoothed information value in nats or equal-prior class JS divergence in bits.
    sklearn_mi/anova: CPU estimates of MI over residual target entropy or partial eta-squared.
    partial_pearson/partial_spearman: correlation of numeric and target residuals
        after projecting out the given controls on the original or rank scale.
    extra_trees: joint CPU impurity importance. Its permutation test uses the global null.
    ks/cvm/xi: maximum or integrated class CDF gap, or tie-averaged Chatterjee rank dependence.
    oof_bins: out-of-fold gain of conditional frequency estimates shrunk to their training baseline.
    pair_mi: best corrected joint information gain over the two individual signals.
    unique_mi: information lost when removing a candidate from the full discrete vector.
    shapley_mi: average information added along exact or sampled candidate orders.
    Config(mi_normalization="target", mi_report_all=False): discrete MI score scale and
        optional display of all scales for mi, stats, pair_mi, unique_mi and shapley_mi.
    permutation: loss of held-out quality after permuting one column of a joint booster.
    loco: refit without each candidate and measure the held-out quality gap.
    masked_mine: estimate the held-out gap with one mask-aware joint critic per fold.
    Config(cat_encoding="auto"): select training-only encoders per sklearn feature and fold.
        With cat_order="time" and categorical inputs, keep rows in chronological order.
    baseline: held-out raw binary margins, probabilities (set baseline_kind), or a fitted
        classifier. Used by predictive selectors and explicit risk conditioning.
    cv: stratified fold count, sklearn splitter or iterable of positional (train, validation).
    metric: built-in predictive criterion or fn(y_true, y_score, **metric_data).
        Binary y_score is the event probability. Multiclass scores are a probability matrix.
    metric_data: map keyword names to column names or aligned 1D arrays.
    greater_is_better: False minimizes callable metrics. Built-ins keep their direction.
    p_value: compute tests, per-method adjusted q-values, and confidence intervals.
    confidence_level: two-sided coverage of pointwise intervals (default 0.95).
    n_bootstrap: draws when analytic inference is unavailable (default 999).
    filter_by_q: additionally require q_value <= alpha. Default False, independent of reporting.
    n_permutations: explicit alternative p-test for mi/stats. Also works in legacy standalone mode.
    columns: "all", "compact", or a sequence of output names in the desired order.
    raw_roc_auc/raw_ap/raw_pr_auc: direct comparison of both rank directions, without training.
    roc_auc/ap/pr_auc: improvements of held-out Newton probes as in version 0.1.
    min_positive_folds: minimum count of held-out improvements for predictive/neural selectors.
    Returns: long DataFrame with one row per method/candidate unless selected_only=True.
    """
    data, features, event_times = replay(data, target, features, discovery, context)
    if split is not None:
        from .asof import AsOfSplit, split_features, take_screen

        if not isinstance(split, AsOfSplit) or not isinstance(cv, int):
            raise ValueError("Supply as_of_split and integer cv for direct screen scores")
        if event_times:
            raise ValueError("Materialize historical features before direct screening with a split")
        features = split_features(split, data, features, conditional, target, baseline, groups)
        target, baseline, groups = [take_screen(split, data, v) for v in (target, baseline, groups)]
        if metric_data is not None:
            metric_data = {k: take_screen(split, data, v) for k, v in metric_data.items()}
        data = data.iloc[split[0]]
        cv = split.cv(n_splits=cv)
    aliases = {
        "apr": "ap",
        "cramers_v": "chi2",
        "chi_square": "chi2",
        "average_precision": "ap",
        "raw_apr": "raw_ap",
        "raw_average_precision": "raw_ap",
    }
    methods = [method] if isinstance(method, str) else list(method)
    methods = [aliases.get(m, m) for m in methods]
    if not methods or len(set(methods)) != len(methods) or not set(methods).issubset(METHODS):
        raise ValueError(f"Choose one or more distinct methods from {METHODS}")
    if top_k is not None and (not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1):
        raise ValueError("top_k must be a positive integer or None")
    if (
        not isinstance(n_permutations, int)
        or isinstance(n_permutations, bool)
        or n_permutations < 0
        or not 0 < alpha <= 1
    ):
        raise ValueError("Invalid n_permutations or alpha")
    if not np.isfinite(min_score) or min_score < 0:
        raise ValueError("min_score must be non-negative and finite")
    if (
        not isinstance(min_positive_folds, int)
        or isinstance(min_positive_folds, bool)
        or min_positive_folds < 0
    ):
        raise ValueError("min_positive_folds must be a non-negative integer")
    if not isinstance(p_value, (bool, np.bool_)) or not isinstance(filter_by_q, (bool, np.bool_)):
        raise ValueError("p_value and filter_by_q must be boolean")
    if not isinstance(n_bootstrap, int) or isinstance(n_bootstrap, bool) or n_bootstrap < 2:
        raise ValueError("n_bootstrap must be an integer >= 2")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be in (0,1)")
    if filter_by_q and not p_value and not (n_permutations and set(methods) <= {"mi", "stats"}):
        raise ValueError("filter_by_q requires p_value=True or explicit mi/stats permutations")
    if isinstance(columns, str) and columns not in ("all", "compact"):
        raise ValueError("columns must be all, compact or a list of output names")
    if not isinstance(columns, str):
        columns = list(columns)
        if not columns or len(set(columns)) != len(columns):
            raise ValueError("columns must contain unique output names")
    if isinstance(metric, str):
        metric = aliases.get(metric, metric)
    objective = Objective(metric, greater_is_better, parameter="predictive metric")
    metric = objective.key
    guard_table("select", data, 16)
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
        metric_data=metric_data,
        greater_is_better=greater_is_better,
    )
    if split is not None:
        d.temporal = True
    if event_times:
        d.temporal = True
        d.event_times = tuple(event_times.values())
    d.objective = objective
    if d.base_margin is not None and not d.given:
        # Use the same frozen score as a conditioning variable for non-predictive filters.
        key = "__mifsift_external_margin__"
        while key in d.frame:
            key += "_"
        d.frame = d.frame.copy(deep=False)
        d.frame[key] = d.base_margin
        d.given = [key]
    d.prevalence = float(d.y.mean()) if d.k == 2 else None
    if d.k != 2:
        allowed = {
            "mi",
            "entropy",
            "chi2",
            "g_test",
            "tree",
            "boost",
            "oof_bins",
            "permutation",
            "loco",
            *CLASSICAL,
            "extra_trees",
            "pair_mi",
            *VECTOR,
            *FORWARD,
            *NEURAL,
        }
        if set(methods) - allowed or (
            metric not in ("logloss", "custom")
            and set(methods) & {"tree", "boost", "permutation", "loco", "oof_bins"}
        ):
            raise ValueError(
                "Multiclass supports mi/entropy/chi2/g_test/sklearn_mi/anova/extra_trees/"
                "pair_mi/unique_mi/shapley_mi/mrmr/jmi/cmim, tree/boost/permutation/loco/oof_bins with "
                "logloss or a callable and neural methods"
            )
    requested = set(methods)
    guard_methods(d, methods)
    d.infer = bool(p_value)
    d.alpha, d.level, d.B, d.filter_by_q = alpha, confidence_level, n_bootstrap, filter_by_q
    d.metric = metric
    d.newton_metrics = requested.intersection(RANKING)
    if "newton" in requested:
        d.newton_metrics.add(metric)
    if d.infer or (n_permutations and requested.intersection(("mi", "stats"))):
        print(
            "MIFSift — включён расчёт p-value. Проверки и оценка неопределённости займут больше времени.",
            flush=True,
        )
    if d.infer and requested.intersection((*RANKING, *PROBES, *NEURAL)):
        prepare(d)
    if (
        d.infer
        and d.groups is not None
        and requested.intersection(
            (
                *FILTERS,
                *PARTIAL,
                *ASSOCIATION,
                *CLASSICAL,
                "extra_trees",
                "pair_mi",
                *ORDERED,
                *VECTOR,
                *FORWARD,
                *DIRECT,
            )
        )
    ):
        import warnings

        warnings.warn(
            "Filter and direct inference assumes independent rows. groups only clusters held-out model tests.",
            UserWarning,
            stacklevel=2,
        )
    duplicates = _duplicates(d)
    need_torch = requested.intersection(
        (*FILTERS, *ASSOCIATION, *FORWARD, *DIRECT, *RANKING, "newton", "oof_bins", *NEURAL)
    )
    backend = resolve(device, neural=bool(requested.intersection(NEURAL))) if need_torch else "cpu"
    d.bin_device = backend
    if requested.intersection(FORWARD) and len(requested) > 1:
        d._code_budget = 64 * 1024**2
    greedy = requested.intersection(FORWARD)
    forward_cache = ForwardCache(greedy) if len(greedy) > 1 else None
    d.want_ranks = d.cfg.extra_metrics or metric in RANKING or bool(requested.intersection(RANKING))
    filters, newton, raw = None, None, None
    screen = associations = vectors = ordered = None
    if (
        not d.infer
        and not d.given
        and backend == "cpu"
        and d.cfg.conditioning != "risk"
        and requested.intersection(DIRECT)
        and requested.intersection(ORDERED)
    ):
        raw = ordered = direct(d, requested, share_order=True)
    tested_mi = None
    all_rows = []
    for name in methods:
        if (
            name in (*FILTERS, *ASSOCIATION, *CLASSICAL, "pair_mi", *ORDERED, *VECTOR)
            and screen is None
        ):
            screen = Screen(d, backend)
            screen.share_tables = bool(
                requested.intersection(FILTERS) and requested.intersection(ASSOCIATION)
            )
        if name == "extra_trees":
            rows = extra_trees(d)
        elif name in PARTIAL:
            from .partial import partial_scores

            rows = partial_scores(d, name)
        elif name in ORDERED:
            if ordered is None:
                ordered = ordered_scores(screen, requested)
            rows = ordered[name]
        elif name == "pair_mi":
            rows = interactions(screen)
        elif name in VECTOR:
            if vectors is None:
                from .multivariate import vector_scores

                vectors = vector_scores(screen, requested.intersection(VECTOR))
            rows = vectors[name]
        elif name in CLASSICAL:
            rows = classical(screen, name)
        elif name in ASSOCIATION:
            if associations is None:
                associations = association(screen, requested)
            rows = associations[name]
        elif name in FILTERS:
            if filters is None:
                filters = screen.mi(n_permutations if requested & {"mi", "stats"} else 0, alpha)
                if requested.intersection(("stats", *CORRELATIONS)):
                    filters = statistics(screen, filters, requested)
            rows = _filter(filters, name)
            if d.infer:
                if name in ("mi", "stats") and tested_mi is not None:
                    rows = [r.copy() for r in tested_mi]
                else:
                    screen_tests(screen, rows, name)
                    if name in ("mi", "stats"):
                        tested_mi = [r.copy() for r in rows]
            elif not n_permutations:
                for r in rows:
                    r.pop("p_value", None)
        elif name in FORWARD:
            rows = forward(d, name, top_k, min_score, backend, forward_cache)
            if d.infer:
                greedy_tests(d, rows, name)
        elif name in DIRECT:
            if raw is None:
                raw = direct(d, requested)
            rows = raw[name]
        elif name in ("tree", "boost"):
            rows = report_predictive(d, predictive(d, name, "cpu"), name, metric, "cpu")
        elif name == "oof_bins":
            from .histogram import oof_bins

            rows = oof_bins(d, backend)
        elif name == "loco":
            from .loco import loco

            rows = loco(d, metric)
        elif name == "permutation":
            from .permutation import permutation

            rows = permutation(d, metric)
        elif name in ("catboost", "catboost_batch"):
            rows = cat_extension(d, name == "catboost_batch", metric)
        elif name == "masked_mine":
            torch_module()
            from .masked import masked_mine

            rows = masked_mine(d, backend)
        elif name in NEURAL:
            torch_module()  # Explain the optional extra before importing PyTorch-dependent classes.
            from .neural import neural

            rows = neural(d, name, backend)
        else:
            if newton is None:
                newton = predictive(d, "newton", backend)
            rows = report_predictive(
                d, newton, "newton", metric if name == "newton" else name, backend
            )
        if d.infer:
            adjusted(d, rows)
        all_rows.extend(_finalize(d, name, rows, duplicates, top_k, min_score, min_positive_folds))
    df = pd.DataFrame(all_rows)
    if len(methods) > 1:
        annotate(df, aggregate(df, d.features))
    shown = _display(df, selected_only, columns, d.infer)
    shown.attrs["mifsift"] = {
        "n_rows": d.n,
        "methods": tuple(methods),
        "categorical": tuple(c for c in d.features if c in d.cats),
        "positive_label": d.labels[1] if d.k == 2 else None,
        "classes": d.k,
        "prevalence": d.prevalence,
    }
    if split is not None:
        shown.attrs["coverage"] = split.report.to_dict("records")
    return shown


def _display(df, selected_only, columns, infer):
    first = [
        "method",
        "rank",
        "feature",
        "score",
        "metric",
        "selected",
        "reason",
        "conditioning",
        "device",
        "n_scored",
    ]
    if selected_only:
        df = df.loc[df.selected].reset_index(drop=True)
    if columns == "compact":
        compact = [
            "method",
            "rank",
            "feature",
            "score",
            "metric",
            "metric_name",
            "greater_is_better",
            "score_up",
            "score_down",
            "direction",
            "pair_partner",
            *PARTIAL,
            "partial_rank",
            "partial_df",
            "mi_normalization",
            "joint_mi",
            "joint_score",
            "joint_states",
            "singleton_fraction",
            "unique_mi",
            "shapley_mi",
            "shapley_exact",
            "vector_duplicate_of",
            "encoder",
            "combined_rank",
            "combined_score",
            "ci_low",
            "ci_high",
            "p_value",
            "q_value",
            "selected",
            "reason",
        ]
        return df[[c for c in compact if c in df]]
    if columns != "all":
        unknown = set(columns) - set(df.columns)
        if unknown:
            raise ValueError(f"Unknown or disabled report columns: {sorted(unknown)}")
        return df[columns]
    if infer:
        first = first[:5] + FIELDS + first[5:]
    return df.reindex(columns=first + [c for c in df.columns if c not in first])
