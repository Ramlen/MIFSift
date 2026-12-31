"""Family-balanced rank aggregation. No comparisons between raw score scales."""

from __future__ import annotations

import numpy as np
import pandas as pd

_FAMILIES = {
    "information": ("mi", "stats", "g_test", "sklearn_mi"),
    "association": ("chi2", "hellinger", "iv", "balanced_js", "ks", "cvm", "xi"),
    "interaction": ("pair_mi", "unique_mi", "shapley_mi"),
    "sequential": ("mrmr", "cmim", "jmi"),
    "correlation": (
        "pearson",
        "spearman",
        "kendall",
        "anova",
        "partial_pearson",
        "partial_spearman",
    ),
    "direct": ("raw_roc_auc", "raw_ap", "raw_pr_auc"),
    "newton": ("newton", "oof_bins", "ap", "roc_auc", "pr_auc", "precision_at_k", "recall_at_fpr"),
    "trees": ("tree", "boost", "extra_trees", "permutation", "loco"),
    "catboost": ("catboost", "catboost_batch"),
    "neural": ("mine", "minerva", "masked_mine"),
}
FAMILY = {m: f for f, members in _FAMILIES.items() for m in members}


def aggregate(report, features):
    """Average available method votes within families, then available family votes.

    Ineligible but measurable candidates receive zero. Inapplicable methods abstain.
    Use the actual path for greedy methods whose scores change at every step.
    """
    votes = {}
    supported = np.zeros(len(features), dtype=int)
    for name, rows in report.groupby("method", sort=False):
        if name == "entropy":
            continue
        rows = rows.set_index("feature").reindex(features)
        valid = rows.score.notna()
        n = int(valid.sum())
        if not n:
            continue
        rank = rows["rank"] if FAMILY[name] == "sequential" else rows.score.rank(ascending=False)
        vote = np.where(rows.selected, (n + 1 - rank.to_numpy()) / n, 0.0)
        vote[~valid.to_numpy()] = np.nan
        supported += rows.selected.to_numpy(dtype=int)
        votes.setdefault(FAMILY[name], []).append(vote)

    def average(values):
        a = np.stack(values) if values else np.empty((0, len(features)))
        n = np.isfinite(a).sum(axis=0)
        return np.divide(np.nansum(a, axis=0), n, out=np.full(len(features), np.nan), where=n > 0)

    scores = [average(v) for v in votes.values()]
    n_families = sum((x > 0 for x in scores), start=np.zeros(len(features), dtype=int))
    available = sum((np.isfinite(x) for x in scores), start=np.zeros(len(features), dtype=int))
    ranked = pd.DataFrame(
        dict(
            feature=features,
            combined_score=np.nan_to_num(average(scores)),
            support=supported,
            family_support=n_families,
            available_families=available,
        )
    )
    ranked = ranked.sort_values(
        ["combined_score", "family_support"], ascending=False, kind="stable", ignore_index=True
    )
    ranked.insert(1, "combined_rank", np.arange(1, len(ranked) + 1))
    return ranked


def annotate(report, ranking):
    lookup = ranking.set_index("feature")
    for col in lookup:
        report[col] = report.feature.map(lookup[col])
    return report
