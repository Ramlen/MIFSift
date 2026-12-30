"""Event-level randomization tests for a common family of conditional independence nulls."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import false_discovery_control

from .auto_schema import memory_limit
from .data import _names


def _codes(s, bins):
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > bins:
        values = s.to_numpy(dtype=float, na_value=np.nan)
        ok = np.isfinite(values)
        edges = np.unique(np.quantile(values[ok], np.arange(1, bins) / bins)) if ok.any() else []
        return pd.factorize(np.where(ok, np.searchsorted(edges, values), -1))[0]
    return pd.factorize(s, use_na_sentinel=False)[0]


def _randomizations(y, groups, total, repeats, seed):
    if total <= repeats:
        variants = [list(itertools.combinations(g, int(y[g].sum()))) for g in groups]
        for combo in itertools.product(*variants):
            p = np.zeros_like(y)
            for block in combo:
                p[list(block)] = 1
            yield p
    else:
        rng = np.random.default_rng(seed)
        for _ in range(repeats):
            p = y.copy()
            for g in groups:
                p[g] = rng.permutation(y[g])
            yield p


def event_tests(
    data,
    target,
    features,
    *,
    event_id=None,
    strata=None,
    event_order=None,
    methods=("mi", "pearson"),
    bins=8,
    n_permutations=999,
    adjustment="by",
    exchangeable=False,
    alpha=0.05,
    random_state=42,
):
    """Test fixed binned features against binary event labels, with a joint method family."""
    if not isinstance(exchangeable, (bool, np.bool_)):
        raise ValueError("exchangeable requires a boolean assertion")
    names = _names(features)
    strata = _names(strata)
    methods = _names(methods)
    if (
        not methods
        or set(methods) - {"mi", "pearson"}
        or len(set(methods)) != len(methods)
        or not names
        or len(set(names)) != len(names)
        or set(names) & set([event_id, target, event_order, *strata])
    ):
        raise ValueError("Specify distinct predictors and methods mi or pearson")
    if (
        not isinstance(bins, int)
        or bins < 2
        or not isinstance(n_permutations, int)
        or n_permutations < 1
        or not 0 < alpha < 1
    ):
        raise ValueError("Invalid bins, permutation count or alpha")
    if adjustment not in ("by", "bonferroni", None):
        raise ValueError("Choose by, bonferroni or None")
    if event_id is None and event_order is not None:
        raise ValueError("event_order requires event_id")
    if target in strata or target == event_id or event_id in strata:
        raise ValueError("Separate event identities, labels and strata")
    if data[[target, *strata]].isna().any().any():
        raise ValueError("Labels and strata must be complete")
    frame = data
    if event_id is not None:
        if data[event_id].isna().any():
            raise ValueError("Missing event_id")
        columns = [target, *strata]
        if event_order is None:
            columns += names
        elif (
            data[event_order].isna().any()
            or data.duplicated([event_id, event_order]).any()
            or event_order == target
        ):
            raise ValueError("Use a unique predeclared label-blind event order")
        if (
            (data.groupby(event_id, sort=False, observed=True)[columns].nunique(dropna=False) > 1)
            .any()
            .any()
        ):
            raise ValueError(
                "Within-event variation. Fix a representation or supply event_order for states"
            )
        if event_order is not None:
            frame = data.sort_values(event_order, kind="stable")
        frame = frame.drop_duplicates(event_id)
    y = pd.factorize(frame[target])[0]
    if not len(y) or y.max() != 1:
        raise ValueError("Binary labels required")
    if strata:
        groups = list(frame.groupby(strata, sort=False, observed=True).indices.values())
    else:
        groups = [np.arange(len(y))]
    total = 1
    for g in groups:
        m = int(y[g].sum())
        # Stop once the exact enumeration budget cannot be met.
        factor = 1
        for h in range(min(m, len(g) - m)):
            factor = factor * (len(g) - h) // (h + 1)
            if total * factor > n_permutations:
                break
        total *= factor
        if total > n_permutations:
            break
    exact = total <= n_permutations
    count = total if exact else n_permutations
    if exact and len(y) * total * 32 > memory_limit() // 4:
        raise MemoryError("Use fewer random permutations for this event table")
    rows = []
    for feature in names:
        code = _codes(frame[feature], bins)
        counts = np.bincount(code)
        expected = counts[:, None] * np.bincount(y)[None, :] / len(y)

        def statistic(labels, code=code, counts=counts, expected=expected):
            # One table per permutation. Label margins are fixed after event reduction.
            offsets = (2 * len(counts) * np.arange(len(labels)))[:, None]
            cells = 2 * code + labels + offsets
            joint = np.bincount(cells.ravel(), minlength=2 * len(labels) * len(counts)).reshape(
                len(labels), -1, 2
            )
            mi = xlogy(joint, joint / expected).sum(axis=(1, 2)) / len(code)
            pearson = (((joint - expected) ** 2) / expected).sum(axis=(1, 2)) / len(code)
            return np.column_stack((mi, pearson))

        original = statistic(y[None, :])[0]
        extreme = np.zeros(2, dtype=int)
        batch = min(256, memory_limit() // (96 * len(y) + 192 * len(counts)))
        if batch < 1:
            raise MemoryError("Use fewer events or levels")
        draws = _randomizations(y, groups, total, n_permutations, random_state)
        for start in range(0, count, batch):
            sample = np.stack(list(itertools.islice(draws, batch)))
            extreme += (statistic(sample) >= original - 1e-12).sum(axis=0)
        for method in methods:
            j = 0 if method == "mi" else 1
            tail = (extreme[j] + int(not exact)) / (count + int(not exact))
            rows.append(
                dict(
                    feature=feature,
                    method=method,
                    score=original[j],
                    events=len(y),
                    permutations=count,
                    exact=exact,
                    tail=tail,
                    strata=len(groups),
                    hypothesis="event_independence_within_strata",
                )
            )
    report = pd.DataFrame(rows)
    report["p_value"] = report["tail"] if exchangeable else np.nan
    report["adjusted_p"] = np.nan
    if exchangeable:
        if adjustment == "by":
            report["adjusted_p"] = false_discovery_control(report["tail"].to_numpy(), method="by")
        elif adjustment == "bonferroni":
            report["adjusted_p"] = np.minimum(1.0, report["tail"] * len(report))
    report["adjustment"] = adjustment if exchangeable else None
    report["reject"] = report["adjusted_p"].le(alpha) if exchangeable and adjustment else pd.NA
    return report.sort_values("tail", kind="stable", ignore_index=True)
