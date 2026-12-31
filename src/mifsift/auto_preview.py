"""Screen the exploratory Pareto proposals before spending a full model fit."""

from __future__ import annotations

import numpy as np
from threadpoolctl import threadpool_limits

from .cost_search import cost_search


def _sample(y, cap):
    """Ordered stratified train sample. Keep scarce events and undo changed odds."""
    rng = np.random.default_rng(42)
    counts = np.bincount(y)
    quota = np.minimum(counts, cap // 2)
    if quota.sum() < cap:
        quota[np.argmax(counts)] += cap - quota.sum()
    rows = np.sort(
        np.concatenate(
            [rng.choice(np.flatnonzero(y == k), m, replace=False) for k, m in enumerate(quota)]
        )
    )
    return rows, (counts / quota)[y[rows]]


def promote(search, shortlist, limit, budget):
    """Small supervised screening pass. It has no reference to the outer audit.

    Restrict this approximation to well-supported, sufficiently large binary
    searches. Keep the same tuning rows, clock, weights and block objective.
    """
    from .auto_search import _Probe

    p = search.probe
    s = p.start
    cap = 6144
    if (
        len(shortlist) < 6
        or s < 2 * cap
        or len(p.keys) != 2
        or not p.valid
        or min(np.bincount(p.y[:s])) < 32
        or (len(p.y) - s + cap) * (len(shortlist) * 48 + 160) > search.memory // 6
    ):
        return None
    train, weights = _sample(p.y[:s], cap)
    rows = np.r_[train, np.arange(s, len(p.y))]
    if p.train_weight is not None:
        weights *= p.train_weight[train]

    class Frame:
        def __getitem__(self, name):
            return p.values[name].iloc[rows]

    proxy = _Probe(Frame(), p.y[rows], cap, len(rows), search.memory // 6, p.time, preview=True)
    proxy.train_weight = weights / weights.mean()
    proxy.eval_weight = p.eval_weight

    with threadpool_limits(limits=1, user_api="openmp"):
        res = cost_search(
            shortlist,
            lambda names: proxy.score(names)[0],
            strategy="pareto",
            top_k=limit,
            search_budget=budget,
            random_state=42,
        )
    search.preview_fits = proxy.fits
    candidates = [
        t for t in res.trials if t.features and frozenset(t.features) not in search.unique
    ]
    candidates.sort(key=lambda t: (-t.score, len(t.features)))
    # Reserve one of four full evaluations for a compact contender.
    chosen = {t.features for t in candidates[:3]}
    other = [t for t in candidates if t.features not in chosen]
    if other:
        compact = next((t for t in other if len(t.features) <= 2), other[0])
        chosen.add(compact.features)
    for t in candidates:
        selected = t.features in chosen
        search.previews.append(
            dict(
                features=t.features,
                preview_score=t.score,
                train_rows=cap,
                tune_rows=len(rows) - cap,
                promoted=selected,
                reason="full_evaluation" if selected else "preview_only",
            )
        )
    return [t.features for t in candidates if t.features in chosen]


def ranked_signals(search, names, clock=None, released=None):
    """Replicate ordered nonlinear signals on two disjoint discovery periods.

    No pooling of per-method p-values. The cut is a proposal heuristic and
    the existing probe still has to evaluate any proposed model.
    """
    import pandas as pd

    from .kolmogorov import _scores

    fields = ["feature", "early_xi", "late_xi", "strength", "proposed"]
    p = search.probe
    if not p.valid or len(p.keys) != 2 or p.train_weight is not None or len(search.y) < 512:
        return pd.DataFrame(columns=fields)
    rows = search.fast_sample
    if len(rows) > 16384 or len(rows) * 160 > search.memory // 8:
        return pd.DataFrame(columns=fields)
    early, late = np.array_split(rows, 2)
    if clock is not None:
        cutoff = clock[late[0]]
        early = early[clock[early] < cutoff]
        if released is not None:
            times = released[early]
            early = early[(times != np.iinfo(np.int64).min) & (times < cutoff)]
    if min(np.bincount(search.y[part], minlength=2).min() for part in (early, late)) < 12:
        return pd.DataFrame(columns=fields)
    width = min(len(names), 192)
    names = list(names)
    records = []
    for i in np.linspace(0, len(names) - 1, width, dtype=int):
        c = names[i]
        series = search.values[c]
        if not pd.api.types.is_numeric_dtype(series):
            continue
        scores = []
        for idx in (early, late):
            x = series.iloc[idx].to_numpy(dtype=float, na_value=np.nan)
            if not np.isfinite(x).all():
                x = np.where(np.isfinite(x), x, -np.inf)
            order = np.argsort(x)
            sorted_x = x[order]
            ends = np.r_[np.flatnonzero(sorted_x[1:] != sorted_x[:-1]), len(x) - 1]
            y = search.y[idx][order]
            scores.append(_scores(y, ends, np.diff(ends, prepend=-1), int(y.sum()), ("xi",))["xi"])
        records.append((c, *scores, min(scores), False))
    df = pd.DataFrame(records, columns=fields).sort_values(
        "strength", ascending=False, kind="stable", ignore_index=True
    )
    threshold = max(0.02, np.sqrt(2 * np.log(max(20 * width, 20)) / min(len(early), len(late))))
    df.attrs.update(threshold=threshold, early_rows=len(early), later_rows=len(late))
    novel = (df.strength > threshold) & ~df.feature.isin(search.shortlist[:4])
    df.loc[df.index[novel][:3], "proposed"] = True
    return df
