"""Training-only categorical representations for sklearn models."""

from __future__ import annotations

from copy import copy

import numpy as np
import pandas as pd

from .asof import subset_encoding
from .metrics import evaluate


def _ids(series, tr):
    # Missing and unseen are distinct. No limit on the vocabulary for statistics.
    _, levels = pd.factorize(series.iloc[tr], sort=False)
    codes = levels.get_indexer(series).astype(np.int32) + 2
    codes[series.isna().to_numpy()] = 0
    return codes, len(levels) + 2


def _past(values, keys):
    # The current row is excluded even for the first observation of a category.
    return pd.Series(values).groupby(keys, sort=False).cumsum().to_numpy() - values


def _released_prefix(d, tr, ids, out, targets, frequency, prior, weight):
    """Stable merge of decisions before same-time releases, reindexed to fit rows."""
    plan, absolute = d.encoding_view
    ix = absolute[tr]
    t = plan.clock[ix]
    release = t if frequency else plan.released[ix]
    n = len(ix)
    order = np.argsort(np.r_[t, release], kind="stable")
    arrivals = (order >= n).astype(np.int64)
    keys = ids[order % n]
    pos = np.empty(n, dtype=np.intp)
    ask = order < n
    pos[order[ask]] = np.flatnonzero(ask)
    counts = _past(arrivals, keys)[pos]
    total = arrivals.cumsum()[pos]
    if frequency:
        out[tr, 0] = counts / np.maximum(total, 1)
    else:
        for j, k in enumerate(targets):
            hits = arrivals * (d.y[tr[order % n]] == k)
            previous = _past(hits, keys)[pos]
            history = (
                (hits.cumsum()[pos] + prior) / (total + 1) if d.cfg.cat_prior is None else prior
            )
            out[tr, j] = (previous + weight * history) / (counts + weight)
    return out, [False] * out.shape[1]


def ordered(d, col, tr, *, frequency=False):
    """Causal train values. Evaluation rows use one frozen training dictionary."""
    cfg = d.cfg
    codes, width = _ids(d.frame[col], tr)
    tr = np.asarray(tr)
    train_ids = codes[tr]
    counts = np.bincount(train_ids, minlength=width)
    targets = [1] if d.k == 2 or frequency else list(range(d.k))
    if not frequency and d.k > 2 and cfg.cat_prior is not None:
        raise ValueError("A scalar cat_prior requires a binary target")
    prior = 1.0 / d.k if cfg.cat_prior is None else cfg.cat_prior
    weight = cfg.cat_smoothing
    out = np.empty((d.n, len(targets)), dtype=np.float32)
    for j, k in enumerate(targets):
        if frequency:
            out[:, j] = (counts / len(tr))[codes]
        else:
            labels = (d.y[tr] == k).astype(np.int64)
            hits = np.bincount(train_ids, weights=labels, minlength=width)
            prior_fit = (labels.sum() + prior) / (len(tr) + 1) if cfg.cat_prior is None else prior
            out[:, j] = ((hits + weight * prior_fit) / (counts + weight))[codes]

    if d.encoding_view is not None:
        return _released_prefix(d, tr, train_ids, out, targets, frequency, prior, weight)
    out[tr] = 0
    rng = np.random.default_rng(d.seed)
    repeats = 1 if cfg.cat_order == "time" else cfg.cat_permutations
    positions = np.arange(len(tr), dtype=np.int64)
    for _ in range(repeats):
        seq = tr if cfg.cat_order == "time" else rng.permutation(tr)
        ids = codes[seq]
        past_n = _past(np.ones(len(tr), dtype=np.int64), ids)
        if frequency:
            out[seq, 0] += past_n / np.maximum(positions, 1) / repeats
            continue
        for j, k in enumerate(targets):
            y = (d.y[seq] == k).astype(np.int64)
            previous = _past(y, ids)
            history = (
                (np.cumsum(y) - y + prior) / (positions + 1) if cfg.cat_prior is None else prior
            )
            out[seq, j] += (previous + weight * history) / (past_n + weight) / repeats
    return out, [False] * out.shape[1]


def encode(d, col, tr, kind, name):
    if name in ("frequency", "ordered"):
        return ordered(d, col, tr, frequency=name == "frequency")
    a = d.codes(col, fit=tr)
    if name == "native" and kind == "boost":
        return a[:, None].astype(np.float32), [True]
    if name == "onehot":
        # Codes 0 and 1 are reserved for missing and other. Cap the dense matrix.
        a = np.where(a > d.cfg.cat_onehot_limit + 1, 1, a)
    levels = np.unique(a[tr])
    return (a[:, None] == levels).astype(np.float32), [False] * len(levels)


def _pilot(d, tr, col):
    """A bounded inner validation set wholly inside this outer training fold."""
    cfg = d.cfg
    rng = np.random.default_rng(d.seed)
    if cfg.cat_order == "time" or d.encoding_view is not None:
        rows = tr[-cfg.cat_pilot_size :]
    else:
        rows = rng.choice(tr, min(len(tr), cfg.cat_pilot_size), replace=False)
    boundary = 3 * len(rows) // 4
    a, b = np.arange(boundary), np.arange(boundary, len(rows))
    if d.encoding_view is not None:
        plan, absolute = d.encoding_view
        positions = absolute[rows]
        if len(positions) < 2:
            return None
        ticks = plan.clock[positions]
        boundary = int(np.searchsorted(ticks, ticks[boundary]))
        b = np.arange(boundary, len(rows))
        fit = plan.training(positions[:boundary], positions[b], "cat_pilot")
        a = np.searchsorted(positions, fit)
    if d.groups is not None:
        a = a[~np.isin(d.groups[rows[a]], d.groups[rows[b]])]
    if any(len(np.unique(d.y[rows[idx]])) < d.k for idx in (a, b)):
        return None
    inner = copy(d)
    inner.frame = d.frame[[col]].iloc[rows]
    subset_encoding(d, inner, rows)
    inner.y = d.y[rows]
    if callable(cfg.cat_metric):
        inner.metric_data = {k: v[rows] for k, v in d.metric_data.items()}
    inner.n = len(rows)
    inner.base_margin = None if d.base_margin is None else d.base_margin[rows]
    return inner, a, b


def choose(d, col, tr, kind):
    """Return a representation and its small, auditable inner comparison."""
    from .models import _fit

    cfg = d.cfg
    requested = cfg.cat_overrides.get(col, cfg.cat_encoding)
    if requested != "auto":
        if requested == "native" and kind == "tree":
            return "tree_onehot", {}
        return requested, {}
    pilot = _pilot(d, tr, col)
    if pilot is None:
        # No model comparison is defensible without both classes in the inner windows.
        return ("native" if kind == "boost" else "onehot"), {"fallback": "insufficient_classes"}
    inner, fit, valid = pilot
    small = inner.frame[col].iloc[fit].nunique(dropna=False) <= cfg.cat_onehot_limit
    candidates = ["native"] if kind == "boost" else []
    if small:
        candidates.append("onehot")
    candidates.extend(["frequency", "ordered"])
    custom = callable(cfg.cat_metric)
    key = d.cat_objective.key if custom or d.k == 2 else "logloss"
    scores = {}
    for name in candidates:
        x, mask = encode(inner, col, fit, kind, name)
        if inner.base_margin is not None:
            x = np.column_stack((inner.base_margin.astype(np.float32), x))
            mask = [False] + mask
        _, pred = _fit(inner, fit, valid, (x, mask), kind, predict_train=False)
        scores[name] = (
            d.cat_objective.score(inner, valid, pred)
            if custom
            else evaluate(inner.y[valid], pred, cfg, key != "logloss")[key]
        )
    maximize = d.cat_objective.greater_is_better if custom else key != "logloss"
    best = (max if maximize else min)(scores, key=scores.get)
    return best, {
        "metric": key,
        "n_fit": len(fit),
        "n_validation": len(valid),
        "scores": scores,
        **d.cat_objective.metadata,
    }
