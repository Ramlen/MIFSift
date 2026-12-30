"""Information under a specified class mixture. The retrospective sample stays intact."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import rel_entr, xlogy

from .auto import _labelled
from .auto_schema import memory_limit
from .data import _names
from .normalization import MODES, denominator, divide


def _mixture(prior, labels, raw):
    if prior is None:
        return raw.copy()
    if isinstance(prior, dict):
        if set(prior) != set(labels):
            raise ValueError("Supply all observed class labels and no other classes")
        prior = [prior[c] for c in labels]
    if np.ndim(prior) == 0:
        if len(labels) != 2:
            raise ValueError("Use a probability vector for multiple classes")
        prior = [1 - float(prior), float(prior)]
    p = np.asarray(prior, float)
    if (
        p.shape != (len(labels),)
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or not np.isclose(p.sum(), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("Target prior must be a probability vector")
    return p / p.sum()


def _bins(s, bins, weights):
    if bins is None or not pd.api.types.is_numeric_dtype(s):
        return pd.factorize(s, use_na_sentinel=False)[0], ()
    x = s.to_numpy(dtype=float, na_value=np.nan)
    ok = np.isfinite(x)
    if isinstance(bins, int):
        if bins < 2:
            raise ValueError("Use at least two bins")
        idx = np.flatnonzero(ok & (weights > 0))
        idx = idx[np.argsort(x[idx], kind="stable")]
        edges = []
        if len(idx):
            cdf = np.cumsum(weights[idx])
            q = np.arange(1, bins) / bins
            edges = np.unique(x[idx[np.searchsorted(cdf / cdf[-1], q - 1e-12)]])
    else:
        edges = np.asarray(bins, float)
        if edges.ndim != 1 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
            raise ValueError("Bin edges must be finite and increasing")
    return pd.factorize(np.where(ok, np.searchsorted(edges, x), -1))[0], tuple(edges)


def _values(table, pi, smoothing, normalization):
    joint = (table + smoothing) / (table.sum(axis=0) + len(table) * smoothing) * pi
    marginal = joint.sum(axis=1)
    product = marginal[:, None] * pi
    valid = product > 0
    p, q = joint[valid], product[valid]
    mi = rel_entr(p, q).sum()
    hx = -xlogy(marginal, marginal).sum()
    hy = -xlogy(pi, pi).sum()
    mix = 0.5 * (p + q)
    scores = dict(
        mi=divide(mi, denominator(normalization, hx, hy)),
        pearson=np.sum((p - q) ** 2 / q),
        hellinger=0.5 * np.square(np.sqrt(p) - np.sqrt(q)).sum(),
        tv=0.5 * np.abs(p - q).sum(),
        js=0.5 * (rel_entr(p, mix) + rel_entr(q, mix)).sum(),
    )
    return scores, mi, hx, hy


def prior_information(
    data,
    target,
    features=None,
    *,
    target_prior=None,
    methods=("mi", "pearson"),
    normalization="target",
    bins=None,
    smoothing=0.0,
    sample_weight=None,
    n_bootstrap=0,
    confidence_level=0.95,
    random_state=42,
):
    """Plug-in f-information for one target mixture, with within-class resampling."""
    X, y, _ = _labelled(data, target)
    labels, classes = pd.factorize(y, sort=True)
    k = len(classes)
    if k < 2 or np.any(labels < 0):
        raise ValueError("At least two complete classes required")
    if isinstance(sample_weight, pd.Series) and not sample_weight.index.equals(X.index):
        raise ValueError("Misaligned sample weights")
    w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
    if w.shape != (len(y),) or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("Invalid sample weights")
    totals = np.bincount(labels, weights=w)
    if not np.isfinite(totals).all() or np.any(totals <= 0):
        raise ValueError("Every observed class needs positive mass")
    methods = _names(methods)
    if (
        not methods
        or len(set(methods)) != len(methods)
        or set(methods) - {"mi", "pearson", "hellinger", "tv", "js"}
    ):
        raise ValueError("Expected distinct information methods")
    if normalization not in MODES or not np.isfinite(smoothing) or smoothing < 0:
        raise ValueError("Invalid normalization or smoothing")
    if not isinstance(n_bootstrap, int) or n_bootstrap < 0 or not 0 < confidence_level < 1:
        raise ValueError("Invalid bootstrap parameters")
    counts = np.bincount(labels)
    if n_bootstrap and (np.any(w <= 0) or counts.min() < 2):
        raise ValueError("Bootstrap requires positive weights and replicated samples in each class")
    raw = counts / len(y)
    pi = _mixture(target_prior, classes, totals / totals.sum())
    mix_weight = w * pi[labels] / totals[labels]
    groups = [np.flatnonzero(labels == j) for j in range(k)] if n_bootstrap else []
    output = []
    names = list(X) if features is None else _names(features)
    if not names or len(set(names)) != len(names):
        raise ValueError("Distinct predictors required")
    limit = memory_limit()
    for c in names:
        spec = bins.get(c) if isinstance(bins, dict) else bins
        x, edges = _bins(X[c], spec, mix_weight)
        cells = (int(x.max()) + 1) * k
        if cells * 128 + len(x) * 64 > limit:
            raise MemoryError("Use fewer bins or fewer feature levels")
        joint = x * k + labels
        table = np.bincount(joint, weights=w, minlength=cells).reshape(-1, k)
        if not n_bootstrap:
            table = table[table.sum(axis=1) > 0]
        score, mi, hx, hy = _values(table, pi, smoothing, normalization)
        rng = np.random.default_rng(random_state)
        draws = {key: [] for key in methods}
        for _ in range(n_bootstrap):
            # Paired indices across predictors, class totals re-estimated within each replicate.
            ix = np.concatenate([rng.choice(g, size=len(g)) for g in groups])
            tab = np.bincount(joint[ix], weights=w[ix], minlength=cells).reshape(-1, k)
            sample = _values(tab, pi, smoothing, normalization)[0]
            for key in methods:
                draws[key].append(sample[key])
        delta = (1 - confidence_level) / 2
        for key in methods:
            lo, hi = (
                np.quantile(draws[key], [delta, 1 - delta]) if n_bootstrap else (np.nan, np.nan)
            )
            output.append(
                dict(
                    feature=c,
                    method=key,
                    score=score[key],
                    mi_nats=mi,
                    hx=hx,
                    hy=hy,
                    normalization=normalization if key == "mi" else "none",
                    classes=tuple(classes),
                    class_sizes=tuple(counts),
                    raw_prevalence=tuple(raw),
                    target_prevalence=tuple(pi),
                    weighted_prevalence=tuple(totals / totals.sum()),
                    smoothing=smoothing,
                    edges=edges,
                    levels=len(table),
                    ci_low=lo,
                    ci_high=hi,
                    confidence_level=confidence_level if n_bootstrap else np.nan,
                )
            )
    result = pd.DataFrame(output)
    result["rank"] = (
        result.groupby("method", sort=False).score.rank(method="min", ascending=False).astype(int)
    )
    return result.sort_values(["rank"], kind="stable", ignore_index=True)
