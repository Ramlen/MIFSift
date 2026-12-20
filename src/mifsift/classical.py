"""Classical CPU filters with an explicit discrete conditioning variable."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import mutual_info_score
from sklearn.metrics.cluster import contingency_matrix
from threadpoolctl import threadpool_limits

from .data import chunks, sample_rows
from .inference import deviation_interval, result, tail
from .information import ent
from .metrics import _pearson_values

CLASSICAL = ("sklearn_mi", "anova")


def _column(screen, name, rows):
    d = screen.d
    if name in d.cats:
        s = d.frame[name]
        if rows is not None:
            s = s.iloc[rows]
        return pd.factorize(s, use_na_sentinel=False)[0]
    x = d.numerical(name, rows)
    if np.isnan(x).any():
        x = np.where(np.isnan(x), 0.0 if np.isnan(x).all() else np.nanmedian(x), x)
    return _pearson_values(x)


class _Design:
    """The reduced model has stratum means, the full model stratum-by-class means."""

    def __init__(self, y, z, k):
        self.y, self.k = y, k
        self.z = np.zeros(len(y), dtype=np.int32) if z is None else z.astype(np.int32, copy=False)
        self.nz = np.bincount(self.z)
        self.cells = self.z * k + y
        self.counts = np.bincount(self.cells, minlength=len(self.nz) * k)
        self.df1 = int(np.count_nonzero(self.counts) - np.count_nonzero(self.nz))
        self.df2 = int(len(y) - np.count_nonzero(self.counts))
        self.strata = int(np.count_nonzero(self.nz))
        self.groups = [slice(None)]
        if self.strata > 1:
            order = np.argsort(self.z, kind="stable")
            self.groups = np.split(order, np.cumsum(self.nz[self.nz > 0])[:-1])
        self.hy = sum(
            ent(row) * row.sum() for row in self.counts.reshape(-1, k) if row.any()
        ) / len(y)
        self.sparse = sum(
            1
            for row in self.counts.reshape(-1, k)
            if (row == 1).any() and np.count_nonzero(row) > 1
        )


def _discrete_mi(x, y):
    # Sparse contingency avoids dense identifier-by-label matrices and numeric label heuristics.
    return mutual_info_score(None, None, contingency=contingency_matrix(x, y, sparse=True))


def _mi(a, cat, layout, d):
    total = np.zeros(a.shape[1])
    for idx in layout.groups:
        x, y = a[idx], layout.y[idx]
        counts = np.bincount(y)
        if np.count_nonzero(counts) < 2:
            continue
        mi = np.zeros_like(total)
        for j in np.flatnonzero(cat):
            mi[j] = _discrete_mi(x[:, j], y)
        if not cat.all():
            if np.any(counts == 1):
                # k-NN cannot construct even one same-class neighbour for a singleton.
                # Preserve all classes, retaining the same coarsening under permutations.
                q = np.arange(1, d.cfg.bins) / d.cfg.bins
                for j in np.flatnonzero(~cat):
                    edges = np.unique(np.quantile(x[:, j], q, method="inverted_cdf"))
                    mi[j] = _discrete_mi(np.searchsorted(edges, x[:, j]), y)
            else:
                # A single call per block preserves sklearn's row-major random jitter
                # across numeric columns, including repeated values and constant columns.
                mi[~cat] = mutual_info_classif(x[:, ~cat], y, random_state=d.seed)
                mi[x.min(axis=0) == x.max(axis=0)] = 0.0
        total += len(y) * mi
    return total / len(layout.y)


def _indicator_ss(x, ids, totals):
    """Residual SS for all level indicators, keeping only observed cells."""
    pairs, n = np.unique(x * len(totals) + ids, return_counts=True)
    return np.bincount(pairs // len(totals), weights=n * (1 - n / totals[pairs % len(totals)]))


def _anova(x, nominal, layout):
    if not layout.df1 or not layout.df2:
        return 0.0
    if nominal:
        codes = x.astype(np.int64)
        ss = _indicator_ss(codes, layout.z, layout.nz)
        residual = _indicator_ss(codes, layout.cells, layout.counts)
        eta = np.divide(ss - residual, ss, out=np.zeros_like(ss), where=ss > 0).max()
    else:
        z, cells = layout.z, layout.cells
        # Any two-valued numeric predictor is an affine image of a binary flag.
        # Canonicalize it so differently scaled copies tie exactly in stable rankings.
        low, high = x.min(), x.max()
        if low == high:
            return 0.0
        if not ((x > low) & (x < high)).any():
            x = (x > low).astype(float)
        # Subtract an observed anchor before accumulating. A fixed value such
        # as 0.1 in a stratum must leave exactly zero variance after centering.
        centered = np.empty_like(x)
        for group in layout.groups:
            values = x[group]
            centered[group] = values - values[0]
        centered -= np.bincount(z, weights=centered)[z] / layout.nz[z]
        means = np.bincount(cells, weights=centered)[cells] / layout.counts[cells]
        between = means @ means
        residuals = centered - means
        total = between + residuals @ residuals
        eta = between / total if total else 0
    return float(np.clip(eta, 0, 1)) if eta > 1e-14 else 0.0


def _f(eta, layout):
    if eta == 1:
        return np.inf
    return (eta / (1 - eta)) * (layout.df2 / layout.df1) if layout.df1 else 0.0


def _inference(d, a, cat, layout, scores, method):
    """Condition on class counts in each stratum. Refit the maximum on each draw."""
    mi = method == "sklearn_mi"
    if not layout.df1 or (not mi and not layout.df2) or np.all(a.min(0) == a.max(0)):
        for _ in scores:
            yield result(1, (0, 0), "degenerate", "degenerate")
        return
    rng = np.random.default_rng(d.seed)
    order = np.argsort(layout.cells, kind="stable")
    cells = np.split(order, np.cumsum(layout.counts[layout.counts > 0])[:-1])
    null, draws = (np.zeros((d.B, len(cat))) for _ in range(2))
    half = [min(len(c), max(2, len(c) // 2)) for c in cells]
    use_half = mi and not cat.all() and sum(half) < len(a)

    def estimate(data, design, mask):
        if mi:
            return _mi(data, mask, design, d) / design.hy if design.hy else np.zeros(len(mask))
        return [_anova(x, nominal, design) for x, nominal in zip(data.T, mask)]

    for i in range(d.B):
        if mi or cat.any():
            y = layout.y.copy()
            for group in layout.groups:
                y[group] = rng.permutation(y[group])
            perm = _Design(y, layout.z, layout.k)
            if mi:
                null[i] = estimate(a, perm, cat)
            else:
                null[i, cat] = estimate(a[:, cat], perm, cat[cat])
        if not use_half or cat.any():
            rows = np.empty(len(a), dtype=np.intp)
            for cell in cells:
                rows[cell] = rng.choice(cell, len(cell))
            if use_half:
                draws[i, cat] = estimate(a[rows][:, cat], layout, cat[cat])
            else:
                draws[i] = estimate(a[rows], layout, cat)
        if use_half:
            # Duplicate rows from an ordinary bootstrap distort nearest-neighbour distances.
            take = np.sort(
                np.concatenate([rng.choice(c, m, replace=False) for c, m in zip(cells, half)])
            )
            sub = _Design(layout.y[take], layout.z[take], layout.k)
            draws[i, ~cat] = estimate(a[take][:, ~cat], sub, cat[~cat])
    for j, score in enumerate(scores):
        if a[:, j].min() == a[:, j].max():
            yield result(1, (0, 0), "degenerate", "degenerate")
            continue
        if not mi and not cat[j]:
            p = stats.f.sf(_f(score, layout), layout.df1, layout.df2)
            test = "partial_f"
        else:
            p = tail(null[:, j], score)
            test = "permutation_mi" if mi else "permutation_max_f"
        bounds = deviation_interval(
            draws[:, j], score, d.level, (0, np.inf if mi and not cat[j] else 1)
        )
        ci = (
            "stratified_half_sample" if use_half and not cat[j] else "stratified_absolute_bootstrap"
        )
        yield result(p, bounds, test, ci, resamples=d.B)


def classical(screen, method):
    """Compute one method on the same rows and conditioning strata as the MI filters."""
    d = screen.d
    mi = method == "sklearn_mi"
    source, y, z = screen.rows, screen.y, screen.z
    if mi:
        idx = sample_rows(y, d.cfg.classic_max_rows, np.random.default_rng(d.seed))
        if idx is not None:
            y = y[idx]
            source = idx if source is None else source[idx]
            if z is not None:
                z = pd.factorize(z[idx], sort=True)[0]
    layout = _Design(y, z, d.k)
    # Preserve exact sklearn jitter on ordinary matrices, bound temporary dense blocks on wide ones.
    width = max(1, 8_388_608 // len(layout.y)) if mi else 1
    rows = []
    with threadpool_limits(limits=d.cfg.threads):
        for names in chunks(d.features, width):
            cat = np.array([c in d.cats for c in names])
            a = np.column_stack([_column(screen, c, source) for c in names])
            if mi:
                raw = _mi(a, cat, layout, d)
                scores = raw / layout.hy if layout.hy else np.zeros_like(raw)
                # Plug-in discrete MI cannot exceed the target entropy, up to round-off.
                scores[cat] = np.minimum(scores[cat], 1.0)
            else:
                scores = [_anova(a[:, 0], cat[0], layout)]
            tests = _inference(d, a, cat, layout, scores, method) if d.infer else None
            for j, c in enumerate(names):
                row = dict(
                    feature=c,
                    metric="sklearn_mi_over_hy" if mi else "partial_eta_squared",
                    score=float(scores[j]),
                    conditioning=screen.scope,
                    n_scored=len(layout.y),
                    strata=layout.strata,
                    device="cpu",
                )
                if mi:
                    row.update(
                        mi=float(raw[j]),
                        nmi=row["score"],
                        target_entropy=layout.hy,
                        mi_fallback_strata=0 if cat[j] else layout.sparse,
                    )
                else:
                    row.update(
                        f_statistic=_f(scores[j], layout),
                        df_between=layout.df1,
                        df_within=layout.df2,
                        anova_encoding="max_onehot" if cat[j] else "numeric",
                    )
                if tests is not None:
                    row.update(next(tests))
                rows.append(row)
    return rows
