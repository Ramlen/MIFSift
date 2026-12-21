"""Target-free diagnostics on a bounded discovery sample."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.special import xlogy
from scipy.stats import kendalltau, rankdata

from .association import effects
from .metrics import _pearson_values
from .resources import memory_budget

_PERFECT = 1 - 64 * np.finfo(float).eps
PARTIAL = ("partial_pearson", "partial_spearman")


@dataclass(slots=True)
class _Column:
    values: np.ndarray | None = None
    ranks: np.ndarray | None = None
    linear: np.ndarray | None = None
    ranked: np.ndarray | None = None
    order: np.ndarray | None = None
    codes: np.ndarray | None = None
    counts: np.ndarray | None = None
    entropy: float = 0.0


def _nominal(series, cap):
    # Break frequency ties by first occurrence, independent of the labels' order.
    labels, levels = pd.factorize(series, sort=False)
    codes = (labels + 1).astype(np.int32)
    if len(levels) > cap:
        counts = np.bincount(codes, minlength=len(levels) + 1)
        keep = np.argsort(-counts[1:], kind="stable")[: cap - 1] + 1
        mapping = np.ones(len(counts), dtype=np.int32)
        mapping[0] = 0  # missing stays separate from the pooled tail
        mapping[keep] = np.arange(2, cap + 1)
        codes = mapping[codes]
    return codes


def _discrete(x, valid, bins):
    finite = x[valid]
    if not finite.size:
        return np.zeros(len(x), dtype=np.int32)
    cuts = np.unique(np.quantile(finite, np.arange(1, bins) / bins, method="inverted_cdf"))
    if len(cuts) < bins - 1 or cuts[-1] == finite.max():
        # Quantile ties must not collapse rare binary flags into a constant.
        levels = pd.unique(finite)
        cuts = np.sort(levels)[:-1] if len(levels) <= bins else cuts[cuts < finite.max()]
    if not len(cuts) and finite.min() < finite.max():
        cuts = [finite.min()]
    codes = np.searchsorted(cuts, x).astype(np.int32) + 1
    codes[~valid] = 0
    return codes


def _unit(x):
    centered = _pearson_values(x)
    centered = centered - centered.mean()
    return centered / np.sqrt(centered @ centered)


def _correlation(x, y):
    value = x @ y
    # On a very sparse indicator the dot product can lose several ulps per
    # block. For unit vectors the distance formula is stable near either end.
    if abs(value) > 1 - 1e-9:
        diff = x - y if value > 0 else x + y
        value = np.copysign(1 - (diff @ diff) / 2, value)
    return value


def _impute(x, valid):
    if not valid.all():
        # Avoid overflowing the average of the middle two observations.
        observed = x[valid]
        lo, hi = (len(observed) - 1) // 2, len(observed) // 2
        observed.partition((lo, hi))
        x[~valid] = observed[lo] if lo == hi else (observed[lo] / 2 + observed[hi] / 2)


def numeric_column(series, rows=None):
    """Median-imputed finite observations for a single working sample."""
    if rows is not None:
        series = series.iloc[rows]
    x = series.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    finite = np.isfinite(x)
    if not finite.any():
        return np.zeros_like(x)
    _impute(x, finite)
    return x


class Projection:
    """Orthogonal projection onto centered controls. Rank excludes the intercept."""

    def __init__(self, n, controls, categorical, cap, method, limit, rows=None):
        self.ranked = method == "partial_spearman"
        self.basis = None
        self.rank = 0
        self.nbytes = 0
        self.tol = np.finfo(float).eps * n
        if not controls:
            return

        # Count actual dummy columns without ever expanding to n times the
        # cardinality of an unbounded identifier. Missing is its own level.
        def codes(series):
            return _nominal(series if rows is None else series.iloc[rows], cap)

        def check(width):
            # Design, economic Q and pivoted R, plus row-wise scratch arrays.
            if n * (32 * width + 128) > limit:
                raise MemoryError(
                    "Partial correlation projection exceeds memory budget. "
                    "Reduce rows, controls or max_categories."
                )

        width = 0
        check(width)
        for name, series in controls.items():
            width += len(np.unique(codes(series))) - 1 if name in categorical else 1
            check(width)
        if not width:
            return
        design = np.empty((n, width), order="F")
        j = 0
        for name, series in controls.items():
            if name in categorical:
                x = codes(series)
                for level in np.unique(x)[1:]:
                    design[:, j] = _unit((x == level).astype(float))
                    j += 1
            else:
                x = numeric_column(series, rows)
                if x.min() != x.max():
                    design[:, j] = _unit(rankdata(x) if self.ranked else x)
                    j += 1
        if not j:
            return
        q, r, _ = qr(
            design[:, :j], mode="economic", pivoting=True, overwrite_a=True, check_finite=False
        )
        self.tol = np.finfo(float).eps * max(n, j)
        self.rank = int(np.count_nonzero(np.abs(r.diagonal()) > self.tol))
        self.basis = q[:, : self.rank]
        self.nbytes = q.nbytes

    def residual(self, unit):
        if self.basis is None:
            return unit
        resid = unit - self.basis @ (self.basis.T @ unit)
        size = np.sqrt(resid @ resid)
        return resid / size if size > self.tol else None

    def transform(self, x):
        if x.min() == x.max():
            return None
        return self.residual(_unit(rankdata(x) if self.ranked else x))


def _prepare(series, nominal, methods, bins, cap, projections):
    col = _Column()
    codes = None
    if nominal:
        if methods.intersection(("cramers_v", "eta", "nmi")):
            codes = _nominal(series, cap)
    elif methods - {"cramers_v"}:
        x = series.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        valid = np.isfinite(x)
        if "nmi" in methods:
            codes = _discrete(x, valid, bins)
        if methods - {"nmi", "cramers_v"} and valid.any():
            _impute(x, valid)
            if x.min() != x.max():
                if methods.intersection(("pearson", "vif", "eta", "partial_pearson")):
                    unit = _unit(x)
                    if methods.intersection(("pearson", "vif", "eta")):
                        col.values = unit
                    if "partial_pearson" in projections:
                        col.linear = projections["partial_pearson"].residual(unit)
                if methods.intersection(("spearman", "partial_spearman")):
                    unit = _unit(rankdata(x))
                    if "spearman" in methods:
                        col.ranks = unit
                    if "partial_spearman" in projections:
                        col.ranked = projections["partial_spearman"].residual(unit)
                if "kendall" in methods:
                    col.order = x
    if codes is not None:
        counts = np.bincount(codes)
        if np.count_nonzero(counts) > 1:
            col.codes, col.counts = codes, counts
            if "nmi" in methods:
                p = counts / len(codes)
                col.entropy = -float(xlogy(p, p).sum())
    return col


def _pair(a, b, methods, nominal_pair):
    """Yield signed correlations and symmetric strengths for applicable pairs only."""
    if a.values is not None and b.values is not None and "pearson" in methods:
        yield "pearson", _correlation(a.values, b.values)
    if a.ranks is not None and b.ranks is not None:
        yield "spearman", _correlation(a.ranks, b.ranks)
    if a.linear is not None and b.linear is not None:
        yield "partial_pearson", _correlation(a.linear, b.linear)
    if a.ranked is not None and b.ranked is not None:
        yield "partial_spearman", _correlation(a.ranked, b.ranked)
    if a.order is not None and b.order is not None:
        yield "kendall", kendalltau(a.order, b.order).statistic
    if "eta" in methods and nominal_pair == 1:
        cat, num = (a, b) if a.values is None else (b, a)
        if cat.codes is not None and num.values is not None:
            sums = np.bincount(cat.codes, weights=num.values)
            # Numeric vector already has zero mean and unit sum of squares.
            yield "eta", np.sqrt((sums**2 / np.maximum(cat.counts, 1)).sum())
    if a.codes is None or b.codes is None:
        return
    cramers = nominal_pair == 2 and "cramers_v" in methods
    if "nmi" in methods or cramers:
        rows, cols = len(a.counts), len(b.counts)
        cells = np.bincount(a.codes * cols + b.codes, minlength=rows * cols).reshape(rows, cols)
        if "nmi" in methods:
            n = len(a.codes)
            p = cells / n
            joint = -xlogy(p, p).sum()
            mi = max(0.0, a.entropy + b.entropy - joint)
            yield "nmi", mi / np.sqrt(a.entropy * b.entropy)
        if cramers:
            stats = effects(cells[None, None], ("chi2",))
            yield "cramers_v", stats["chi2"][1][0]


def _vifs(gram, numeric, n):
    """A singular design inflates only coordinates participating in a null vector."""
    if not numeric:
        return {}
    active = np.diag(gram) > 0
    eigenvalues, vectors = np.linalg.eigh(gram)
    tol = np.finfo(float).eps * max(n, len(numeric))
    null = eigenvalues <= tol * eigenvalues[-1]
    np.square(vectors, out=vectors)
    inverse = np.divide(1, eigenvalues, out=np.zeros_like(eigenvalues), where=~null)
    vif = np.maximum(1, vectors @ inverse)
    vif[vectors @ null > tol] = np.inf
    vif[~active] = np.nan
    return dict(zip(numeric, vif.tolist()))


def _workspace(n, columns, numeric, methods, bins, cap, memory_mb):
    # Factorization, contingency tables and eigendecomposition have disjoint
    # scratch lifetimes. Only VIF allocates a width-by-width matrix.
    limit = min(int(memory_mb * 1024**2), memory_budget())
    gram = 8 * numeric**2 if "vif" in methods else 0
    levels = max(bins if "nmi" in methods else 0, cap if numeric < columns else 0)
    table = 96 * (levels + 1) ** 2 if methods & {"cramers_v", "nmi"} else 0
    scratch = gram + max(128 * n, 16 * n + table, 7 * gram)
    vectors = int(bool(methods & {"pearson", "eta", "vif"})) + len(
        methods & {"spearman", "kendall", *PARTIAL}
    )
    codes = bool(methods & {"cramers_v", "eta", "nmi"})
    per_column = 512 + 8 * levels + n * (8 * vectors + 4 * codes)
    available = limit - scratch
    if available < per_column * min(columns, 2):
        raise MemoryError("Dependence scan exceeds memory budget. Reduce rows, features or bins.")
    # Keep a share for the sparse result even when both input blocks must shrink.
    capacity = available * 3 // (4 * per_column)
    width = columns if columns <= capacity else max(1, capacity // 2)
    edge_limit = (available - min(columns, 2 * width) * per_column) // 512
    return width, edge_limit


def scan(
    frame,
    *,
    categorical,
    methods,
    threshold,
    vif_threshold,
    bins=16,
    max_categories=64,
    memory_mb=128,
    controls=None,
):
    """Return qualifying edges and all numeric VIFs. VIF thresholds apply at pruning time."""
    methods = set(methods)
    names = list(frame.columns)
    n = len(frame)
    numeric = {name: i for i, name in enumerate(c for c in names if c not in categorical)}
    if "vif" not in methods and len(names) < 2:
        return [], {}
    if not numeric and not methods & {"cramers_v", "nmi"}:
        return [], {}
    controls = controls or {}
    projections = {}
    for method in PARTIAL:
        if method in methods:
            limit = min(int(memory_mb * 1024**2), memory_budget())
            basis = Projection(n, controls, categorical, max_categories, method, limit)
            memory_mb -= basis.nbytes / 1024**2
            if not controls or n > basis.rank + 2:
                projections[method] = basis
            del basis
    width, edge_limit = _workspace(
        n, len(names), len(numeric), methods, bins, max_categories, memory_mb
    )
    gram = np.zeros((len(numeric), len(numeric))) if "vif" in methods else None
    edges = []

    def block(start):
        return [
            (
                name,
                _prepare(
                    frame[name],
                    name in categorical,
                    methods,
                    bins,
                    max_categories,
                    {} if name in controls else projections,
                ),
            )
            for name in names[start : start + width]
        ]

    for i in range(0, len(names), width):
        first = block(i)
        if gram is not None:
            for name, col in first:
                if col.values is not None:
                    gram[numeric[name], numeric[name]] = 1.0
        for j in range(i, len(names), width):
            pairs = combinations(first, 2) if i == j else product(first, block(j))
            for (left, a), (right, b) in pairs:
                if gram is not None and a.values is not None and b.values is not None:
                    # eigh reads only the lower triangle.
                    gram[numeric[right], numeric[left]] = a.values @ b.values
                nominal_pair = int(left in categorical) + int(right in categorical)
                for method, raw in _pair(a, b, methods, nominal_pair):
                    value = float(raw)
                    if method not in ("pearson", "spearman", *PARTIAL) and abs(value) >= _PERFECT:
                        value = 1.0 if value > 0 else -1.0
                    if abs(value) >= threshold:
                        if len(edges) >= edge_limit:
                            raise MemoryError(
                                "Too many dependence edges. Raise threshold, reduce features "
                                "or increase memory_mb."
                            )
                        edges.append(
                            dict(
                                left=left,
                                right=right,
                                method=method,
                                value=value,
                                strength=abs(value),
                            )
                        )
            del pairs
        del first
    if width < len(names):
        order = {c: i for i, c in enumerate(names)}
        edges.sort(key=lambda edge: (order[edge["left"]], order[edge["right"]]))
    return edges, _vifs(gram, numeric, n) if gram is not None else {}
