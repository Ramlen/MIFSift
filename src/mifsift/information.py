"""Discrete information theory. All entropies and MI values use natural logarithms."""

from __future__ import annotations

import warnings
from functools import cached_property

import numpy as np
from scipy.special import xlogy
from scipy.stats import false_discovery_control
from sklearn.metrics.cluster import expected_mutual_information

from .backend import tables
from .data import chunks


def ent(counts):
    counts = np.asarray(counts, dtype=float)
    p = counts / counts.sum()
    return float(-xlogy(p, p).sum())


def info(a):
    """I(X;Y|Z), H(X|Z), H(Y|Z) for many (Z,X,Y) tables."""
    n = a.sum(axis=(1, 2, 3))

    def sums(v):
        return xlogy(v, v).reshape(len(a), -1).sum(axis=1)

    z = sums(a.sum(axis=(2, 3)))
    x = sums(a.sum(axis=3))
    y = sums(a.sum(axis=2))
    hx, hy = (z - x) / n, (z - y) / n
    mi = (sums(a) + z - x - y) / n
    mi = np.clip(mi, 0, np.minimum(hx, hy).clip(min=0))
    mi[mi < 1e-13] = 0
    return mi, hx.clip(min=0), hy.clip(min=0)


def expected(a):
    """Exact mean under independent, fixed-margin permutations within Z."""
    values = []
    for cube in a:
        total = 0.0
        for tab in cube:
            tab = tab[tab.sum(axis=1) > 0]
            tab = tab[:, tab.sum(axis=0) > 0]
            if min(tab.shape) >= 2:
                m = int(tab.sum())
                total += m * expected_mutual_information(np.ascontiguousarray(tab), m)
        values.append(total / cube.sum())
    return np.maximum(values, 0.0)


def joint(d):
    # Re-factorise after every column so the integer code cannot grow exponentially.
    z = None
    for name in d.given:
        code = d.codes(name)
        key = code if z is None else z * 256 + code
        used = np.bincount(key)
        if np.count_nonzero(used) > d.cfg.max_strata:
            return None
        z = (np.cumsum(used > 0, dtype=np.int32) - 1)[key]
    return z


class Screen:
    """Shared conditioning and permutation plan for information and statistical filters."""

    _cache_bytes = 16 * 1024**2

    def __init__(self, d, device):
        self.d, self.device = d, device
        self.rows, self.z = None, None
        self.scope = "marginal"
        self.share_tables = False
        self._histograms = {}
        if d.given and d.cfg.conditioning != "risk":
            self.z = joint(d)
            if self.z is not None:
                self.scope = "joint_bins"
            elif d.cfg.conditioning == "joint":
                raise ValueError("Too many joint strata. Use conditioning='risk', cmim or boost")
        if (d.given and self.z is None) or d.cfg.conditioning == "risk":
            if d.k != 2:
                raise ValueError("Risk strata require binary labels. Use jmi/cmim for many classes")
            from .models import base_predictions, external_margin

            margin = external_margin(d)
            if margin is not None:
                self.z = d.cut(margin)
                self.scope = "external_risk_bins"
            elif d.given:
                # A single honest split makes the nuisance fit independent of scored labels.
                tr, va = d.folds[0]
                _, p = base_predictions(d, tr, va, "boost")
                self.rows, self.z = va, d.cut(p[:, 1])
                self.scope = "holdout_risk_bins"
            else:
                raise ValueError("Risk conditioning needs conditional features or a baseline")
            if d.cfg.conditioning == "auto":
                warnings.warn(
                    f"Joint strata exceed max_strata. Using {self.scope}, a proxy for full conditioning",
                    UserWarning,
                    stacklevel=3,
                )
        self.y = d.y if self.rows is None else d.y[self.rows]

    @cached_property
    def groups(self):
        if self.z is None:
            return None
        order = np.argsort(self.z, kind="stable")
        return [v for v in np.split(order, np.cumsum(np.bincount(self.z))[:-1]) if len(v)]

    def shuffle(self, rng):
        if self.groups is None:
            return rng.permutation(self.y)
        out = self.y.copy()
        for idx in self.groups:
            out[idx] = rng.permutation(self.y[idx])
        return out

    def histograms(self, *, need_codes=False):
        """Share counts between MI and association filters without retaining row data."""
        d = self.d
        budget = self._cache_bytes if self.share_tables else 0
        self.share_tables = False
        for names in chunks(d.features, d.cfg.feature_batch_size):
            key = tuple(names)
            tab = self._histograms.pop(key, None)
            block = None
            if tab is None or need_codes:
                block = [d.codes(c, rows=self.rows) for c in names]
            if tab is None:
                tab = tables(block, self.y, d.k, d.cfg, self.device, self.z)
                if tab.nbytes <= budget:
                    self._histograms[key] = tab
                    budget -= tab.nbytes
            yield names, tab, block if need_codes else None

    def mi(self, n_permutations, alpha):
        d, y = self.d, self.y
        records = []
        args = (d.k, d.cfg, self.device, self.z)
        for names, tab, block in self.histograms(need_codes=bool(n_permutations)):
            raw, hx, hy = info(tab)
            null = expected(tab) if d.cfg.bias_correction else np.zeros(len(names))
            hits = np.zeros(len(names), dtype=np.int64)
            rng = np.random.default_rng(d.seed)
            for _ in range(n_permutations):
                perm = info(tables(block, self.shuffle(rng), *args))[0]
                hits += perm >= raw - 1e-12
            for i, name in enumerate(names):
                denom = hy[i]
                records.append(
                    dict(
                        feature=name,
                        score=(raw[i] - null[i]) / denom if denom > 1e-13 else 0.0,
                        metric="corrected_nmi" if d.cfg.bias_correction else "nmi",
                        mi=raw[i],
                        nmi=raw[i] / denom if denom > 1e-13 else 0.0,
                        null_mi=null[i] if d.cfg.bias_correction else np.nan,
                        feature_entropy=hx[i],
                        target_entropy=denom,
                        conditioning=self.scope,
                        n_scored=len(y),
                        device=self.device,
                        strata=tab.shape[1],
                        p_value=(hits[i] + 1) / (n_permutations + 1) if n_permutations else np.nan,
                    )
                )
        if n_permutations:
            q = false_discovery_control([r["p_value"] for r in records], method=d.cfg.fdr)
            for r, val in zip(records, q):
                r.update(q_value=val, passes_fdr=bool(val <= alpha))
        return records


def forward(d, method, top_k, min_score, device):
    """Greedy MID/JMI/CMIM. One update per reference, no full pairwise matrix."""
    cfg = d.cfg
    names = d.features
    # Greedy passes reuse the same compact columns many times.
    xs = [d.codes(c) for c in names]
    rel, hx = [], []
    for cols in chunks(xs, cfg.feature_batch_size):
        v, h, _ = info(tables(cols, d.y, d.k, cfg, device))
        rel.extend(v)
        hx.extend(h)
    rel, hx = np.array(rel), np.array(hx)
    hy = ent(np.bincount(d.y))
    total = np.zeros(len(names))
    pair_conditional = np.zeros(len(names))
    smallest = np.full(len(names), np.inf)
    exhausted = hx < 1e-12
    remaining = list(range(len(names)))
    size = 0

    def update(z):
        nonlocal size
        size += 1
        for idx in chunks(remaining, cfg.feature_batch_size):
            cols = [xs[i] for i in idx]
            if method == "mrmr":
                # Audit the MID approximation on the very same counts. For each S:
                # I(X;Y|S) - (I(X;Y)-I(X;S)) = I(X;S|Y).
                cube = tables(cols, d.y, d.k, cfg, device, z)
                pair_conditional[idx] += info(cube)[0]
                x_s = cube.sum(axis=3).transpose(0, 2, 1)[:, None, :, :]
                v, _, _ = info(x_s)
                exhausted[idx] |= hx[idx] - v < 1e-12
            else:
                v, residual_h, _ = info(tables(cols, d.y, d.k, cfg, device, z))
                exhausted[idx] |= residual_h < 1e-12
            total[idx] += v
            smallest[idx] = np.minimum(smallest[idx], v)

    for name in d.given:
        update(d.codes(name))
    records = []
    while remaining:
        if not size:
            value = rel
        elif method == "mrmr":
            value = rel - total / size
        elif method == "jmi":
            value = total / size
        else:
            value = smallest
        scores = value / hy
        ranked = sorted(remaining, key=lambda i: (exhausted[i], -scores[i], i))
        best = ranked[0]
        stop = (
            exhausted[best]
            or scores[best] <= min_score
            or (top_k is not None and len(records) >= top_k)
        )
        for i in ranked if stop else [best]:
            records.append(
                dict(
                    feature=names[i],
                    score=scores[i],
                    metric={
                        "mrmr": "mid_over_hy",
                        "jmi": "mean_cmi_over_hy",
                        "cmim": "min_cmi_over_hy",
                    }[method],
                    mi=rel[i],
                    nmi=rel[i] / hy,
                    target_entropy=hy,
                    feature_entropy=hx[i],
                    redundancy=total[i] / size if size and method == "mrmr" else np.nan,
                    mean_cmi=pair_conditional[i] / size if size and method == "mrmr" else np.nan,
                    omitted_term=max(0.0, pair_conditional[i] / size - value[i])
                    if size and method == "mrmr"
                    else np.nan,
                    criterion_nats=value[i],
                    reference_count=size,
                    redundant=bool(exhausted[i]),
                    conditioning="pairwise" if size else "marginal",
                    selected=not stop,
                    n_scored=d.n,
                    device=device,
                )
            )
        if stop:
            break
        remaining.remove(best)
        if remaining:
            update(xs[best])
    return records
