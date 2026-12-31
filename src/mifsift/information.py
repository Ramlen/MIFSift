"""Discrete information theory. All entropies and MI values use natural logarithms."""

from __future__ import annotations

import warnings
from functools import cached_property, lru_cache
from math import fsum, sqrt

import numpy as np
from scipy.special import xlogy
from scipy.stats import false_discovery_control
from sklearn.metrics.cluster import expected_mutual_information

from .backend import tables
from .data import chunks
from .normalization import denominator, divide, metric_name, report_fields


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


@lru_cache(maxsize=4096)
def _cell_expectation(n, a, b):
    """Mean of k*log(k/mu) - k + mu under fixed margins, in count units.

    The linear part integrates to zero. Relative probabilities are generated from
    a hypergeometric mode in both directions. This avoids factorial cancellation
    and all row-sized work arrays, including for extreme class imbalance.
    """
    lo, hi = max(0, a + b - n), min(a, b)
    mode = min(hi, max(lo, (a + 1) * (b + 1) // (n + 2)))
    mu = a * b / n
    sd = sqrt(mu * (n - a) * (n - b) / (n * (n - 1)))
    step = min(32768, max(32, int(12 * sd) + 32))

    def deviance(v):
        # At zero the limiting value is mu. Use log1p near mu.
        delta = v - mu
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(v == 0, mu, v * np.log1p(delta / mu) - delta)

    mass = 1.0
    total = float(deviance(np.float64(mode)))
    for direction, stop in ((1, hi), (-1, lo)):
        k, weight = mode, 1.0
        while k != stop:
            length = min(step, abs(stop - k))
            j = k + direction * np.arange(length, dtype=float)
            if direction > 0:
                ratio = ((a - j) * (b - j)) / ((j + 1) * (n - a - b + j + 1))
            else:
                ratio = (j * (n - a - b + j)) / ((a - j + 1) * (b - j + 1))
            weights = weight * np.cumprod(ratio)
            mass += float(weights.sum())
            total += float((weights * deviance(j + direction)).sum())
            weight = float(weights[-1])
            # Remaining probabilities are nonincreasing, with at most n terms.
            if weight * n < 1e-25:
                break
            k += direction * length
    return total / mass


@lru_cache(maxsize=1024)
def _small_margin_null(rows, cols):
    """Cache only bounded integer margins, never a training frame or joint cells.

    Under the permutation null every table with these margins has the same
    expected MI. Build one possible table by intersecting consecutive count
    ranges. Keep margin order to preserve the reference summation order.
    """
    a = np.cumsum((0, *rows), dtype=np.int64)
    b = np.cumsum((0, *cols), dtype=np.int64)
    tab = np.diff(np.diff(np.minimum.outer(a, b), axis=0), axis=1)
    return expected_mutual_information(tab, int(a[-1]))


def _expected_table(tab, n):
    """Small tables match sklearn. Avoid its O(largest margin) cache on large ones."""
    if n <= 100_000:
        if 512 <= n and sum(tab.shape) <= 128:
            return _small_margin_null(
                tuple(tab.sum(axis=1).tolist()), tuple(tab.sum(axis=0).tolist())
            )
        return expected_mutual_information(np.ascontiguousarray(tab), n)
    n = int(n)
    rows = [int(a) for a in tab.sum(axis=1) if a]
    cols = [int(b) for b in tab.sum(axis=0) if b]
    if min(len(rows), len(cols)) < 2:
        return 0.0
    return fsum(_cell_expectation(n, min(a, b), max(a, b)) for a in rows for b in cols) / n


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
                total += m * _expected_table(tab, m)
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
            values = raw - null
            scores = divide(values, denominator(d.cfg.mi_normalization, hx, hy))
            target_fraction = divide(raw, hy)
            for i, name in enumerate(names):
                records.append(
                    dict(
                        feature=name,
                        score=scores[i],
                        metric=metric_name(d.cfg),
                        mi=raw[i],
                        nmi=target_fraction[i],
                        null_mi=null[i] if d.cfg.bias_correction else np.nan,
                        feature_entropy=hx[i],
                        target_entropy=hy[i],
                        **report_fields(d.cfg, values[i], hx[i], hy[i]),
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


def mrmr_components(mi, null_mi, hx, hy, mean_pair, max_pair):
    """Bounded relevance times the average fraction of X entropy left by one reference."""
    relevance = np.clip((mi - null_mi) / hy, 0.0, 1.0)
    fraction = np.clip(mean_pair / np.maximum(hx, 1e-12), 0.0, 1.0)
    # A single deterministic copy must not be rescued by averaging over weak references.
    score = np.where(hx - max_pair < 1e-12, 0.0, relevance * (1.0 - fraction))
    return relevance, fraction, score


def _mrmr_trace(pairs, n_given, mi, null, hx, hy, normalized):
    """Reconstruct every prefix from pair contributions, including the empty prefix."""
    refs = [(None, 0.0, 0.0), *pairs]
    pair_mi = np.array([v for _, v, _ in refs])
    maximum = np.maximum.accumulate(pair_mi)
    means = np.cumsum(pair_mi) / np.arange(len(refs)).clip(min=1)
    mid = mi - means
    _, fraction, score = mrmr_components(mi, null, hx, hy, means, maximum)
    if not normalized:
        score = mid / hy
    return tuple(
        dict(
            reference_count=j,
            reference=name,
            source="marginal" if not j else "conditional" if j <= n_given else "selected",
            pair_mi=float(v) if j else None,
            cmi=float(cmi) if j else None,
            mid_nats=float(mid[j]),
            redundancy_fraction=float(fraction[j]),
            redundant=bool(hx - maximum[j] < 1e-12),
            score=float(score[j]),
        )
        for j, (name, v, cmi) in enumerate(refs)
    )


class ForwardCache:
    """Single-select workspace. Cache scalar summaries, never pairwise cubes.

    The full ordered batch is part of the key because zero padding up to its
    largest alphabet can change the order of floating point reductions.
    """

    def __init__(self, methods):
        self.pairwise = "mrmr" in methods
        self.margins = None
        self._blocks = {}
        self._remaining = 100_000 if len(methods) > 1 else 0

    def measures(self, d, device, xs, name, z, idx):
        key = name, tuple(idx)
        if key in self._blocks:
            return self._blocks[key]
        cube = tables([xs[i] for i in idx], d.y, d.k, d.cfg, device, z)
        cmi, residual_h, _ = info(cube)
        pair = None
        if self.pairwise:
            x_s = cube.sum(axis=3).transpose(0, 2, 1)[:, None, :, :]
            pair = info(x_s)[0]
        result = cmi, residual_h, pair
        if len(idx) <= self._remaining and len(self._blocks) < 4096:
            self._blocks[key] = result
            self._remaining -= len(idx)
        return result


def _margins(d, device, xs, correct):
    rel, hx, null = [], [], []
    for cols in chunks(xs, d.cfg.feature_batch_size):
        tab = tables(cols, d.y, d.k, d.cfg, device)
        v, h, _ = info(tab)
        rel.extend(v)
        hx.extend(h)
        if correct:
            null.extend(expected(tab))
    return np.array(rel), np.array(hx), np.array(null) if correct else np.zeros(len(xs))


def forward(d, method, top_k, min_score, device, cache=None):
    """Greedy mRMR/JMI/CMIM. One update per reference, no full pairwise matrix by default."""
    cfg = d.cfg
    names = d.features
    normalized = method == "mrmr" and cfg.mrmr_variant == "normalized"
    correct = normalized and cfg.bias_correction
    metric = {
        "mrmr": "normalized_mrmr" if normalized else "mid_over_hy",
        "jmi": "mean_cmi_over_hy",
        "cmim": "min_cmi_over_hy",
    }[method]
    # Greedy passes reuse the same compact columns many times.
    xs = [d.codes(c) for c in names]
    if cache is None:
        cache = ForwardCache([method])
    if cache.margins is None:
        needs_null = cache.pairwise and cfg.mrmr_variant == "normalized" and cfg.bias_correction
        cache.margins = _margins(d, device, xs, needs_null)
    rel, hx, null = cache.margins
    hy = ent(np.bincount(d.y))
    total = np.zeros(len(names))
    pair_conditional = np.zeros(len(names))
    smallest = np.full(len(names), np.inf)
    largest = np.zeros(len(names))
    strongest = np.full(len(names), -1, dtype=int)
    trace = [[] for _ in names] if method == "mrmr" and cfg.mrmr_trace else None
    exhausted = hx < 1e-12
    remaining = list(range(len(names)))
    refs = []

    def update(name, z):
        refs.append(name)
        for idx in chunks(remaining, cfg.feature_batch_size):
            cmi, residual_h, v = cache.measures(d, device, xs, name, z, idx)
            if method == "mrmr":
                # I(X;Y|S) - (I(X;Y)-I(X;S)) = I(X;S|Y) for raw MI in both modes.
                pair_conditional[idx] += cmi
                strongest[idx] = np.where(v > largest[idx], len(refs) - 1, strongest[idx])
                largest[idx] = np.maximum(largest[idx], v)
                exhausted[idx] |= hx[idx] - v < 1e-12
                if trace is not None:
                    for i, pair, cond in zip(idx, v, cmi):
                        trace[i].append((name, pair, cond))
            else:
                v = cmi
                exhausted[idx] |= residual_h < 1e-12
                smallest[idx] = np.minimum(smallest[idx], v)
            total[idx] += v

    for name in d.given:
        update(name, d.codes(name))
    records = []
    while remaining:
        size = len(refs)
        if method == "mrmr":
            mean_pair = total / max(1, size)
            mid = rel - mean_pair
            relevance, fraction, adjusted = mrmr_components(rel, null, hx, hy, mean_pair, largest)
            scores = adjusted if normalized else mid / hy
            value = scores * hy if normalized else mid
        else:
            value = rel if not size else total / size if method == "jmi" else smallest
            scores = value / hy

        def order(i, scores=scores):
            return exhausted[i], -scores[i], i

        best = min(remaining, key=order)
        stop = (
            exhausted[best]
            or scores[best] <= min_score
            or (top_k is not None and len(records) >= top_k)
        )
        for i in sorted(remaining, key=order) if stop else [best]:
            record = dict(
                feature=names[i],
                score=scores[i],
                metric=metric,
                mi=rel[i],
                nmi=rel[i] / hy,
                target_entropy=hy,
                feature_entropy=hx[i],
                redundancy=total[i] / size if size and method == "mrmr" else np.nan,
                mean_cmi=pair_conditional[i] / size if size and method == "mrmr" else np.nan,
                omitted_term=max(0.0, pair_conditional[i] / size - mid[i])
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
            if method == "mrmr":
                record.update(
                    mrmr_variant=cfg.mrmr_variant,
                    null_mi=null[i] if correct else np.nan,
                    relevance=relevance[i],
                    redundancy_fraction=fraction[i],
                    max_redundancy=largest[i] if size else np.nan,
                    most_redundant_with=refs[strongest[i]] if strongest[i] >= 0 else None,
                    mid_nats=mid[i],
                )
                if trace is not None:
                    record["mrmr_trace"] = _mrmr_trace(
                        trace[i], len(d.given), rel[i], null[i], hx[i], hy, normalized
                    )
                    trace[i].clear()
            records.append(record)
        if stop:
            break
        remaining.remove(best)
        if remaining:
            update(names[best], xs[best])
    return records
