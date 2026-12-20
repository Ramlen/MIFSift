"""Discrete vector information and feature contributions on observed states only."""

from __future__ import annotations

from functools import lru_cache, partial
from math import comb

import numpy as np
import pandas as pd
from scipy.special import xlogy
from sklearn.metrics.cluster import expected_mutual_information

from .normalization import denominator, divide, report_fields

_EPS = 1e-13


def _compress(screen):
    """Refine the partition one column at a time. Recover codes only for final states."""
    d = screen.d
    ids = np.zeros(len(screen.y), np.int32) if screen.z is None else screen.z
    links = []
    for name in d.features:
        codes = d.codes(name, rows=screen.rows)
        ids, levels = pd.factorize(ids.astype(np.int64) * 256 + codes)
        if len(levels) > d.cfg.joint_max_states:
            raise ValueError(
                "Observed (Z, X) combinations exceed joint_max_states. Reduce the candidate "
                "set, bins or max_categories, or increase joint_max_states if supported by the data."
            )
        links.append(levels)
    states = len(levels)
    counts = np.bincount(ids * d.k + screen.y, minlength=states * d.k).reshape(states, d.k)
    pos = np.arange(states)
    columns = np.empty((len(links), states), dtype=np.uint8)
    for j in reversed(range(len(links))):
        keys = links[j][pos]
        columns[j] = keys % 256
        pos = keys // 256
    return counts, pd.factorize(pos)[0], columns


def _merge(a, b):
    """Refine integer groups without storing or hashing Python tuples."""
    return pd.factorize(a * (int(b.max()) + 1) + b)[0]


def _aggregate(counts, ids):
    """Collapse states into a subvector, for the observed or batched bootstrap counts."""
    if len(counts) == 1:
        table = np.zeros((int(ids.max()) + 1, counts.shape[-1]), np.int64)
        np.add.at(table, ids, counts[0])
        return table[None]
    order = np.argsort(ids, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(ids[order])) + 1]
    return np.add.reduceat(counts[:, order], starts, axis=1)


def _blocks(table, groups):
    order = np.argsort(groups, kind="stable")
    return np.split(table[order], np.flatnonzero(np.diff(groups[order])) + 1)


def _null(blocks, n):
    """Fixed-margin chance MI averaged over the conditioning strata."""
    total = 0.0
    for table in blocks:
        if len(table) == 1:
            continue
        tab = table[:, table.any(axis=0)]
        if tab.shape[1] > 1:
            size = int(tab.sum())
            if size == len(tab):  # Every permutation gives a perfect fit.
                c = tab.sum(axis=0)
                total += size * np.log(size) - xlogy(c, c).sum()
            else:
                total += size * expected_mutual_information(np.ascontiguousarray(tab), size)
    return max(0.0, total / n)


def _sumlog(a):
    return xlogy(a, a).reshape(len(a), -1).sum(axis=1)


def _clean(x):
    return np.where(np.abs(x) < _EPS, 0.0, x)


def _partition(z, columns, full, mask):
    if mask == full:
        return np.arange(len(z))
    ids = z
    while mask:
        bit = mask & -mask
        ids = _merge(ids, columns[bit.bit_length() - 1])
        mask ^= bit
    return ids


def _aliases(z, columns):
    """Partition copies, allowing a different level permutation in each Z stratum."""
    groups = {}
    for j, column in enumerate(columns):
        key = _merge(z, column).astype(np.int32).tobytes()
        groups.setdefault(key, []).append(j)
    return [members for members in groups.values() if len(members) > 1]


class _Game:
    """One set of partitions shared by point estimates and all sampling replicates."""

    def __init__(self, screen):
        self.counts, self.z, self.columns = _compress(screen)
        self.n = len(screen.y)
        self.m = len(self.columns)
        self.full = (1 << self.m) - 1
        self.cfg = screen.d.cfg
        self.strata = int(self.z.max()) + 1
        # A local, bounded cache. In particular do not retain n-row arrays per coalition.
        budget = max(1, (32 * 2**20) // self.z.nbytes)
        self.partition = lru_cache(maxsize=budget)(
            partial(_partition, self.z, self.columns, self.full)
        )
        self.aliases = _aliases(self.z, self.columns)

    def _without(self):
        # Prefix/suffix intersections cost O(m * states), even for many repeated columns.
        suffixes = [self.z]
        for c in self.columns[:0:-1]:
            suffixes.append(_merge(suffixes[-1], c))
        prefix = self.z
        for c in self.columns:
            yield _merge(prefix, suffixes.pop())
            prefix = _merge(prefix, c)

    def evaluate(self, counts, methods, orders, *, observed=False):
        """Raw and chance contributions. All nats are relative to the same Z."""
        base = _aggregate(counts, self.z)
        zlog = _sumlog(base.sum(axis=2))
        hy = _clean((zlog - _sumlog(base)) / self.n)
        correct = observed and self.cfg.bias_correction

        def value(ids, *, chance=True):
            table = _aggregate(counts, ids)
            xlog = _sumlog(table.sum(axis=2))
            hx = _clean((zlog - xlog) / self.n)
            mi = np.clip(_clean(hy + (_sumlog(table) - xlog) / self.n), 0, np.minimum(hx, hy))
            null = 0.0
            if correct and chance and hx[0] and hy[0]:
                parent = np.empty(table.shape[1], dtype=np.intp)
                parent[ids] = self.z
                null = _null(_blocks(table[0], parent), self.n)
            return mi, null, hx

        @lru_cache(maxsize=4096)
        def coalition(mask):
            return value(self.partition(mask))

        joint, joint_null, joint_h = coalition(self.full)
        if "shapley_mi" in methods:
            hx = np.stack([coalition(1 << j)[2] for j in range(self.m)], axis=1)
        else:
            hx = np.stack(
                [value(self.partition(1 << j), chance=False)[2] for j in range(self.m)], axis=1
            )
        shape = (len(counts), self.m)
        stats = {}
        if "unique_mi" in methods:
            raw = np.empty(shape)
            null = np.zeros(self.m)
            for j, ids in enumerate(self._without()):
                reduced = _aggregate(counts, ids)
                residual = (_sumlog(reduced.sum(axis=2)) - _sumlog(reduced)) / self.n
                raw[:, j] = np.maximum(0, _clean(joint - hy + residual))
                if correct:
                    null[j] = _null(_blocks(self.counts, ids), self.n)
            stats["unique_mi"] = raw, null, None
        if "shapley_mi" in methods:
            raw = np.zeros(shape)
            null = np.zeros(self.m)
            se = np.zeros(self.m)
            if orders is None:
                # A given size s predecessor set has weight 1 / (m * C(m-1,s)).
                weights = [1 / (self.m * comb(self.m - 1, s)) for s in range(self.m)]
                for mask in range(self.full):
                    before, chance, _ = coalition(mask)
                    weight = weights[mask.bit_count()]
                    remaining = self.full ^ mask
                    while remaining:
                        bit = remaining & -remaining
                        j = bit.bit_length() - 1
                        after, expected, _ = coalition(mask | bit)
                        raw[:, j] += (after - before) * weight
                        null[j] += (expected - chance) * weight
                        remaining ^= bit
            else:
                # Whole orders telescope even if the Monte Carlo budget is one.
                mean = np.zeros(self.m)
                m2 = np.zeros(self.m)
                gains = np.empty_like(raw)
                correction = np.empty_like(null)
                for step, order in enumerate(orders, 1):
                    mask = 0
                    before, chance = 0.0, 0.0
                    for j in order:
                        mask |= 1 << int(j)
                        after, expected, _ = coalition(mask)
                        gains[:, j] = after - before
                        correction[j] = expected - chance
                        before, chance = after, expected
                    # Symmetrize exchangeable copies within each sampled order.
                    # The first eligible representative must not lose its vote by chance.
                    for same in self.aliases:
                        gains[:, same] = gains[:, same].mean(axis=1, keepdims=True)
                        correction[same] = correction[same].mean()
                    raw += gains
                    null += correction
                    if observed:
                        net = gains[0] - correction
                        delta = net - mean
                        mean += delta / step
                        m2 += delta * (net - mean)
                raw /= len(orders)
                null /= len(orders)
                if observed:
                    se = (
                        np.sqrt(np.maximum(0, m2) / ((len(orders) - 1) * len(orders)))
                        if len(orders) > 1
                        else np.full(self.m, np.nan)
                    )
            stats["shapley_mi"] = _clean(raw), _clean(null), se
        return stats, hx, hy, joint, joint_null, joint_h


def vector_scores(screen, methods):
    d = screen.d
    game = _Game(screen)
    cfg = d.cfg
    mode = cfg.mi_normalization
    orders = None
    if "shapley_mi" in methods and game.m > cfg.shapley_exact_max:
        rng = np.random.default_rng(d.seed)
        orders = [rng.permutation(game.m) for _ in range(cfg.shapley_permutations)]
    stats, hx, hy, joint, chance, joint_h = game.evaluate(
        game.counts[None], methods, orders, observed=True
    )
    hy, joint, joint_h = hy[0], joint[0], joint_h[0]
    common = dict(
        target_entropy=hy,
        joint_mi=joint,
        joint_entropy=joint_h,
        joint_null_mi=chance if cfg.bias_correction else np.nan,
        joint_score=divide(_clean(joint - chance).item(), denominator(mode, joint_h, hy)),
        joint_states=len(game.counts),
        singleton_fraction=float(np.count_nonzero(game.counts.sum(axis=1) == 1) / game.n),
        conditioning=screen.scope,
        strata=game.strata,
        n_scored=game.n,
        device="cpu",
        mi_normalization=mode,
    )
    output = {}
    copies = {j: same[0] for same in game.aliases for j in same[1:]}
    duplicated = {j for same in game.aliases for j in same}
    for method, (values, null, se) in stats.items():
        rows = []
        for j in range(game.m):
            alias = copies.get(j)
            raw, h = values[0, j], hx[0, j]
            net = _clean(raw - null[j]).item()
            scale = denominator(mode, h, hy)
            row = dict(
                common,
                feature=d.features[j],
                metric=method + "_" + mode,
                score=divide(net, scale),
                mi_denominator=scale,
                criterion_nats=net,
                feature_entropy=h,
                null_mi=null[j] if cfg.bias_correction else np.nan,
                redundant=h <= _EPS,
            )
            row[method] = raw
            row.update(report_fields(cfg, net, h, hy))
            if method == "unique_mi":
                row["without_mi"] = max(0.0, joint - raw)
                if j in duplicated:
                    row["redundant"] = True
            else:
                row.update(
                    shapley_exact=orders is None,
                    shapley_se=se[j],
                    shapley_permutations=0 if orders is None else len(orders),
                    vector_duplicate_of=d.features[alias] if alias is not None else None,
                    redundant=h <= _EPS or alias is not None,
                )
            rows.append(row)
        output[method] = rows
    if d.infer:
        _inference(d, game, output, orders)
    return output


def _replicates(game, rng, draws):
    """Resample full observed states within (Z, Y), once for all subvector estimates."""
    table = game.counts
    # Bound the largest working table and the per-coalition cache of scalar replicates.
    step = max(1, min(128, 500_000 // table.size))
    groups = _blocks(np.arange(len(table)), game.z)
    for start in range(0, draws, step):
        size = min(step, draws - start)
        batch = np.zeros((size, *table.shape), dtype=np.int64)
        for group in groups:
            for label, freq in enumerate(table[group].T):
                total = int(freq.sum())
                if total:
                    batch[:, group, label] = rng.multinomial(total, freq / total, size=size)
        yield batch


def _inference(d, game, output, orders):
    """Conditional independence tests and fixed-correction, fixed-order uncertainty."""
    from .inference import deviation_interval, result
    from .interactions import _conditional

    rng = np.random.default_rng(d.seed)
    # Keep the conditional tests invariant when both methods share one screen.
    marginal_rng = np.random.default_rng(np.random.SeedSequence(d.seed).spawn(1)[0])
    step = min(512, d.B, max(1, 500_000 // (256 * d.k)))
    offsets = {
        key: np.array([r["null_mi"] if d.cfg.bias_correction else 0 for r in rows])
        for key, rows in output.items()
    }
    draws = {k: [] for k in output}
    for batch in _replicates(game, rng, d.B):
        stats, hx, hy, *_ = game.evaluate(batch, output, orders)
        scale = denominator(d.cfg.mi_normalization, hx, hy[:, None])
        for method, (values, _, _) in stats.items():
            draws[method].append(divide(values - offsets[method], scale))
    samples = {k: np.concatenate(v) for k, v in draws.items()}
    representatives = {j: same[0] for same in game.aliases for j in same[1:]}
    marginal_tests = {}
    for j, ids in enumerate(game._without()):
        # Full conditional independence is necessary for zero raw Shapley value.
        # The empty coalition is also necessary. Bonferroni does not assume that
        # these two endpoint tests are independent.
        blocks = _blocks(game.counts, ids)
        p, label = _conditional(blocks, rng, d.B, step)
        for method in ("unique_mi", "shapley_mi"):
            if method not in output:
                continue
            row = output[method][j]
            value, test = p, "unique_" + label
            if method == "shapley_mi" and game.m > 1:
                # Identical partitions get the same Monte Carlo draw, including
                # when a later alias cannot be selected as its own representative.
                if j not in representatives:
                    one = game.partition(1 << j)
                    table = _aggregate(game.counts[None], one)[0]
                    z = np.empty(len(table), dtype=np.intp)
                    z[one] = game.z
                    marginal_tests[j] = _conditional(_blocks(table, z), marginal_rng, d.B, step)
                marginal, name = marginal_tests[representatives.get(j, j)]
                value = min(1.0, 2 * min(marginal, p))
                test = f"shapley_endpoints_{name}_{label}_bonferroni"
            high = row["target_entropy"] if d.cfg.mi_normalization == "none" else 1.0
            bounds = deviation_interval(
                samples[method][:, j],
                row["score"],
                d.level,
                (-np.inf if d.cfg.bias_correction else 0, high),
            )
            row.update(
                result(value, bounds, test, "vector_stratified_absolute_bootstrap", resamples=d.B)
            )
