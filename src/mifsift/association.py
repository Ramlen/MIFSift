"""Tests of conditional independence and normalized effects on contingency tables."""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import rel_entr, xlogy

from .inference import _table_draws, deviation_interval, result, tail

BINARY_EFFECTS = ("hellinger", "iv", "balanced_js")
ASSOCIATION = ("chi2", "g_test", *BINARY_EFFECTS)
_METRICS = {
    "chi2": "corrected_cramers_v",
    "g_test": "g_over_target_entropy",
    "hellinger": "hellinger_distance",
    "iv": "information_value",
    "balanced_js": "balanced_jensen_shannon_bits",
}


def _divide(a, b):
    return np.divide(
        a, b, out=np.zeros(np.broadcast_shapes(np.shape(a), np.shape(b)), float), where=b > 0
    )


def effects(a, methods):
    """Batch of (stratum, feature level, target) tables. Empty margins are inactive."""
    t = np.asarray(a, dtype=float)
    rows, cols = t.sum(-1, keepdims=True), t.sum(-2, keepdims=True)
    total = cols.sum(-1, keepdims=True)
    nz = total[:, :, 0, 0]
    n = nz.sum(1)
    expected = _divide(rows * cols, total)
    r = (rows[:, :, :, 0] > 0).sum(-1)
    c = (cols[:, :, 0, :] > 0).sum(-1)
    df = np.maximum(0, r - 1) * np.maximum(0, c - 1)
    out = {}
    if "chi2" in methods:
        pearson = _divide((t - expected) ** 2, expected).sum(axis=(2, 3))
        # Bergsma's correction is local to each observed contingency table.
        bias = _divide(df, nz - 1)
        rc = r - 1 - _divide((r - 1) ** 2, nz - 1)
        cc = c - 1 - _divide((c - 1) ** 2, nz - 1)
        denom = np.minimum(rc, cc)
        phi2 = _divide(pearson, nz)
        v2 = _divide(np.maximum(0, phi2 - bias), denom)
        raw2 = _divide(phi2, np.minimum(r - 1, c - 1))
        out["chi2"] = (pearson.sum(1), np.sqrt(np.clip(_divide((nz * v2).sum(1), n), 0, 1)))
        out["cramers_v"] = np.sqrt(np.clip(_divide((nz * raw2).sum(1), n), 0, 1))
    if "g_test" in methods:
        g = np.maximum(0, 2 * xlogy(t, _divide(t, expected)).sum(axis=(1, 2, 3)))
        entropy_mass = -xlogy(cols, _divide(cols, total)).sum(axis=(1, 2, 3))
        out["g_test"] = (g, np.clip(_divide(g, 2 * entropy_mass), 0, 1))
    if "hellinger" in methods or "balanced_js" in methods:
        conditional = _divide(t, cols)
        if "hellinger" in methods:
            root = np.sqrt(conditional)
            h2 = 0.5 * ((root[..., 0] - root[..., 1]) ** 2).sum(-1)
            h = np.sqrt(np.clip(_divide((nz * h2 * (c == 2)).sum(1), n), 0, 1))
            out["hellinger"] = (h, h)
        if "balanced_js" in methods:
            # MI in bits under a 50:50 mixture of the conditional distributions.
            mix = conditional.mean(axis=-1, keepdims=True)
            js = rel_entr(conditional, mix).sum(axis=(2, 3)) / (2 * np.log(2.0))
            score = np.clip(_divide((nz * js * (c == 2)).sum(1), n), 0, 1)
            out["balanced_js"] = (score, score)
    if "iv" in methods:
        # A half count for each class on *observed* levels only. Padding
        # up to the block's widest feature must never change this effect.
        smooth = t + 0.5 * (rows > 0)
        freq = _divide(smooth, smooth.sum(axis=2, keepdims=True))
        p, q = freq[..., 1], freq[..., 0]
        iv = (rel_entr(p, q) + rel_entr(q, p)).sum(axis=-1)
        score = np.maximum(0, _divide((nz * iv * (c == 2)).sum(1), n))
        out["iv"] = (score, score)
    active = (expected > 0) & (df[:, :, None, None] > 0)
    out["df"] = df.sum(1)
    out["sparse"] = ((expected < 5) & active).any(axis=(1, 2, 3))
    return out


def _active_tables(tab):
    for sub in tab:
        sub = sub[sub.sum(1) > 0][:, sub.sum(0) > 0]
        if min(sub.shape) > 1:
            yield sub


def _null_tables(tab, rng, count):
    """Conditional randomization with fixed margins in each stratum, in bounded batches."""
    step = max(1, 250_000 // tab.size)
    for start in range(0, count, step):
        size = min(step, count - start)
        batch = np.broadcast_to(tab, (size, *tab.shape)).copy()
        for j, t in enumerate(tab):
            ri, ci = np.where(t.sum(1) > 0)[0], np.where(t.sum(0) > 0)[0]
            if min(len(ri), len(ci)) < 2:
                continue
            draws = stats.random_table.rvs(t.sum(1)[ri], t.sum(0)[ci], size=size, random_state=rng)
            batch[:, j, ri[:, None], ci] = draws
        yield batch


def _tests(d, tab, items):
    """Test raw statistics, construct intervals for the displayed normalized effects."""
    active = list(_active_tables(tab))
    if not active:
        return {name: result(1.0, (0.0, 0.0), "degenerate", "degenerate") for name in items}
    p = {}
    if len(active) == 1 and active[0].shape == (2, 2):
        exact = stats.fisher_exact(active[0]).pvalue
        p = {name: (exact, "fisher_exact") for name in items}
    else:
        for name, row in items.items():
            if name in ("chi2", "g_test") and not row["sparse_table"]:
                p[name] = (
                    stats.chi2.sf(row["statistic"], row["degrees_of_freedom"]),
                    "pearson_chi2" if name == "chi2" else "likelihood_ratio_chi2",
                )
    simulate = set(items) - set(p)
    if simulate:
        null = {name: [] for name in simulate}
        for a in _null_tables(tab, np.random.default_rng(d.seed + 1), d.B):
            sampled = effects(a, simulate)
            for name in simulate:
                null[name].append(sampled[name][0])
        for name, draws in null.items():
            p[name] = (
                tail(np.concatenate(draws), items[name]["statistic"]),
                "fixed_margin_monte_carlo",
            )
    boot = {name: [] for name in items}
    for a in _table_draws(tab, np.random.default_rng(d.seed), d.B):
        sampled = effects(a, items)
        for name in items:
            boot[name].append(sampled[name][1])
    out = {}
    for name, row in items.items():
        scores = np.concatenate(boot[name])
        upper = np.inf if name == "iv" else 1.0
        bounds = deviation_interval(scores, row["score"], d.level, (0.0, upper))
        out[name] = result(
            p[name][0], bounds, p[name][1], "stratified_absolute_bootstrap", resamples=d.B
        )
    return out


def association(screen, requested):
    """Use one encoded block and one joint histogram for all requested effects."""
    d = screen.d
    methods = [m for m in ASSOCIATION if m in requested]
    out = {m: [] for m in methods}
    for names, batch, _ in screen.histograms():
        computed = effects(batch, methods)
        for i, col in enumerate(names):
            items = {}
            for name in methods:
                statistic, score = computed[name]
                row = dict(
                    feature=col,
                    score=float(score[i]),
                    metric=_METRICS[name],
                    statistic=float(statistic[i]),
                    degrees_of_freedom=int(computed["df"][i]),
                    sparse_table=bool(computed["sparse"][i]),
                    conditioning=screen.scope,
                    strata=batch.shape[1],
                    n_scored=len(screen.y),
                    device=screen.device,
                )
                if name == "chi2":
                    row.update(chi2=row["statistic"], cramers_v=float(computed["cramers_v"][i]))
                elif name == "g_test":
                    row["g_statistic"] = row["statistic"]
                items[name] = row
            if d.infer:
                for name, fields in _tests(d, batch[i], items).items():
                    items[name].update(fields)
            for name, row in items.items():
                out[name].append(row)
    return out
