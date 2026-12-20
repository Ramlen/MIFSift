"""Tests and confidence intervals for fixed direction scores and discrete screens."""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import xlogy

from .direct import both_directions
from .information import expected, info, mrmr_components
from .metrics import _correlation, _eta, _kendall, _pearson_values
from .normalization import denominator, divide

FIELDS = ["p_value", "q_value", "ci_low", "ci_high", "passes_fdr", "p_method", "ci_method"]


def result(p, bounds, p_method, ci_method, **extra):
    return dict(
        p_value=float(np.clip(p, 0.0, 1.0)),
        ci_low=float(bounds[0]),
        ci_high=float(bounds[1]),
        p_method=p_method,
        ci_method=ci_method,
        **extra,
    )


def adjusted(d, rows):
    """Adjust the full family before top-k, display filtering or score thresholding."""
    valid = [r for r in rows if np.isfinite(r.get("p_value", np.nan))]
    if valid:
        q = stats.false_discovery_control([r["p_value"] for r in valid], method=d.cfg.fdr)
        for r, v in zip(valid, q):
            r.update(q_value=float(v), passes_fdr=bool(v <= d.alpha))
    for r in rows:
        r.update(confidence_level=d.level, fdr_method=d.cfg.fdr)
        if "q_value" not in r:
            r.update(p_value=np.nan, q_value=np.nan, passes_fdr=False)
            r.setdefault("ci_low", np.nan)
            r.setdefault("ci_high", np.nan)
            r.setdefault("p_method", "unavailable")
            r.setdefault("ci_method", "unavailable")


def tail(draws, observed):
    """One-sided Monte Carlo tail including the observed statistic."""
    draws = np.asarray(draws)
    return (1 + np.count_nonzero(draws >= observed - 1e-12)) / (len(draws) + 1)


def interval(draws, level, *, center=None, limits=(-np.inf, np.inf)):
    a = (1 - level) / 2
    bounds = np.quantile(draws, [a, 1 - a], axis=0)
    if center is not None:
        bounds = 2 * np.asarray(center) - bounds[::-1]
    return np.clip(bounds, *limits)


def deviation_interval(draws, theta, level, limits):
    """Project a symmetric absolute-error bootstrap interval to the parameter space."""
    radius = np.quantile(np.abs(np.asarray(draws) - theta), level)
    return np.clip([theta - radius, theta + radius], *limits)


def abs_interval(bounds):
    lo, hi = bounds
    return (0.0 if lo <= 0 <= hi else min(abs(lo), abs(hi)), max(abs(lo), abs(hi)))


def _auc_test(d, x, pos, neg, up):
    """Two-sided test handles the sign search. Project a CI for AUC onto max(A,1-A)."""
    m, n = pos.sum(), neg.sum()
    total = int(m + n)
    sizes = pos + neg
    small = min(m, n) <= 8
    exact = small and total <= 10000 and sizes.max() == 1
    if small and not exact:
        return None
    kind = "exact" if exact else "asymptotic"
    # The grouped scores already contain U and the pooled tie counts. Avoid a
    # second sort of all rows in the asymptotic Mann-Whitney test.
    a = np.cumsum(neg) - neg * 0.5
    if exact:
        p = stats.mannwhitneyu(
            x[d.y == 1], x[d.y == 0], alternative="two-sided", method=kind
        ).pvalue
    else:
        pairs = float(m) * n
        distance = abs(pos @ a - pairs * 0.5)
        # Equivalent to N+1-sum(t**3-t)/(N*(N-1)), stable even for one huge tie.
        t = sizes.astype(float)
        correction = t @ ((total - t) * (total + t)) / (total * (total - 1))
        sd = np.sqrt(pairs * correction / 12)
        p = 2 * stats.norm.sf(max(0.0, distance - 0.5) / sd)
    # Placement variances in O(number of unique scores), without positive-negative matrices.
    a /= n
    b = 1 - (np.cumsum(pos) - pos * 0.5) / m
    variance = 0.0
    if min(m, n) > 1:
        variance = (pos @ ((a - up) ** 2)) / (m * (m - 1)) + (neg @ ((b - up) ** 2)) / (n * (n - 1))
    if variance > 1e-20 and not small:
        radius = stats.norm.ppf((1 + d.level) / 2) * np.sqrt(variance)
        ci = "delong_projected"
    else:
        # DeLong degenerates at perfect separation. Bounded differences gives a
        # conservative finite-sample interval for a fixed scalar scoring function.
        radius = np.sqrt(0.5 * (1 / m + 1 / n) * np.log(2 / (1 - d.level)))
        ci = "bounded_difference_projected"
    bounds = 0.5 + np.asarray(abs_interval((up - 0.5 - radius, up - 0.5 + radius)))
    return result(p, np.minimum(bounds, 1.0), "mann_whitney_" + kind + "_two_sided", ci)


def direct_tests(d, x, pos, neg, up, down, keys):
    tests = {}
    if len(pos) == 1:
        return {k: result(1.0, (up[k], up[k]), "constant", "constant") for k in keys}
    if "roc_auc" in keys:
        auc = _auc_test(d, x, pos, neg, up["roc_auc"])
        if auc:
            tests["roc_auc"] = auc
    boot = [k for k in keys if k not in tests]
    if not boot:
        return tests
    # Null: both classes sample independently from the pooled score distribution.
    # Alternative: preserve each class distribution and the observed class counts.
    m, n = pos.sum(), neg.sum()
    pool = (pos + neg) / (m + n)
    p1, p0 = pos / m, neg / n
    rng = np.random.default_rng(d.seed)
    observed = np.array([max(up[k], down[k]) for k in boot])
    null = np.empty((d.B, len(boot)))
    draws = np.empty((d.B, 2, len(boot)))
    for i in range(d.B):
        h, low = both_directions(rng.multinomial(m, pool), rng.multinomial(n, pool), d.cfg)
        null[i] = [max(h[k], low[k]) for k in boot]
        h, low = both_directions(rng.multinomial(m, p1), rng.multinomial(n, p0), d.cfg)
        draws[i, 0] = [h[k] for k in boot]
        draws[i, 1] = [low[k] for k in boot]
    # Simultaneous one-direction intervals (Bonferroni), then monotone projection.
    bounds = interval(draws, 1 - (1 - d.level) / 2).max(axis=1)
    for j, k in enumerate(boot):
        if k == "roc_auc":
            bounds[:, j] = np.clip(bounds[:, j], 0.5, 1.0)
        tests[k] = result(
            tail(null[:, j], observed[j]),
            bounds[:, j],
            "pooled_bootstrap_max",
            "stratified_bootstrap_simultaneous",
            resamples=d.B,
        )
    return tests


def stratified(y, seed, B):
    labels = [np.flatnonzero(y == k) for k in np.unique(y)]
    rng = np.random.default_rng(seed)
    for _ in range(B):
        yield np.concatenate([rng.choice(group, len(group)) for group in labels])


def contingency(x, y, z, k):
    """Compact integer-coded table Z by X by Y."""
    width = int(x.max()) + 1
    key = x.astype(np.int64)
    nz = 1
    if z is not None:
        nz = int(z.max()) + 1
        key += z.astype(np.int64) * width
    return np.bincount(key * k + y, minlength=nz * width * k).reshape(nz, width, k)


def _table_draws(tab, rng, B, *, null=False):
    """Conditional multinomial bootstrap with fixed stratum and class totals."""
    # Do not materialize B copies of a large contingency table at once.
    sums = tab.sum(axis=1)
    probs = tab.sum(axis=2)
    for i in range(0, B, max(1, 500_000 // tab.size)):
        size = min(B - i, max(1, 500_000 // tab.size))
        out = np.zeros((size, *tab.shape), np.int64)
        for j, k in zip(*np.nonzero(sums)):
            p = probs[j] if null else tab[j, :, k]
            out[:, j, :, k] = rng.multinomial(int(sums[j, k]), p / p.sum(), size)
        yield out


def _independence(tab, mi, d):
    """Analytic fixed-table tests, with a fitted null bootstrap for sparse tables."""
    dof = 0
    sparse = False
    for t in tab:
        sub = t[t.sum(1) > 0][:, t.sum(0) > 0]
        if min(sub.shape) < 2:
            continue
        if sub.shape == (2, 2):
            fisher_table = sub
        dof += (sub.shape[0] - 1) * (sub.shape[1] - 1)
        if float(sub.sum(1).min()) * float(sub.sum(0).min()) / sub.sum() < 5.0:
            sparse = True
    if not dof:
        return 1.0, "degenerate"
    if dof == 1:  # Exactly one informative 2x2 table. Ignore empty or fixed strata.
        return stats.fisher_exact(fisher_table).pvalue, "fisher_exact"
    if not sparse:
        return stats.chi2.sf(2 * tab.sum() * mi, dof), "g_test_chi2"
    rng = np.random.default_rng(d.seed)
    draws = np.concatenate([info(a)[0] for a in _table_draws(tab, rng, d.B, null=True)])
    return tail(draws, mi), "conditional_null_bootstrap"


def _dense_mi_se(tab, denom):
    """First-order delta SE conditional on (stratum, target) totals.

    With dense fixed cells the leading fixed-margin bias df/(2n) is constant.
    Vary X within each (Z,Y) cell, centering the log density ratio separately.
    """
    if tab.sum() < 10000:
        return None
    variance = 0.0
    for t in tab:
        counts = t[t.sum(1) > 0][:, t.sum(0) > 0].astype(float)
        if min(counts.shape) < 2:
            continue
        if counts.min() < 5:
            return None
        col = counts.sum(0)
        logratio = np.log(counts * counts.sum() / (counts.sum(1)[:, None] * col))
        diff = logratio - (counts * logratio).sum(0) / col
        variance += np.sum(counts * diff**2)
    if variance < 1e-14:
        return None
    return np.sqrt(variance) / tab.sum() / denom


def table_test(d, tab, score, kind, old_p=None, hy_total=None, *, mode="target"):
    """Inference on the displayed score. Use raw MI for the independence test."""
    mi, _, hy = info(tab[None])
    if old_p is not None:
        p, label = old_p, "conditional_permutation"
    else:
        p, label = _independence(tab, mi[0], d)
    if hy[0] <= 1e-13 or label == "degenerate":
        return result(1.0, (score, score), label, "degenerate")
    corrected = kind.startswith("corrected_")
    lower = -np.inf if corrected else 0.0
    upper = hy[0] if mode == "none" else 1.0
    # Greedy criteria explicitly use marginal H(Y) even when the table is conditional.
    target = hy[0] if hy_total is None else hy_total
    # The dense-table delta method assumes a constant denominator. Any scale
    # involving H(X|Z) must be evaluated anew on each conditional bootstrap draw.
    if kind != "eta" and label == "g_test_chi2" and mode in ("target", "none"):
        se = _dense_mi_se(tab, target if mode == "target" else 1.0)
        if se is not None:
            half = stats.norm.ppf((1 + d.level) / 2) * se
            return result(
                p,
                (max(score - half, lower), min(upper, score + half)),
                label,
                "fixed_strata_delta",
                std_error=se,
            )
    rng = np.random.default_rng(d.seed)
    draws = []
    for a in _table_draws(tab, rng, d.B):
        if kind == "eta":
            v = _eta(a.sum(axis=3), a[:, :, :, 1])
        else:
            v, hx, _ = info(a)
            if corrected:
                v = v - expected(a)
            v = divide(v, denominator(mode, hx, target))
        draws.append(v)
    bounds = deviation_interval(np.concatenate(draws), score, d.level, (lower, upper))
    return result(p, bounds, label, "fixed_strata_absolute_bootstrap", resamples=d.B)


def entropy_test(d, tab, score):
    """Uniformity over the observed global alphabet of X, conditional on Z."""
    counts = tab.sum(2)
    counts = counts[counts.sum(1) > 0][:, counts.sum(0) > 0]
    groups, k = counts.shape
    if k == 1:
        return result(1.0, (0.0, 0.0), "constant", "constant")
    totals = counts.sum(1)
    n = totals.sum()
    limit = np.log(k)
    observed = 2 * n * max(0.0, limit - score)
    sparse = totals.min() / k < 5.0
    rng = np.random.default_rng(d.seed)
    draws = np.zeros(d.B)
    null = np.zeros(d.B)
    for c, m in zip(counts, totals):

        def contribution(prob, m=m):
            a = rng.multinomial(m, prob, d.B)
            return (m * np.log(m) - xlogy(a, a).sum(1)) / n

        draws += contribution(c / m)
        if sparse:
            null += contribution(np.ones(k) / k)
    p = tail(-null, -score) if sparse else stats.chi2.sf(observed, groups * (k - 1))
    bounds = deviation_interval(draws, score, d.level, (0.0, limit))
    return result(
        p,
        bounds,
        "uniform_null_bootstrap" if sparse else "uniform_g_chi2",
        "stratified_absolute_bootstrap",
        resamples=d.B,
    )


def correlation_test(d, x, y, z, kind, observed):
    """Two-sided signed coefficient test. Project the signed interval to absolute value."""
    if np.max(x) == np.min(x):
        return result(1.0, (0.0, 0.0), "constant", "constant")
    if len(x) < 3:
        return result(1.0, (0.0, 1.0), "insufficient_data", "full_range")

    if kind == "pearson":
        x = _pearson_values(x)

    def stat(a, b, s):
        if kind == "kendall":
            return _kendall(a, b, s)
        if kind == "spearman":
            a = stats.rankdata(a)
        return _correlation(a, b.astype(float), s)

    if z is None and (
        (kind == "pearson" and np.bincount(y).min() >= 2)
        or (len(y) > 500 and np.bincount(y).min() >= 10)
    ):
        if kind == "pearson":
            p = stats.pearsonr(x, y).pvalue
            label = "point_biserial_t"
        elif kind == "spearman":
            p = stats.spearmanr(x, y).pvalue
            label = "spearman_asymptotic"
        else:
            p = stats.kendalltau(x, y).pvalue
            label = "kendall_tie_corrected"
    else:
        rng = np.random.default_rng(d.seed)
        if z is None:
            groups = [np.arange(len(x))]
        else:
            groups = np.split(np.argsort(z, kind="stable"), np.cumsum(np.bincount(z))[:-1])
        null = np.empty(d.B)
        for i in range(d.B):
            sampled = np.empty_like(x)
            for g in groups:
                if len(g):
                    sampled[g] = rng.choice(x[g], len(g))
            null[i] = abs(stat(sampled, y, z))
        p, label = tail(null, abs(observed)), "conditional_null_bootstrap"
    values = [
        stat(x[idx], y[idx], None if z is None else z[idx]) for idx in stratified(y, d.seed, d.B)
    ]
    signed = interval(values, d.level, limits=(-1.0, 1.0))
    return result(
        p,
        abs_interval(signed),
        label,
        "signed_bootstrap_projected",
        signed_ci_low=signed[0],
        signed_ci_high=signed[1],
        resamples=d.B,
    )


def screen_tests(screen, rows, method):
    d = screen.d
    for r in rows:
        if r.get("p_method"):
            continue
        c = r["feature"]
        if method in ("mi", "stats", "entropy") or c in d.cats:
            tab = contingency(d.codes(c, rows=screen.rows), screen.y, screen.z, d.k)
            if method == "entropy":
                test = entropy_test(d, tab, r["score"])
            else:
                perm = r.get("p_value", np.nan)
                test = table_test(
                    d,
                    tab,
                    r["score"],
                    r["metric"],
                    perm if np.isfinite(perm) else None,
                    mode=d.cfg.mi_normalization if method in ("mi", "stats") else "target",
                )
        else:
            x = d.numerical(c, screen.rows)
            if np.isnan(x).any():
                x = np.where(np.isnan(x), 0.0 if np.isnan(x).all() else np.nanmedian(x), x)
            test = correlation_test(d, x, screen.y, screen.z, method, r[method])
        r.update(test)


def _criterion(x, y, refs, k, hy, method, cfg):
    """Fixed-reference greedy criterion in a bootstrap sample."""
    terms = []
    for s in refs:
        a = contingency(x, y, s, k)
        if method == "mrmr":
            terms.append(info(a.sum(axis=2).T[None, None])[0][0])
        else:
            terms.append(info(a[None])[0][0])
    if method == "mrmr":
        tab = contingency(x, y, None, k)[None]
        rel, hx, _ = info(tab)
        if cfg.mrmr_variant == "normalized":
            null = expected(tab)[0] if cfg.bias_correction else 0.0
            return float(mrmr_components(rel[0], null, hx[0], hy, np.mean(terms), max(terms))[2])
        return (rel[0] - np.mean(terms)) / hy
    return (np.mean(terms) if method == "jmi" else min(terms)) / hy


def greedy_tests(d, rows, method):
    """Test candidates against their observed reference set. Do not rerun selection."""
    import pandas as pd

    refs = []
    joint = np.zeros(d.n, dtype=np.int64)

    def add(code):
        nonlocal joint
        refs.append(code)
        joint = pd.factorize(joint * 256 + code)[0]

    for c in d.given:
        add(d.codes(c))
    groups = None
    for r in rows:
        x = d.codes(r["feature"])
        hy = r["target_entropy"]
        assert r["reference_count"] == len(refs)
        r["inference_scope"] = "fixed_references"
        if not refs or (len(refs) == 1 and method != "mrmr"):
            a = contingency(x, d.y, refs[0] if refs else None, d.k)
            if r.get("mrmr_variant") == "normalized" and d.cfg.bias_correction:
                # The first score is the positive part of corrected NMI. Transform
                # its signed interval by the same monotone projection as the score.
                signed = (r["mi"] - r["null_mi"]) / hy
                test = table_test(d, a, signed, "corrected_nmi", hy_total=hy)
                test["ci_low"] = max(0.0, test["ci_low"])
                test["ci_high"] = max(0.0, test["ci_high"])
                r.update(test)
            else:
                r.update(table_test(d, a, r["score"], "nmi", hy_total=hy))
        else:
            if groups is None:
                # Singletons cannot supply a different X under the fitted conditional null.
                size = np.bincount(joint)
                start = np.cumsum(size) - size
                groups = np.argsort(joint, kind="stable"), start[joint], size[joint]
            order, first, length = groups
            rng = np.random.default_rng(d.seed + 1)
            draws = np.empty(d.B)
            null = np.empty(d.B)
            for i, idx in enumerate(stratified(d.y, d.seed, d.B)):
                draws[i] = _criterion(
                    x[idx], d.y[idx], [s[idx] for s in refs], d.k, hy, method, d.cfg
                )
                sim = x[order[first + rng.integers(length)]]
                null[i] = _criterion(sim, d.y, refs, d.k, hy, method, d.cfg)
            ci = deviation_interval(
                draws,
                r["score"],
                d.level,
                (-np.inf if r.get("mrmr_variant") == "mid" else 0.0, 1.0),
            )
            r.update(
                result(
                    tail(null, r["score"]),
                    ci,
                    "fixed_reference_null_bootstrap",
                    "stratified_absolute_bootstrap",
                    resamples=d.B,
                )
            )
        r["reference_strata"] = int(joint.max()) + 1
        if r["selected"]:
            add(x)
            groups = None
