"""A one-sided certificate for the oracle Brier loss after dropping coordinates."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta


def _pair_penalty(weights, kernel, observed, delta, bound):
    log_risk = np.log(1 / delta)
    if bound == "hoeffding":
        return np.sqrt(2 * np.dot(weights, weights) * log_risk)
    # Conditional on the matching, lambda = 1 / (2 max w) is fixed. Keep
    # its reciprocal to handle tiny matched masses without overflow.
    scale = 2 * weights.max(initial=0.0)
    if scale == 0:
        return 0.0
    terms = weights / scale
    terms *= kernel
    # K >= -1.5, so all factors are at least 1/4. The conditional expectation
    # of their product is bounded by exp(lambda * E[observed | matching]).
    np.log1p(terms, out=terms)
    lower = scale * (terms.sum() - log_risk)
    return max(0.0, observed - lower)


def information_loss(
    y,
    score,
    retained=None,
    *,
    population_weights=None,
    prior=None,
    continuous=False,
    lipschitz=None,
    confidence_level=0.95,
    independent_audit=False,
    random_state=42,
    bound="log",
):
    """Use one frozen full-model score and disjoint, label-blind audit pairs.

    independent_audit explicitly asserts the sampling and independence assumptions.
    The returned lower confidence bound is for the oracle gap, not model LOCO.
    Choose bound before looking at audit outcomes. "log" uses the log of a
    product of nonnegative factors, "hoeffding" reproduces the 0.10.7 penalty.
    No confidence claim is made in diagnostic mode.
    """
    from .operating import _aligned

    if not isinstance(bound, str) or bound not in ("log", "hoeffding"):
        raise ValueError("bound must be 'log' or 'hoeffding'")
    if not isinstance(independent_audit, (bool, np.bool_)) or not isinstance(
        continuous, (bool, np.bool_)
    ):
        raise ValueError("independent_audit and continuous require booleans")
    _aligned(y, score, retained)
    y = np.asarray(y, dtype=float)
    g = np.asarray(score, dtype=float)
    n = len(y)
    if (
        n < 2
        or y.shape != (n,)
        or not np.isin(y, [0.0, 1.0]).all()
        or g.shape != (n,)
        or not (np.isfinite(g) & (g >= 0) & (g <= 1)).all()
    ):
        raise ValueError("Require aligned binary labels and full scores in [0,1]")
    if not 0 < confidence_level < 1 or (prior is not None and not 0 < prior < 1):
        raise ValueError("Invalid confidence or population prior")
    z = pd.DataFrame(np.zeros(n, dtype=int) if retained is None else retained)
    if not len(z.columns) or len(z) != n or z.isna().any().any():
        raise ValueError("Use complete retained coordinates or explicitly encode missing strata")
    rng = np.random.default_rng(random_state)
    order = rng.permutation(n)
    bias = 0.0
    design = population_weights is not None
    if continuous:
        if (
            design
            or retained is None
            or lipschitz is None
            or not np.isfinite(lipschitz)
            or lipschitz < 0
        ):
            raise ValueError(
                "Continuous mode requires iid audit and a certified finite Lipschitz constant"
            )
        a = z.to_numpy(float)
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite retained vector")
        # Sorted adjacency is deterministic given Z and a random tie-breaking order.
        order = order[np.lexsort(a[order].T[::-1])]
        i = order[: n // 2 * 2 : 2]
        j = order[1::2]
        weights = np.full(len(i), 2.0 / n)
        if lipschitz:
            # Squaring tiny distances first could erase a sizeable penalty.
            with np.errstate(over="ignore"):
                distance = np.hypot.reduce(a[i] - a[j], axis=1)
                bias = float(weights @ (0.5 * np.minimum(1.0, lipschitz * distance) ** 2))
    else:
        if lipschitz is not None:
            raise ValueError("Supply Lipschitz constant only in continuous mode")
        if design and (
            not isinstance(population_weights, dict)
            or not np.isclose(sum(population_weights.values()), 1, atol=1e-12, rtol=0)
            or not all(np.isfinite(v) and v >= 0 for v in population_weights.values())
        ):
            raise ValueError("Pass exact population stratum probabilities summing to one")
        keys = z.iloc[:, 0] if z.shape[1] == 1 else pd.MultiIndex.from_frame(z)
        ids, levels = pd.factorize(keys)
        order = order[np.argsort(ids[order], kind="stable")]
        count = np.bincount(ids)
        start = count.cumsum() - count
        positions = np.arange(n)
        pos = positions[
            (((positions - start[ids[order]]) % 2) == 0)
            & (positions < start[ids[order]] + count[ids[order]] - 1)
        ]
        i, j = order[pos], order[pos + 1]
        if design:
            if any(k not in population_weights for k in levels):
                raise ValueError("Missing stratum weight")
            weights = np.asarray([population_weights[k] for k in levels], float)[ids[i]] / (
                count[ids[i]] // 2
            )
        else:
            weights = np.full(len(i), 2.0 / n)
    d = g[i] - g[j]
    kernel = (y[i] - y[j]) * d - 0.5 * d**2
    raw = float(weights @ kernel)
    brier_lower = np.nan
    normalized = np.nan
    pair_error = np.nan
    mix_error = np.nan
    if independent_audit:
        # Conditional on Z, independent K in [-3/2,1/2]. Separately bound
        # the empirical mean of Var(eta|Z) in [0,1/4] for the iid design.
        estimate_prior = prior is None and not design
        delta = (1 - confidence_level) / (1 + int(not design) + int(estimate_prior))
        pair_error = _pair_penalty(weights, kernel, raw, delta, bound)
        mix_error = 0.0 if design else 0.25 * np.sqrt(np.log(1 / delta) / (2 * n))
        brier_lower = min(0.25, max(0.0, raw - bias - pair_error - mix_error))
        if prior is not None:
            denom = prior * (1 - prior)
        elif estimate_prior:
            m = y.sum()
            lower = beta.ppf(delta / 2, m, n - m + 1) if m else 0.0
            upper = beta.ppf(1 - delta / 2, m + 1, n - m) if m < n else 1.0
            q = np.clip(0.5, lower, upper)
            denom = q * (1 - q)
        else:
            denom = 0.25
        normalized = min(1.0, brier_lower / denom)
    return pd.DataFrame(
        [
            dict(
                n=n,
                pairs=len(i),
                unmatched=n - 2 * len(i),
                matched_mass=weights.sum(),
                observed=raw,
                matching_penalty=bias,
                pair_penalty=pair_error,
                mixture_penalty=mix_error,
                brier_lower=brier_lower,
                pearson_lower=normalized,
                confidence_level=confidence_level if independent_audit else np.nan,
                mode="certified" if independent_audit else "diagnostic",
                pairing="adjacent" if continuous else "exact",
                design="population_weights" if design else "iid",
                bound=bound,
            )
        ]
    )
