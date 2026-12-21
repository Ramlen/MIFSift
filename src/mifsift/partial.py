"""Signed linear and rank partial correlations for binary classification."""

from __future__ import annotations

import numpy as np
from scipy import stats
from threadpoolctl import threadpool_limits

from .dependence import Projection, _correlation, _unit, numeric_column
from .inference import abs_interval, correlation_test, interval, result, stratified, tail
from .memory_guard import guard
from .resources import memory_budget


def _conditional_tests(d, controls, method, rows, limit):
    """Refit one projection per bootstrap draw, shared by every numeric candidate."""
    valid = [r for r in rows if np.isfinite(r[method])]
    if not valid:
        return
    draws = np.full((len(valid), d.B), np.nan)
    for i, index in enumerate(stratified(d.y, d.seed, d.B)):
        basis = Projection(d.n, controls, d.cats, d.cfg.max_categories, method, limit, index)
        y = basis.residual(_unit(d.y[index].astype(float)))
        if basis.rank + 2 < d.n and y is not None:
            for j, r in enumerate(valid):
                x = basis.transform(numeric_column(d.frame[r["feature"]], index))
                if x is not None:
                    draws[j, i] = _correlation(x, y)
        del basis
    for r, samples in zip(valid, draws):
        samples = samples[np.isfinite(samples)]
        enough = len(samples) >= max(2, (d.B + 1) // 2)
        rho = r[method]
        if method == "partial_pearson":
            # Test the Y coefficient in the linear regression of X on (1, Z, Y).
            df = r["partial_df"]
            t = abs(rho) * np.sqrt(df / (1 - rho**2)) if abs(rho) < 1 else np.inf
            p, label = 2 * stats.t.sf(t, df), "partial_t"
        elif enough:
            p = tail(np.abs(samples - rho), abs(rho))
            label = "partial_rank_centered_bootstrap"
        else:
            p, label = np.nan, "insufficient_resamples"
        bounds = interval(samples, d.level, limits=(-1, 1)) if enough else (np.nan, np.nan)
        r.update(
            result(
                p,
                abs_interval(bounds),
                label,
                "partial_refit_bootstrap_projected" if enough else "insufficient_resamples",
                signed_ci_low=bounds[0],
                signed_ci_high=bounds[1],
                resamples=len(samples),
            )
        )


def partial_scores(d, method):
    """Use every input row. Ordinary correlation filters use strata instead."""
    size = 8 * d.B * len(d.features) if d.infer else 0
    guard("partial correlation", 160 * d.n + size)
    limit = memory_budget() - size
    controls = {c: d.frame[c] for c in d.given}
    rows = []
    with threadpool_limits(limits=d.cfg.threads):
        basis = Projection(d.n, controls, d.cats, d.cfg.max_categories, method, limit)
        df = d.n - basis.rank - 2
        # Midranks of a binary outcome are a positive affine transform of 0/1.
        y = basis.residual(_unit(d.y.astype(float)))
        for name in d.features:
            row = dict(
                feature=name,
                score=np.nan,
                metric="abs_" + method,
                n_scored=d.n,
                conditioning=("rank_projection" if basis.ranked else "linear_projection")
                if controls
                else "marginal",
                partial_rank=basis.rank,
                partial_df=df,
            )
            row[method] = np.nan
            rows.append(row)
            if name in d.cats:
                row.update(unavailable="unordered_category")
                continue
            if controls and df <= 0:
                row.update(unavailable="insufficient_df")
                continue
            if y is None:
                row.update(unavailable="no_residual_target")
                continue
            x = numeric_column(d.frame[name])
            if x.min() == x.max():
                row.update(unavailable="constant")
                continue
            residual = basis.transform(x)
            if residual is None:
                row.update(unavailable="redundant")
                continue
            signed = float(_correlation(residual, y))
            row[method] = signed
            row["score"] = abs(signed)
            if d.infer and not controls:
                row.update(
                    correlation_test(d, x, d.y, None, method.removeprefix("partial_"), signed)
                )
        del basis
        if d.infer and controls:
            _conditional_tests(d, controls, method, rows, limit)
    return rows
