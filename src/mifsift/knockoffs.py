"""Gaussian model-X knockoff+ screening with a known covariate law."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .auto import _labelled
from .auto_schema import memory_limit


def _filter(w, fdr):
    """Minimum positive observed magnitude satisfying the knockoff+ ratio."""
    positive = np.sort(w[w > 0])
    negative = np.sort(-w[w < 0])
    levels = np.unique(positive)
    count = len(positive) - np.searchsorted(positive, levels)
    false = len(negative) - np.searchsorted(negative, levels)
    passed = levels[(1 + false) / np.maximum(1, count) <= fdr]
    return float(passed[0]) if len(passed) else np.inf


def _contrast(projection, corr, rng):
    # For ||u||=1 the projection of an iid N(0,1) matrix onto u is a
    # standard Gaussian vector. Draw only that vector, never an n x p copy.
    eig, vec = np.linalg.eigh(corr)
    if eig[0] <= max(1.0, eig[-1]) * 1e-12:
        raise ValueError("covariance must be positive definite and well conditioned")
    s = min(1.0, 1.99 * eig[0])
    noise = rng.standard_normal(len(eig))
    shadow = vec @ ((vec.T @ projection) * (1 - s / eig) + np.sqrt(s * (2 - s / eig)) * noise)
    return shadow, s


def gaussian_knockoffs(
    data, target, *, mean, covariance, fdr=0.1, random_state=42, batch_size=8192
):
    """Run model-X knockoff+ for independent Gaussian rows and binary outcomes.

    Supply the known population mean and covariance of all predictors in
    input order. The guarantee requires the true law. Fitting moments on
    these data or running after outcome-dependent screening invalidates it.
    The signed statistic contrasts absolute centered response projections.
    Only the projection of the Gaussian copy is simulated.
    """
    frame, y, _ = _labelled(data, target)
    n, p = frame.shape
    if not p or not n or frame.columns.has_duplicates:
        raise ValueError("Expected distinct nonempty predictor columns and rows")
    if any(not pd.api.types.is_numeric_dtype(t) or t.kind in "bc" for t in frame.dtypes):
        raise ValueError("Predictors must be real numeric columns")
    if (
        not isinstance(batch_size, (int, np.integer))
        or isinstance(batch_size, (bool, np.bool_))
        or batch_size < 1
    ):
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(fdr, (int, float, np.integer, np.floating)) or not 0 < fdr < 1:
        raise ValueError("fdr must be between 0 and 1")
    if pd.isna(y).any() or len(pd.unique(y)) != 2:
        raise ValueError("A binary target without missing values is required")
    if isinstance(mean, pd.Series) and not mean.index.equals(frame.columns):
        raise ValueError("mean index must match predictor order")
    if isinstance(covariance, pd.DataFrame) and not (
        covariance.columns.equals(frame.columns) and covariance.index.equals(frame.columns)
    ):
        raise ValueError("covariance axes must match predictor order")
    budget = memory_limit()
    if 128 * p * p + 32 * n + 64 * p > budget:
        raise MemoryError("Gaussian knockoffs require quadratic storage in predictor count")
    if np.iscomplexobj(mean) or np.iscomplexobj(covariance):
        raise ValueError("mean and covariance must be real")
    mu = np.asarray(mean, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    if mu.shape != (p,) or not np.isfinite(mu).all():
        raise ValueError("mean must have one finite entry per predictor")
    if cov.shape != (p, p) or not np.isfinite(cov).all() or np.any(cov.diagonal() <= 0):
        raise ValueError("Expected a finite positive definite covariance matrix")
    sd = np.sqrt(cov.diagonal())
    corr = cov / sd[:, None] / sd[None, :]
    if not np.isfinite(corr).all() or not np.allclose(corr, corr.T, rtol=1e-10, atol=1e-12):
        raise ValueError("covariance must be symmetric")
    u = pd.factorize(y, sort=False)[0].astype(float)
    u -= u.mean()
    u /= np.linalg.norm(u)
    original = np.zeros(p)
    step = min(batch_size, max(1, (budget - 128 * p * p - 32 * n) // (64 * p)))
    for start in range(0, n, step):
        stop = min(n, start + step)
        x = frame.iloc[start:stop].to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(x).all():
            raise ValueError("Gaussian predictors must be finite and complete")
        original += ((x - mu) / sd).T @ u[start:stop]
    if not np.isfinite(original).all():
        raise ValueError("Predictor scale exceeds numeric range")
    shadow, s = _contrast(original, corr, np.random.default_rng(random_state))
    w = np.abs(original) - np.abs(shadow)
    threshold = _filter(w, fdr)
    report = pd.DataFrame(
        dict(
            feature=list(frame),
            original=np.abs(original),
            knockoff=np.abs(shadow),
            statistic=w,
            selected=w >= threshold,
        )
    )
    report = report.sort_values("statistic", ascending=False, kind="stable", ignore_index=True)
    report["rank"] = np.arange(1, p + 1)
    report.attrs.update(
        method="gaussian_knockoffs",
        threshold=threshold,
        fdr=float(fdr),
        s=float(s),
        n_rows=n,
        assumption="independent_rows_known_gaussian_law",
    )
    return report
