"""Inference on frozen held-out predictions, retaining equal weights for folds."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

from .inference import interval, result, stratified, tail
from .metrics import ranking


@dataclass
class Fold:
    # Each entry in pieces is a contribution to the variance of a mean and its df.
    pieces: tuple = ()
    draws: np.ndarray | None = None


def prepare(d):
    """Use synchronized cluster draws for grouped or repeatedly validated cases."""
    all_va = np.concatenate([va for _, va in d.folds])
    units = d.groups
    if units is None and np.bincount(all_va, minlength=d.n).max() <= 1:
        d.resample_units = None
        return
    if units is None:
        units = np.arange(d.n)
    chosen = np.bincount(units[all_va], minlength=int(units.max()) + 1) > 0
    d.resample_units = (np.cumsum(chosen) - 1)[units]
    d.n_units = int(chosen.sum())


def _replicates(d, va):
    if d.resample_units is None:
        yield from stratified(d.y[va], d.seed + int(va[0]), d.B)
    else:
        if d.n_units < 2:
            # One observed cluster provides no estimate of between-cluster variation.
            return
        rng = np.random.default_rng(d.seed)
        ids = d.resample_units[va]
        for _ in range(d.B):
            frequency = np.bincount(rng.integers(d.n_units, size=d.n_units), minlength=d.n_units)
            yield np.repeat(np.arange(len(va)), frequency[ids])


def _placement(y, p):
    a, b = p[y == 1], p[y == 0]

    def mid(values, ref):
        ref = np.sort(ref)
        return (
            np.searchsorted(ref, values, side="left") + np.searchsorted(ref, values, side="right")
        ) / (2.0 * len(ref))

    return mid(a, b), 1.0 - mid(b, a)


def _piece(values):
    return float(np.var(values, ddof=1) / len(values)), len(values) - 1


def model_evidence(d, va, before, after, metrics):
    """Compare the same held-out rows. Average permutation metrics, never predictions."""
    y = d.y[va]
    ungrouped = d.resample_units is None
    tests = {}
    labels = np.arange(len(y)), y
    if "logloss" in metrics:
        diffs = np.log(after[labels].clip(1e-15, 1.0))
        for p in before:
            diffs -= np.log(p[labels].clip(1e-15, 1.0)) / len(before)
        if ungrouped:
            tests["logloss"] = Fold((_piece(diffs),))
    if "roc_auc" in metrics and ungrouped and np.bincount(y).min() >= 10:
        u, v = _placement(y, after[:, 1])
        for p in before:
            a, b = _placement(y, p[:, 1])
            u -= a / len(before)
            v -= b / len(before)
        pieces = (_piece(u), _piece(v))
        if sum(v for v, _ in pieces) > 1e-22:
            tests["roc_auc"] = Fold(pieces)
    # All folds of a given metric must use the same test. A small or degenerate
    # fold gets a fallback distribution for itself, combined below if necessary.
    boot = sorted(set(metrics) - set(tests))
    if not boot:
        return tests
    for key in boot:
        tests[key] = Fold(draws=np.full(d.B, np.nan))
    rank_keys = [k for k in boot if k not in ("logloss", "custom")]
    custom = "custom" in boot
    for i, idx in enumerate(_replicates(d, va)):
        if not len(idx):
            continue
        if "logloss" in boot:
            tests["logloss"].draws[i] = diffs[idx].mean()
        if not (rank_keys or custom):
            continue
        # A cluster sample can omit a class. A user scorer may require all
        # classes, even when it could return a finite number on this draw.
        n_classes = np.count_nonzero(np.bincount(y[idx]))
        if custom and n_classes == d.k:
            rows = va[idx]
            actual = d.objective.score(d, rows, after[idx])
            reference = np.mean([d.objective.score(d, rows, p[idx]) for p in before])
            tests["custom"].draws[i] = d.objective.delta(reference, actual)
        if rank_keys and n_classes == 2:
            new = ranking(y[idx], after[idx, 1], d.cfg)
            ref = [ranking(y[idx], p[idx, 1], d.cfg) for p in before]
            for k in rank_keys:
                tests[k].draws[i] = new[k] - np.mean([r[k] for r in ref])
    return tests


def neural_evidence(d, va, full, base):
    """Recompute joint term, product term, and target entropy on paired validation draws."""
    y = d.y[va]
    draws = np.full(d.B, np.nan)

    def statistic(logits, idx, yi, pi):
        if logits is None:
            return 0.0
        a = logits[idx]
        joint = a[np.arange(len(idx)), yi].mean()
        moment = np.exp(a).mean(axis=0) @ pi
        return joint - (moment / math.e if d.cfg.mine_loss == "nwj" else np.log(moment))

    for j, idx in enumerate(_replicates(d, va)):
        if not len(idx):
            continue
        yi = y[idx]
        pi = np.bincount(yi, minlength=d.k) / len(yi)
        nonzero = pi[pi > 0]
        if len(nonzero) < 2:
            continue
        hy = -nonzero @ np.log(nonzero)
        draws[j] = (statistic(full, idx, yi, pi) - statistic(base, idx, yi, pi)) / hy
    return Fold(draws=draws)


def combine(d, folds, observed, metric):
    """Approximate sampling uncertainty conditional on fitted predictors and splits."""
    score = float(np.mean(observed))
    scope = "fixed_validation_predictions"
    if all(f.draws is None for f in folds):
        pieces = [p for f in folds for p in f.pieces]
        variance = sum(v for v, _ in pieces)
        se = np.sqrt(variance) / len(folds)
        if se < 1e-14:
            if abs(score) < 1e-12:
                return result(
                    1.0, (0.0, 0.0), "no_difference", "no_difference", inference_scope=scope
                )
            # Conservative bounded-difference fallback for constant log-loss differences.
            scale = 2 * np.log(1e15) ** 2 * sum(1 / (df + 1) for _, df in pieces) / len(folds) ** 2
            radius = np.sqrt(scale * np.log(2 / (1 - d.level)))
            p = np.exp(-(max(score, 0.0) ** 2) / scale)
            return result(
                p,
                (score - radius, score + radius),
                "bounded_difference",
                "bounded_difference",
                inference_scope=scope,
            )
        if metric == "logloss":
            degrees = variance**2 / sum(v**2 / df for v, df in pieces)
            ref = stats.t(degrees)
            method = "paired_t" if len(folds) == 1 else "paired_welch_folds"
        else:
            ref = stats.norm
            method = "paired_delong"
        half = se * ref.ppf((1 + d.level) / 2)
        ci = np.asarray([score - half, score + half])
        if metric == "roc_auc":
            ci = ci.clip(-1.0, 1.0)
        return result(ref.sf(score / se), ci, method, method, inference_scope=scope, std_error=se)
    # In a mixture of small and large ROC folds, combine bootstrap draws with
    # normal draws from the analytic DeLong approximation of regular folds.
    mixed = any(f.draws is None for f in folds)
    rng = np.random.default_rng(d.seed + 2)
    draws = []
    for f, theta in zip(folds, observed):
        if f.draws is not None:
            draws.append(f.draws)
        else:
            draws.append(rng.normal(theta, np.sqrt(sum(v for v, _ in f.pieces)), d.B))
    values = np.mean(draws, axis=0)
    values = values[np.isfinite(values)]
    if len(values) < max(2, d.B // 2):
        return result(
            np.nan,
            (np.nan, np.nan),
            "insufficient_resamples",
            "unavailable",
            resamples=len(values),
            inference_scope=scope,
        )
    label = "paired_cluster" if d.resample_units is not None else "paired_stratified"
    if mixed:
        label = "paired_delong_hybrid"
    p = tail(values - score, score)
    if np.all(np.abs(values) < 1e-12) and abs(score) < 1e-12:
        p = 1.0
    limits = (-np.inf, np.inf) if metric in ("logloss", "neural", "custom") else (-1.0, 1.0)
    return result(
        p,
        interval(values, d.level, center=score, limits=limits),
        label + "_centered_bootstrap",
        label + "_basic_bootstrap",
        inference_scope=scope,
        resamples=len(values),
    )
