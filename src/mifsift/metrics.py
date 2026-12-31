"""Classification metrics with a single sort, including ties at the alert budget."""

from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, rankdata


def _rank_counts(y, score):
    # Only complete tied groups are read, with exact integer counts. The
    # order within ties cannot affect the result.
    order = np.argsort(score)[::-1]
    pred = score[order]
    ends = np.r_[np.flatnonzero(pred[1:] != pred[:-1]), len(y) - 1]
    tp = np.cumsum(y[order], dtype=np.int64)[ends]
    return tp, ends


def ranking(y, score, cfg):
    return _curve(*_rank_counts(y, score), cfg)


def ap_only(y, score):
    """Average precision for tuning, including tied scores, without other curves."""
    hits, ends = _rank_counts(y, score)
    if not hits[-1] or hits[-1] == len(y):
        return np.nan
    return float(np.diff(np.r_[0.0, hits / hits[-1]]) @ (hits / (ends + 1)))


def _curve(tp, ends, cfg):
    """Metrics given cumulative events and zero-based endpoints, highest score first."""
    fp = ends + 1 - tp
    n = ends[-1] + 1
    pos = tp[-1]
    neg = n - pos
    if not pos or not neg:
        return {k: np.nan for k in ("roc_auc", "ap", "pr_auc", "precision_at_k", "recall_at_fpr")}
    recall = np.r_[0.0, tp / pos]
    precision = np.r_[1.0, tp / (ends + 1)]
    fpr = np.r_[0.0, fp / neg]
    dr = np.diff(recall)
    # Break ties at the review budget uniformly in expectation, not by input row order.
    k = max(1, int(np.ceil(cfg.alert_fraction * n)))
    j = np.searchsorted(ends, k - 1)
    before, positives = (0, 0) if not j else (ends[j - 1] + 1, tp[j - 1])
    fraction = (k - before) / (ends[j] + 1 - before)
    return dict(
        roc_auc=float(np.sum(np.diff(fpr) * (recall[:-1] + recall[1:]) / 2)),
        ap=float(dr @ precision[1:]),
        pr_auc=float(dr @ (precision[1:] + precision[:-1]) / 2),
        precision_at_k=float((positives + fraction * (tp[j] - positives)) / k),
        recall_at_fpr=float(recall[np.searchsorted(fpr, cfg.max_fpr, side="right") - 1]),
    )


def evaluate(y, prob, cfg, ranks=True):
    loss = -np.log(np.clip(prob[np.arange(len(y)), y], 1e-15, 1.0)).mean()
    result = dict(logloss=float(loss))
    if prob.shape[1] == 2 and ranks:
        result.update(ranking(y, prob[:, 1], cfg))
    return result


def _center(v, z):
    if z is None:
        return v - np.mean(v)
    counts = np.bincount(z)
    mu = np.bincount(z, weights=v) / counts.clip(min=1)
    return v - mu[z]


def _pearson_values(x):
    """Use affine invariance to avoid overflow and cancellation near a large offset."""
    lo, hi = float(x.min()), float(x.max())
    if lo == hi:
        return np.zeros_like(x)
    size = max(abs(lo), abs(hi))
    if 1e-100 <= size <= 1e100 and hi - lo >= size * 1e-7:
        return x
    mid = lo / 2 + hi / 2
    return (x - mid) / max(hi - mid, mid - lo)


def _correlation(a, b, z):
    a, b = _center(a, z), _center(b, z)
    norm = np.sqrt((a @ a) * (b @ b))
    return float(np.clip((a @ b) / norm, -1.0, 1.0)) if norm > 0 else 0.0


def _kendall(x, y, z):
    if z is None:
        return 0.0 if x.max() == x.min() else float(kendalltau(x, y).statistic)
    w, s = 0, 0.0
    order = np.argsort(z, kind="stable")
    for g in np.split(order, np.cumsum(np.bincount(z))[:-1]):
        if len(g) < 2 or y[g].max() == y[g].min() or x[g].max() == x[g].min():
            continue
        weight = len(g) * (len(g) - 1)
        s += weight * kendalltau(x[g], y[g]).statistic
        w += weight
    return s / w if w else 0.0


def _eta(counts, events):
    """Within-stratum correlation ratios, with final axes (stratum, category)."""
    totals = counts.sum(axis=-1, keepdims=True)
    positives = events.sum(axis=-1, keepdims=True)
    rates = positives / np.maximum(totals, 1)
    diff = events / np.maximum(counts, 1) - rates
    # Compute the between-category variance directly. Subtracting nearly equal
    # sums of squares can give an independent column a positive score.
    explained = (counts * diff**2).sum(axis=(-2, -1))
    variance = (positives * (1.0 - rates)).sum(axis=(-2, -1))
    ratio = np.divide(explained, variance, out=np.zeros_like(explained), where=variance > 0)
    return np.sqrt(np.minimum(1.0, ratio))


def statistics(screen, records, requested):
    """Directional diagnostics. Nominal values have no Pearson/Spearman/Kendall order."""
    d, z = screen.d, screen.z
    if d.k != 2:
        raise ValueError("Correlation and raw ranking statistics require a binary target")
    y = screen.y.astype(float)
    all_stats = "stats" in requested
    for r in records:
        name = r["feature"]
        if name in d.cats:
            # Within-stratum correlation ratio. Keep nominal category order irrelevant.
            x = d.codes(name, rows=screen.rows).astype(np.int32)
            # Risk bins use uint8, so widen before combining stratum and category.
            key = x if z is None else z.astype(np.int32, copy=False) * 256 + x
            size = 256 if z is None else 256 * (int(z.max()) + 1)
            counts = np.bincount(key, minlength=size).reshape(-1, 256)
            events = np.bincount(key, weights=y, minlength=size).reshape(-1, 256)
            r["eta"] = float(_eta(counts, events))
            r.update(pearson=np.nan, spearman=np.nan, kendall=np.nan)
            if all_stats:
                r.update(
                    raw_roc_auc=np.nan,
                    raw_ap=np.nan,
                    raw_pr_auc=np.nan,
                    raw_precision_at_k=np.nan,
                    raw_recall_at_fpr=np.nan,
                )
            continue
        x = d.numerical(name, screen.rows)
        if np.isnan(x).any():
            x = np.where(np.isnan(x), 0.0 if np.isnan(x).all() else np.nanmedian(x), x)
        if all_stats or "pearson" in requested:
            r["pearson"] = _correlation(_pearson_values(x), y, z)
        if all_stats or "spearman" in requested:
            r["spearman"] = _correlation(rankdata(x), y, z)
        if all_stats or "kendall" in requested:
            r["kendall"] = _kendall(x, y, z)
        if all_stats:
            r.update({"raw_" + k: v for k, v in ranking(screen.y, x, d.cfg).items()})
    return records
