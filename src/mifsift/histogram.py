"""Cross-fitted hierarchical histograms with train-only vocabularies and priors."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .backend import tables
from .data import chunks
from .memory_guard import guard
from .models import (
    _aggregate,
    _contrast,
    _evaluate_predictions,
    base_predictions,
    external_margin,
)
from .paired import model_evidence


def _compact(codes, tr, va, limit):
    """Fit a train vocabulary. Unknown validation contexts stay unknown."""
    counts = np.bincount(codes[tr])
    size = int(np.count_nonzero(counts))
    if size > limit:
        return None
    ids = np.full(int(codes.max()) + 1, -1, dtype=np.int32)
    ids[np.flatnonzero(counts)] = np.arange(size, dtype=np.int32)
    out = np.full(len(codes), -1, dtype=np.int32)
    out[tr], out[va] = ids[codes[tr]], ids[codes[va]]
    return out


def _contexts(d, tr, va, margin):
    cfg = d.cfg
    if margin is not None:
        z = d.cut(margin, fit=tr)
        return _compact(z, tr, va, 256), "fold_external_risk_bins"
    if not d.given:
        if cfg.conditioning == "risk":
            raise ValueError("Risk conditioning needs conditional features or a baseline")
        return np.zeros(d.n, dtype=np.int32), "fold_prior"
    if cfg.conditioning != "risk":
        z = np.zeros(d.n, dtype=np.int32)
        for col in d.given:
            ids = d.codes(col, fit=tr)
            # -1 is absorbing. It cannot collide with any training key.
            guard("oof_bins strata", (int(z.max()) + 2) * 256 * 16)
            keys = np.where(z < 0, 0, (z.astype(np.int64) + 1) * 256 + ids)
            z = _compact(keys, tr, va, cfg.max_strata)
            if z is None:
                break
        if z is not None:
            return z, "fold_joint_bins"
        if cfg.conditioning == "joint":
            raise ValueError("Too many training strata for oof_bins. Use conditioning='risk'")
    if d.k != 2:
        raise ValueError(
            "Risk strata require binary labels. Reduce conditional width or use joint bins"
        )
    pt, pv = base_predictions(d, tr, va, "boost")
    risk = np.full(d.n, np.nan)
    risk[tr], risk[va] = pt[:, 1], pv[:, 1]
    return _compact(d.cut(risk, fit=tr), tr, va, 256), "fold_model_risk_bins"


def _probabilities(tab, codes, z, parent, pv, strength):
    """Back off to the reference for unknown contexts or unseen child levels."""
    counts = tab.sum(axis=2)
    eligible = (z >= 0) & (codes < tab.shape[1])
    rows = np.flatnonzero(eligible)
    groups, levels = z[rows], codes[rows]
    support = counts[groups, levels]
    active = (support > 0) & ((counts > 0).sum(axis=1)[groups] > 1)
    if not active.any():
        return pv, 0
    # Compute once per distinct cell rather than per validation case.
    child = (tab + strength * parent[:, None, :]) / (counts[..., None] + strength)
    out = pv.copy()
    rows = rows[active]
    out[rows] = child[z[rows], codes[rows]]
    return out, len(rows)


def oof_bins(d, device):
    """Difference of out-of-fold metrics, in nats per case for log loss.

    The reference and candidate use the same training contexts. Never use
    validation labels to set cuts, smooth cells, score contexts or fit risks.
    """
    cfg = d.cfg
    margin = external_margin(d)
    scopes = []
    results = defaultdict(list)
    for tr, va in d.folds:
        z, source = _contexts(d, tr, va, margin)
        scopes.append(source)
        a, b = z[tr], z[va]
        groups = int(a.max()) + 1
        levels = max(cfg.bins + 1, cfg.max_categories + 1)
        cells = groups * d.k * levels
        block = min(cfg.feature_batch_size, max(1, 1_048_576 // cells))
        guard("oof_bins", 8 * cells * (block + 4) + d.n * (2 * block + 32 + 24 * d.k))
        train, y = d.y[tr], d.y[va]
        count = np.bincount(a.astype(np.int64) * d.k + train, minlength=groups * d.k).reshape(
            groups, d.k
        )
        prior = count.sum(axis=0) / len(tr)
        parent = (count + cfg.l2 * prior) / (count.sum(axis=1, keepdims=True) + cfg.l2)
        if groups == 1:
            parent[0] = prior
        pv = parent[b]
        pv[b < 0] = prior
        base = _evaluate_predictions(d, va, y, pv)
        for names in chunks(d.features, block):
            codes = [d.codes(name, fit=tr) for name in names]
            tab = tables([x[tr] for x in codes], train, d.k, cfg, device, a)
            for name, x, t in zip(names, codes, tab):
                pred, n_active = _probabilities(t, x[va], b, parent, pv, cfg.l2)
                metric = _evaluate_predictions(d, va, y, pred)
                row = _contrast(d, base, metric)
                row.update(active_fraction=n_active / len(va), strata=groups)
                if d.infer:
                    row["_evidence"] = model_evidence(d, va, [pv], pred, {d.metric})
                results[name].append(row)
    scope = scopes[0] if len(set(scopes)) == 1 else "mixed_fold_bins"
    rows = _aggregate(d, results, device, "oof_bins", d.metric, scope)
    for row in rows:
        row.update(conditioning_by_fold=tuple(scopes), prior_strength=cfg.l2)
    return rows
