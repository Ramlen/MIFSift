"""Joint Extra Trees impurity scores with one owner per original feature."""

from __future__ import annotations

from copy import copy

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import ExtraTreesClassifier

from .data import sample_rows
from .inference import deviation_interval, result, stratified, tail
from .models import _numeric_input

_DENSE_CELLS = 8_388_608


def _levels(d, name):
    s = d.frame[name]
    pooled = s.nunique(dropna=True) > d.cfg.max_categories
    if pooled:
        # Keep the most frequent levels, other, and a distinct missing bucket.
        codes, levels = pd.factorize(d.codes(name), sort=True)
    else:
        # Match get_dummies' order for observed levels. Append missing only if present.
        codes, levels = pd.factorize(s, sort=True)
    missing = codes < 0
    codes[missing] = len(levels)
    return codes.astype(np.int32), len(levels) + int(missing.any()), pooled


def _matrix(d):
    names = d.features + d.given
    widths = np.ones(len(names), dtype=np.int64)
    pooled = np.zeros(len(names), dtype=bool)
    categorical = {}
    for j, name in enumerate(names):
        if name in d.cats:
            categorical[j], widths[j], pooled[j] = _levels(d, name)
    owners = np.repeat(np.arange(len(names)), widths)
    # A dummy block has one nonzero entry per row. Construct large expansions
    # directly as sparse matrices instead of allocating a dense identity table.
    use_sparse = len(owners) > 2 * len(names) and d.n * len(owners) > _DENSE_CELLS
    indices = np.arange(d.n) if categorical else None
    if use_sparse:
        blocks = []
    else:
        matrix = np.zeros((d.n, len(owners)), dtype=np.float32)
    offset = 0
    for j, name in enumerate(names):
        if j in categorical:
            codes = categorical.pop(j)
            if use_sparse:
                blocks.append(
                    sparse.csc_matrix(
                        (np.ones(d.n, dtype=np.float32), (indices, codes)),
                        shape=(d.n, widths[j]),
                    )
                )
            else:
                matrix[indices, offset + codes] = 1
        else:
            x = d.numerical(name)
            if np.isnan(x).any():
                x = np.where(np.isnan(x), 0.0 if np.isnan(x).all() else np.nanmedian(x), x)
            column = _numeric_input(x, slice(None), False)
            if use_sparse:
                blocks.append(sparse.csc_matrix(column))
            else:
                matrix[:, offset] = column[:, 0]
        offset += widths[j]
    if use_sparse:
        matrix = sparse.hstack(blocks, format="csc")
    return matrix, owners, widths, pooled


def extra_trees(d):
    """Fit jointly with protected inputs. Permutations test the complete global null."""
    idx = sample_rows(d.y, d.cfg.classic_max_rows, np.random.default_rng(d.seed))
    if idx is not None:
        d = copy(d)
        d.frame = d.subset_frame(idx, d.features + d.given)
        d.y = d.y[idx]
        d.n = len(idx)
        d._code_cache = {}
        d._code_budget = 0
    x, owners, widths, pooled = _matrix(d)
    m = len(d.features)

    def estimate(a, y):
        forest = ExtraTreesClassifier(
            n_estimators=64,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=d.seed,
            n_jobs=d.cfg.threads,
        ).fit(a, y)
        return np.bincount(owners, weights=forest.feature_importances_)[:m]

    observed = estimate(x, d.y)
    if d.infer:
        rng = np.random.default_rng(d.seed)
        null = np.empty((d.B, m))
        boot = np.empty_like(null)
        for i, rows in enumerate(stratified(d.y, d.seed, d.B)):
            null[i] = estimate(x, rng.permutation(d.y))
            boot[i] = estimate(x[rows], d.y[rows])

    output = []
    for j, name in enumerate(d.features):
        row = dict(
            feature=name,
            metric="mdi",
            score=float(observed[j]),
            mdi=float(observed[j]),
            conditioning="joint_impurity" if d.given else "joint_candidates",
            n_scored=d.n,
            device="cpu",
            encoded_columns=int(widths[j]),
            pooled_categories=bool(pooled[j]),
        )
        if d.infer:
            bounds = deviation_interval(boot[:, j], observed[j], d.level, (0, 1))
            row.update(
                result(
                    tail(null[:, j], observed[j]),
                    bounds,
                    "global_null_permutation_refit",
                    "stratified_bootstrap_refit",
                    p_scope="global_independence",
                    resamples=d.B,
                )
            )
        output.append(row)
    return output
