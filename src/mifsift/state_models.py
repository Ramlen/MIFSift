"""Small fitted discrete sequence models and shapelet distances. No labels at replay."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.special import entr

from .sequence_features import aggregate_window


@dataclass(frozen=True)
class Alphabet:
    levels: tuple | None
    edges: np.ndarray | None
    size: int

    def encode(self, values):
        if self.edges is not None:
            return np.where(
                np.isfinite(values), np.searchsorted(self.edges, values, side="right") + 1, 0
            )
        keys = pd.Index(self.levels, dtype=object)
        return np.where(pd.isna(values), 0, keys.get_indexer(values) + 2)


def alphabet(sample, categorical, limit):
    """Zero for missing. One for unseen categories, or the lowest numeric bin."""
    if categorical:
        codes, names = pd.factorize(sample, sort=False)
        counts = np.bincount(codes[codes >= 0])
        levels = tuple(names[np.argsort(-counts, kind="stable")[: limit - 2]])
        return Alphabet(levels, None, len(levels) + 2)
    finite = sample[np.isfinite(sample)]
    # Select observed order statistics, avoiding interpolation of extreme floats.
    width = min(limit - 1, 8)
    if finite.size:
        unique = np.unique(finite)
        if len(unique) <= width:
            edges = unique[1:].copy()
        else:
            positions = np.arange(1, width) * len(finite) // width
            edges = np.unique(np.sort(finite)[positions])
            edges = edges[edges > unique[0]]
    else:
        edges = np.empty(0)
    return Alphabet(None, edges, len(edges) + 2)


def samples(history, rows, limit, rng):
    """Pack up to limit distinct historical positions into independent runs <=64.

    The windows ending at different training rows of one entity overlap. Fit
    once per observed event, never on duplicated expansions of these windows.
    """
    offsets = history.offsets
    ends = np.zeros(len(history.values) + 1, dtype=np.intp)
    np.maximum.at(ends, history.starts[rows], history.ends[rows])
    sizes = np.maximum(ends[offsets[:-1]] - offsets[:-1], 0)
    # Empty array histories share an offset with the next nonempty array.
    sizes = np.minimum(sizes, np.diff(offsets))
    chunks = (sizes + 63) // 64
    if not chunks.any():
        return ()
    end = np.repeat(offsets[:-1] + sizes, chunks)
    first = np.repeat(offsets[:-1], chunks)
    first += 64 * (np.arange(len(first)) - np.repeat(np.cumsum(chunks) - chunks, chunks))
    lengths = np.minimum(64, end - first)
    if lengths.sum() > limit:
        order = rng.permutation(len(first))[:limit]
        first, lengths = first[order], lengths[order]
        stop = np.searchsorted(np.cumsum(lengths), limit) + 1
        first, lengths = first[:stop], lengths[:stop].copy()
        lengths[-1] -= lengths.sum() - limit
    order = np.argsort(-lengths, kind="stable")
    first, lengths = first[order], lengths[order]
    return tuple(first[: np.count_nonzero(lengths > i)] + i for i in range(lengths[0]))


def _normalize(a):
    return a / a.sum(axis=-1, keepdims=True)


def fit_markov(runs, m):
    counts = np.full((m, m), 0.5)
    for prev, curr in zip(runs, runs[1:]):
        np.add.at(counts, (prev[: len(curr)], curr), 1)
    return _normalize(counts)


def markov_features(codes, transition, lo, hi):
    """A row's first event does not inherit a transition from outside its window."""
    n = hi - lo
    out = {}
    for key in ("last_surprisal", "mean_surprisal", "next_entropy", "switch_rate"):
        out[key] = np.full(len(lo), np.nan)
    ok = n > 0
    out["next_entropy"][ok] = entr(transition).sum(axis=1)[codes[hi[ok] - 1]]
    ok = n >= 2
    if ok.any():
        left, right = lo[ok], hi[ok] - 1
        loss = -np.log(transition[codes[:-1], codes[1:]])
        out["last_surprisal"][ok] = loss[right - 1]
        # Row-local summation avoids rounding noise from unrelated entities.
        widths = right - left
        total = np.zeros(len(left))
        for step in range(widths.max()):
            active = widths > step
            total[active] += loss[left[active] + step]
        out["mean_surprisal"][ok] = total / widths
        changes = np.r_[0, np.cumsum(codes[:-1] != codes[1:])]
        out["switch_rate"][ok] = (changes[right] - changes[left]) / widths
    return out


@dataclass(frozen=True)
class Hidden:
    initial: np.ndarray
    transition: np.ndarray
    emission: np.ndarray
    log_likelihood: tuple


def fit_hidden(runs, m, k, iterations, rng):
    """Baum-Welch with scaled forward messages and a posterior backward pass."""
    pi = np.full(k, 1.0 / k)
    transition = _normalize(np.ones((k, k)) + 3 * np.eye(k))
    emission = _normalize(rng.gamma(1.0, 1.0, (k, m)) + 0.1)
    trace = []
    for _ in range(iterations):
        alpha = []
        ll = 0.0
        for obs in runs:
            pred = pi if not alpha else alpha[-1][: len(obs)] @ transition
            weights = pred * emission[:, obs].T
            scale = weights.sum(axis=1, keepdims=True)
            ll += np.log(scale).sum()
            alpha.append(weights / scale)
        trace.append(float(ll))
        # gamma_t(i) = alpha_t(i) sum_j A_ij gamma_{t+1}(j) / pred_{t+1}(j)
        # The ragged tail not present at t+1 has its terminal posterior alpha.
        transitions = np.full_like(transition, 0.01)
        emissions = np.full_like(emission, 0.01)
        gamma = None
        for filtered, obs in zip(reversed(alpha), reversed(runs)):
            posterior = filtered.copy()
            if gamma is not None:
                prefix = filtered[: len(gamma)]
                ratio = gamma / (prefix @ transition)
                transitions += transition * (prefix.T @ ratio)
                posterior[: len(gamma)] *= ratio @ transition.T
            gamma = _normalize(posterior)
            for j in range(k):
                emissions[j] += np.bincount(obs, weights=gamma[:, j], minlength=m)
        pi = _normalize(gamma.sum(axis=0) + 0.01)
        transition, emission = _normalize(transitions), _normalize(emissions)
    return Hidden(pi, transition, emission, tuple(trace))


def hidden_features(codes, model, lo, hi):
    """Forward filtering only. Restart at each left boundary, never smooth across it."""
    pi, a, b = model.initial, model.transition, model.emission
    result = {f"state_{j}": np.full(len(hi), np.nan) for j in range(len(pi))}
    for key in ("last_surprisal", "mean_surprisal", "state_entropy"):
        result[key] = np.full(len(hi), np.nan)
    for start in range(0, len(lo), 16384):
        n = hi[start : start + 16384] - lo[start : start + 16384]
        idx = np.flatnonzero(n)
        if not len(idx):
            continue
        idx = idx[np.argsort(-n[idx], kind="stable")]
        n, idx = n[idx], idx + start
        total = np.zeros(len(n))
        cursors = lo[idx]
        posterior = None
        for step in range(n[0]):
            size = np.count_nonzero(n > step)
            pred = pi if step == 0 else posterior[:size] @ a
            posterior = pred * b[:, codes[cursors[:size] + step]].T
            prob = posterior.sum(axis=1)
            posterior /= prob[:, None]
            loss = -np.log(prob)
            total[:size] += loss
            finished = np.count_nonzero(n[:size] > step + 1)
            if finished < size:
                rows = idx[finished:size]
                p = posterior[finished:]
                for j in range(len(pi)):
                    result[f"state_{j}"][rows] = p[:, j]
                result["last_surprisal"][rows] = loss[finished:]
                result["mean_surprisal"][rows] = total[finished:size] / (step + 1)
                result["state_entropy"][rows] = entr(p).sum(axis=1)
    return result


def _standardize(x):
    """Row z-scores. Constant or missing segments are ineligible."""
    scale = np.max(np.abs(x), axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = x / scale
        z -= z.mean(axis=1, keepdims=True)
        spread = np.sqrt(np.mean(z * z, axis=1, keepdims=True))
        return np.where(np.ptp(x / scale, axis=1, keepdims=True) > 0, z / spread, np.nan)


def shapelets(history, lo, hi, rows, y, lengths, limit, rng):
    """Draw recent and displaced candidates from both classes of training histories."""
    bank = []
    for width in lengths:
        for label in (1, 0):
            anchors = rows[(y == label) & (hi[rows] - lo[rows] >= width)]
            if not len(anchors):
                continue
            count = min(4096, max(16, 4 * limit))
            chosen = rng.choice(anchors, size=count, replace=True)
            room = hi[chosen] - lo[chosen] - width
            shifts = rng.integers(0, room + 1)
            shifts[::2] = 0
            ends = hi[chosen] - shifts
            segments = history.values[ends[:, None] - np.arange(width, 0, -1)]
            bank.append(_standardize(segments))
    seen = set()
    if not bank:
        return
    for i in range(len(bank[0])):
        for block in bank:
            candidate = block[i]
            if not np.isfinite(candidate).all():
                continue
            key = tuple(np.round(candidate, 10))
            if key not in seen:
                seen.add(key)
                yield candidate.copy()
                if len(seen) >= limit:
                    return


def shapelet_distance(history, lo, hi, template):
    """Minimum z-normalized RMS distance. Compute each past segment once."""
    width = len(template)
    distances = np.full(len(history.values), np.nan)
    if len(distances) >= width:
        segments = np.lib.stride_tricks.sliding_window_view(history.values, width)
        for start in range(0, len(segments), 16384):
            delta = _standardize(segments[start : start + 16384]) - template
            distances[start + width - 1 : start + width - 1 + len(delta)] = np.sqrt(
                np.mean(delta * delta, axis=1)
            )
    view = replace(history, values=distances, starts=np.minimum(lo + width - 1, hi), ends=hi)
    return next(aggregate_window(view, None, ["min"]))[1]
