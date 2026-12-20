"""Pairwise interaction information on the same discretization as the MI filters."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import ceil

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

from .inference import result, tail
from .information import expected, info
from .normalization import denominator, divide, metric_name, report_fields


@dataclass
class _Column:
    name: object
    codes: np.ndarray
    levels: int
    mi: float = 0.0
    null: float = 0.0


def _check_memory(d, cached, cells):
    """Bound code cache, one live contingency and scratch space for one reduction."""
    # Reserve space for counts, sums, xlogy temporaries, compact copies and
    # inference work arrays. Row buffers and draws are processed in chunks.
    available = d.cfg.pair_memory_mb * 2**20 - cached - (64 * d.B if d.infer else 0)
    if available < cells * 128 + 16:
        raise ValueError(
            "pair_mi exceeds pair_memory_mb. Reduce candidates, bins, max_categories "
            "or max_strata, or increase the memory budget"
        )
    return available


def _table(screen, cached, a, b=None):
    """Build (Z, A, B, Y) counts without constructing an n-row pair matrix."""
    d = screen.d
    nz = 1 if screen.z is None else int(screen.z.max()) + 1
    width = b.levels if b is not None else 1
    shape = nz, a.levels, width, d.k
    cells = nz * a.levels * width * d.k
    available = _check_memory(d, cached, cells)
    chunk = min(d.cfg.row_batch_size, (available - 64 * cells) // 16)
    counts = np.zeros(cells, np.int64)
    for start in range(0, len(screen.y), chunk):
        sl = slice(start, start + chunk)
        if screen.z is None:
            key = a.codes[sl].astype(np.int64)
        else:
            key = screen.z[sl].astype(np.int64)
            key *= a.levels
            key += a.codes[sl]
        if b is not None:
            key *= width
            key += b.codes[sl]
        key *= d.k
        key += screen.y[sl]
        counts += np.bincount(key, minlength=cells)
    return counts.reshape(shape)


def _columns(screen, rows):
    """Keep the first representative of each observed partition, even if relabeled."""
    d = screen.d
    n = len(screen.y)
    probe = np.linspace(0, n - 1, min(n, 64), dtype=np.intp)
    active, signatures = [], {}
    hy = None
    for name in d.features:
        if d.profile(name)["constant"]:
            continue
        _check_memory(d, n * (len(active) + 2), 1)
        raw = d.codes(name, rows=screen.rows)
        levels = pd.unique(raw)
        if len(levels) == 1:
            rows[name]["redundant"] = True
            continue
        mapping = np.zeros(256, np.uint8)
        mapping[levels] = np.arange(len(levels), dtype=np.uint8)
        col = _Column(name, mapping[raw], len(levels))
        del raw
        signature = (col.levels, col.codes[probe].tobytes())
        bucket = signatures.setdefault(signature, [])
        duplicate = next((v for v in bucket if np.array_equal(v.codes, col.codes)), None)
        if duplicate is not None:
            rows[name].update(redundant=True, pair_duplicate_of=duplicate.name)
            continue
        tab = _table(screen, n * (len(active) + 1), col)[:, :, 0, :]
        mi, hx, entropy = info(tab[None])
        hy = float(entropy[0])
        if hx[0] <= 1e-13:
            rows[name]["redundant"] = True
            continue
        if len(active) * (len(active) + 1) // 2 > d.cfg.pair_max_pairs:
            raise ValueError(
                "pair_mi exceeds pair_max_pairs after removing constants and duplicates. "
                "Narrow the candidate list or raise the explicit pair limit"
            )
        col.mi = float(mi[0])
        col.null = float(expected(tab[None])[0]) if d.cfg.bias_correction else 0.0
        bucket.append(col)
        active.append(col)
    if hy is None:
        # Even an all-constant shortlist must report H(Y|Z) faithfully.
        dummy = _Column(None, np.broadcast_to(np.uint8(0), (n,)), 1)
        tab = _table(screen, 0, dummy)[:, :, 0, :]
        hy = float(info(tab[None])[2][0])
    return active, hy


def _stat(values):
    return xlogy(values, values).sum(axis=(-2, -1))


def _blocks(tables):
    """Drop margins with no observations and skip deterministic blocks."""
    for tab in tables:
        r, c = tab.sum(axis=1), tab.sum(axis=0)
        if np.count_nonzero(r) < 2 or np.count_nonzero(c) < 2:
            continue
        r, c = r[r > 0], c[c > 0]
        total = r.sum()
        constant = xlogy(total, total) - xlogy(r, r).sum() - xlogy(c, c).sum()
        yield tab, r, c, constant


def _conditional(tables, rng, draws, batch):
    """Test Y independent of one endpoint within each (Z, other endpoint) stratum."""
    regular, df, observed = True, 0, 0.0
    for tab, r, c, constant in _blocks(tables):
        df += (len(r) - 1) * (len(c) - 1)
        regular &= float(r.min()) * c.min() >= 5 * r.sum()
        observed += _stat(tab) + constant
    if not df or observed <= 1e-12:
        return 1.0, "degenerate"
    if regular:
        return float(stats.chi2.sf(2 * observed, df)), "g"
    # Sampling fixed-margin tables has the same law as shuffling labels within
    # each block, with work proportional to table sizes instead of row count.
    null = np.zeros(draws)
    for _, r, c, constant in _blocks(tables):
        for i in range(0, draws, batch):
            count = min(batch, draws - i)
            sampled = stats.random_table.rvs(r, c, size=count, random_state=rng)
            null[i : i + count] += _stat(sampled) + constant
    return float(tail(null, observed)), "fixed_margins"


def _draw_gains(tab, rng, size):
    """Bootstrap within (Z, Y), retaining the observed class and stratum totals."""
    nz, na, nb, k = tab.shape
    cells = tab.reshape(nz, na * nb, k)
    samples = np.zeros((size, *cells.shape), np.int64)
    for z, cell in enumerate(cells):
        for label, hist in enumerate(cell.T):
            support = np.flatnonzero(hist)
            if len(support):
                counts = hist[support]
                total = counts.sum()
                samples[:, z, support, label] = rng.multinomial(total, counts / total, size)
    joint, entropy, _ = info(samples)
    both = samples.reshape(size, *tab.shape)
    gains = joint - info(both.sum(axis=3))[0] - info(both.sum(axis=2))[0]
    return gains, entropy


def _inference(d, tab, cached, gain, correction, hy, scale, rng):
    # The family is fixed *before* any data-dependent exclusions. Calculations
    # are needed only for winners because a union bound protects any choice.
    family = len(d.features) - 1
    available = _check_memory(d, cached, tab.size)
    batch = min(d.B, 512, (available - 64 * tab.size) // (64 * tab.size))
    pa, ma = _conditional(tab.swapaxes(1, 2).reshape(-1, tab.shape[1], d.k), rng, d.B, batch)
    pb, mb = _conditional(tab.reshape(-1, tab.shape[2], d.k), rng, d.B, batch)
    # Intersection-union test. A pair is useful in both directions only if
    # both one-sided tests reject. This does not test a parametric interaction.
    pair_p = max(pa, pb)
    p = min(1.0, family * pair_p)
    p_method = "pair_iut_" + "_".join(sorted({ma, mb})) + "_bonferroni"
    # Simultaneous per-candidate limits over all possible partners. Project
    # *after* centering the signed gain. The observed bias offset is held fixed.
    mode = d.cfg.mi_normalization
    upper = hy if mode == "none" else 1.0
    order = ceil((d.B + 1) * (1 - (1 - d.level) / family))
    if order > d.B:
        bounds, method = (0.0, upper), "insufficient_partner_resolution"
    else:
        center = divide(gain - correction, scale)
        errors = np.empty(d.B)
        for start in range(0, d.B, batch):
            width = min(batch, d.B - start)
            gains, hx = _draw_gains(tab, rng, width)
            signed = divide(gains - correction, denominator(mode, hx, hy))
            errors[start : start + width] = np.abs(signed - center)
        radius = np.partition(errors, order - 1)[order - 1]
        bounds = np.clip(center + np.array([-radius, radius]), 0, upper)
        method = "pair_stratified_bootstrap_bonferroni"
    return result(
        p,
        bounds,
        p_method,
        method,
        pair_p_raw=pair_p,
        partner_correction=family,
        inference_scope="selected_pair_fixed_bins",
    )


def _excess(gain, null):
    # A negative expected excess must never create a positive interaction.
    value = gain - max(0.0, null)
    return value if value > 1e-13 else 0.0


def interactions(screen):
    """Rank by the best positive excess joint information over individual signals."""
    d = screen.d
    mode = d.cfg.mi_normalization
    details = mode != "target" or d.cfg.mi_report_all
    rows = {
        name: dict(
            feature=name,
            score=0.0,
            metric=metric_name(d.cfg, pair=True),
            conditioning=screen.scope,
            n_scored=len(screen.y),
            device="cpu",
            strata=1 if screen.z is None else int(screen.z.max()) + 1,
            pair_partner=None,
            pair_duplicate_of=None,
            pair_mi=0.0,
            pair_gain=0.0,
            pair_expected_gain=0.0,
            partners_tested=0,
            redundant=False,
        )
        for name in d.features
    }
    active, hy = _columns(screen, rows)
    for row in rows.values():
        row["target_entropy"] = hy
        if details:
            row["pair_entropy"] = np.nan
    cached = len(active) * len(screen.y)
    best = {}
    if hy > 1e-13:
        for i, j in combinations(range(len(active)), 2):
            a, b = active[i], active[j]
            table = _table(screen, cached, a, b)
            joint = table.reshape(1, table.shape[0], -1, d.k)
            joint_mi, entropy, _ = info(joint)
            mi, hx = float(joint_mi[0]), float(entropy[0])
            gain = mi - a.mi - b.mi
            null = float(expected(joint)[0]) - a.null - b.null if d.cfg.bias_correction else 0.0
            score = divide(_excess(gain, null), denominator(mode, hx, hy))
            for col, partner in ((a, b), (b, a)):
                row = rows[col.name]
                row["partners_tested"] += 1
                if col.name not in best or score > row["score"]:
                    best[col.name] = (i, j)
                    if details:
                        row["pair_entropy"] = hx
                    row.update(
                        score=score,
                        pair_partner=partner.name,
                        pair_mi=mi,
                        pair_gain=gain,
                        pair_expected_gain=null,
                    )
            del joint, table
    if details:
        # Alternative scales describe the same winning pair, not seven
        # independent searches that may each choose a different partner.
        for row in rows.values():
            value = _excess(row["pair_gain"], row["pair_expected_gain"])
            row.update(report_fields(d.cfg, value, row["pair_entropy"], hy))
    if d.infer:
        rng = np.random.default_rng(d.seed)
        tests = {}
        for name, row in rows.items():
            edge = best.get(name)
            if edge is None:
                row.update(
                    result(
                        1.0,
                        (0.0, 0.0),
                        "degenerate",
                        "degenerate",
                        pair_p_raw=1.0,
                        partner_correction=max(0, len(d.features) - 1),
                        inference_scope="no_pair",
                    )
                )
                continue
            if edge not in tests:
                i, j = edge
                table = _table(screen, cached, active[i], active[j])
                tests[edge] = _inference(
                    d,
                    table,
                    cached,
                    row["pair_gain"],
                    max(0, row["pair_expected_gain"]),
                    hy,
                    row.get("mi_denominator", hy),
                    rng,
                )
                del table
            row.update(tests[edge])
    # Stable score sorting in the shared finalizer preserves edge order for
    # ties. Two equally good disjoint XORs must not contribute one endpoint each.
    return sorted(rows.values(), key=lambda row: best.get(row["feature"], (len(active),)))
