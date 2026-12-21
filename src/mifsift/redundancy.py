"""Two-stage redundancy control. No search decision uses the automatic audit."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .dependence import PARTIAL, Projection, _correlation, numeric_column, scan

_LIGHT = ("pearson", "cramers_v", "eta", "spearman")
_DEFAULT = _LIGHT + ("nmi", "vif")
_ALL = _DEFAULT + ("kendall",)
_LEVELS = {"light": (_LIGHT, 2048), "medium": (_DEFAULT, 4096), "heavy": (_ALL, 8192)}
_COLUMNS = [
    "feature",
    "selected",
    "dropped",
    "reason",
    "cluster",
    "representative",
    "methods",
    "strength",
    "vif",
    "priority",
    "step",
    "before",
    "without",
    "loss",
    "contrast",
    "unseen_share",
    "worst_block_loss",
]


def _groups(names, edges):
    """Sparse connected components. Transitive membership alone never licenses removal."""
    adj = defaultdict(dict)
    for edge in edges:
        a, b = edge["left"], edge["right"]
        adj[a][b] = adj[b][a] = max(adj[a].get(b, 0), edge["strength"])
    groups = {}
    number = 0
    for name in names:
        if name in groups or name not in adj:
            continue
        number += 1
        groups[name] = number
        stack = [name]
        while stack:
            for c in adj[stack.pop()]:
                if c not in groups:
                    groups[c] = number
                    stack.append(c)
    return adj, groups


def _contrast(probe, c, other):
    """Train-only linear residual exposes useful small differences to shallow trees."""
    n = probe.start
    xy = []
    for col in (c, other):
        x = probe.values[col].iloc[: len(probe.y)].to_numpy(dtype=float, na_value=np.nan)
        finite = np.isfinite(x[:n])
        if not finite.any():
            return None
        scale = np.max(np.abs(x[:n][finite]))
        if scale == 0:
            return None
        with np.errstate(over="ignore", invalid="ignore"):
            xy.append(x / scale)
    x, y = xy
    ok = np.isfinite(x[:n]) & np.isfinite(y[:n])
    if ok.sum() < 3:
        return None
    x = x - x[:n][ok].mean()
    y = y - y[:n][ok].mean()
    a, b = x[:n][ok], y[:n][ok]
    den = b @ b
    if not den:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        residual = x - ((a @ b) / den) * y
    if np.max(np.abs(residual[:n][ok])) <= 1e-10 * np.max(np.abs(a)):
        return None
    residual[~np.isfinite(residual)] = np.nan
    return residual


class _Check:
    def __init__(self, probe, *, automatic=False):
        self.probe = probe
        # The tournament caches sets regardless of order. Here the exact order
        # of the surviving columns must match the order replayed by transform.
        self.cache = {}
        self.automatic = automatic
        self.valid = probe.valid and all(
            np.unique(y, return_counts=True)[1].min() >= 2
            for y in (probe.y[: probe.start], probe.y[probe.start :])
        )

    def evaluate(self, names, residual=None):
        if not self.valid:
            return np.nan, np.nan
        key = tuple(names)
        if residual is None and key in self.cache:
            return self.cache[key]
        result = self._score(names, residual)
        if residual is None:
            self.cache[key] = result
        return result

    def _score(self, names, residual):
        return self.probe.evaluate(names, residual, include_blocks=True)

    def loss(self, before, after):
        return before - after

    def unseen(self, name):
        """Coverage by levels observed while learning the dependence."""
        p = self.probe
        x = p.values[name].iloc[: len(p.y)]
        known = x.iloc[p.start :].isin(x.iloc[: p.start].unique())
        return float(np.average(~known.to_numpy(), weights=p.eval_weight))


def _unary_sources(generated):
    """Map known row-local transforms to their original coordinate."""
    roots = {}
    for family, report in (generated or {}).items():
        if not family.startswith("tabular_") or "sources" not in report:
            continue
        for r in report.itertuples():
            if r.operation in {"log", "sqrt", "abs", "square", "inverse"}:
                roots[f"{family}__{r.feature}"] = r.sources[0]
    return roots


def _same_order(probe, roots, left, right):
    """Skip a nonlinearity masquerading as an informative two-column contrast.

    Equal observed ranks alone are insufficient. Two sensor readings can have
    identical order yet encode the target in their difference.
    """
    if roots.get(left, left) != roots.get(right, right):
        return False
    x, y = (
        probe.values[c].iloc[: len(probe.y)].to_numpy(dtype=float, na_value=np.nan)
        for c in (left, right)
    )
    ok = np.isfinite(x)
    if not np.array_equal(ok, np.isfinite(y)) or not ok.any():
        return False
    a, b = rankdata(x[ok]), rankdata(y[ok])
    return np.array_equal(a, b) or np.array_equal(a, len(b) + 1 - b)


def _reduce(
    frame,
    categorical,
    options,
    candidates,
    fixed,
    check,
    strategy,
    priority,
    max_loss,
    *,
    partial=(),
    unary=None,
):
    """Keep higher priority nodes, comparing successive models on the same tuning rows."""
    names = list(frame)
    edges, vif = scan(frame, categorical=categorical, **options) if len(names) > 1 else ([], {})
    edges.extend(partial)
    adj, groups = _groups(names, edges)
    cutoff = options["vif_threshold"]
    live = names.copy()
    affected = [c for c in candidates if c in adj or vif.get(c, 0) >= cutoff]
    scores = priority(affected) if affected else {}
    first = state = check.evaluate(live) if affected else (np.nan, np.nan)
    if strategy == "cluster":
        scores = {c: sum(adj[c].values()) for c in affected}
    if strategy == "model" and check.valid:
        scores = {
            c: check.loss(first[1], check.evaluate([x for x in live if x != c])[1])
            for c in affected
        }
    # Stable tie-breaks prefer fixed columns, then earlier inputs.
    order = {c: i for i, c in enumerate(names)}

    unary = unary or {}

    def key(c):
        return (c in fixed, scores.get(c, 0.0), c not in unary, -order[c])

    methods = defaultdict(list)
    for edge in edges:
        methods[edge["left"], edge["right"]].append(edge["method"])
        methods[edge["right"], edge["left"]].append(edge["method"])
    records = {
        c: dict(
            feature=c,
            reason="below_threshold",
            cluster=groups.get(c),
            vif=vif.get(c, np.nan),
            priority=scores.get(c, np.nan),
            methods=(),
            dropped=False,
        )
        for c in candidates
    }
    current_vif = vif
    locked = set(fixed)
    for step, c in enumerate(sorted(affected, key=key), 1):
        row = records[c]
        others = [x for x in live if x in adj[c] and key(x) > key(c)]
        rep = max(others, key=key, default=None)
        high_vif = current_vif.get(c, 0) >= cutoff
        links = tuple(methods[c, rep]) + (("vif",) if high_vif else ())
        row.update(representative=rep, strength=adj[c].get(rep, np.nan), methods=links)
        if c in locked or (not others and (not high_vif or adj[c])) or len(live) == 1:
            row.update(reason="representative" if adj[c] else "vif_resolved")
            continue
        if not check.valid:
            row.update(reason="insufficient_support")
            continue
        if rep in categorical:
            row["unseen_share"] = check.unseen(rep)
            if row["unseen_share"] > 0.05:
                row.update(reason="unseen_levels")
                continue
        smaller = [x for x in live if x != c]
        result = check.evaluate(smaller)
        loss = check.loss(state[1], result[1])
        row.update(step=step, before=state[1], without=result[1], loss=loss)
        if not np.isfinite(loss) or max(loss, check.loss(first[1], result[1])) > max_loss:
            row.update(reason="quality_loss")
            continue
        if check.automatic and result[0] < state[0]:
            row.update(reason="unstable_score")
            continue
        if check.automatic:
            gaps = state[2] - result[2]
            valid = np.isfinite(gaps)
            if valid.any():
                row["worst_block_loss"] = float(gaps[valid].max())
            # A global improvement can hide dependence on one favourable period.
            # Exact copies can be verified without labels, even on a sparse block.
            if valid.sum() < 2 or not valid[-1]:
                values = check.probe.values
                end = len(check.probe.y)
                if rep is None or not values[c].iloc[:end].equals(values[rep].iloc[:end]):
                    row.update(reason="insufficient_blocks")
                    continue
            if (gaps[valid] > 0).any():
                row.update(reason="block_loss")
                continue
        if rep is not None and c not in categorical and rep not in categorical:
            monotonic = check.automatic and _same_order(check.probe, unary, c, rep)
            row["monotonic"] = monotonic
            residual = None if monotonic else _contrast(check.probe, c, rep)
            if residual is not None:
                contrast = check.evaluate(smaller, residual)[1]
                row.update(contrast=contrast)
                if check.loss(contrast, result[1]) > max_loss:
                    row.update(reason="useful_contrast")
                    continue
        live = smaller
        state = result
        row.update(reason="redundant", dropped=True)
        if rep is not None:
            locked.add(rep)
        if c not in categorical and any(v >= cutoff for v in current_vif.values()):
            _, current_vif = scan(
                frame[live], categorical=categorical, **{**options, "methods": ("vif",)}
            )
    report = pd.DataFrame(list(records.values()), columns=_COLUMNS)
    if check.automatic:
        report["monotonic"] = pd.Series(
            [r.get("monotonic", False) for r in records.values()], dtype=bool
        )
    report["representative"] = pd.Series(
        [r.get("representative") for r in records.values()], dtype=object
    )
    report["dropped"] = report.dropped.astype(bool)
    report["selected"] = ~report.dropped
    report.attrs.update(
        edges=edges,
        strategy=strategy,
        methods=options["methods"],
        discovery_rows=len(frame),
        validation_rows=len(check.probe.y) - check.probe.start,
        threshold=options["threshold"],
        vif_threshold=cutoff,
        initial_value=first[1],
        final_value=state[1],
    )
    return report


def _partial_edges(frame, categorical, options):
    """Condition each numeric pair on all other finalists, never the audit.

    Project out a bounded categorical basis once. The triangular R of each
    numeric design preserves inner products, so all pairwise residual fits
    then operate on matrices no larger than the shortlist width.
    """
    names = [c for c in frame if c not in categorical]
    if len(frame.columns) < 3 or len(names) < 2:
        return [], 0
    budget = options["memory_mb"] << 20
    width = len(names) + 8 * len(categorical)
    n = min(len(frame), 2048, budget // (32 * width + 256))
    if n <= width + 2:
        return [], 0
    rows = np.linspace(0, len(frame) - 1, n, dtype=int)
    controls = {c: frame[c] for c in frame if c in categorical}
    basis = Projection(n, controls, categorical, 8, "partial_pearson", budget, rows)
    result = []
    for method in PARTIAL:
        matrix = np.zeros((n, len(names)))
        for j, c in enumerate(names):
            x = numeric_column(frame[c], rows)
            unit = basis.transform(rankdata(x) if method == "partial_spearman" else x)
            if unit is not None:
                matrix[:, j] = unit
        r = np.linalg.qr(matrix, mode="r")
        for i, j in combinations(range(len(names)), 2):
            rest = np.delete(r, [i, j], axis=1)
            pair = r[:, [i, j]]
            tol = np.finfo(float).eps * n
            if rest.shape[1]:
                pair -= rest @ np.linalg.lstsq(rest, pair, rcond=tol)[0]
            scale = np.linalg.norm(pair, axis=0)
            if np.min(scale) <= tol:
                continue
            corr = float(_correlation(*(pair / scale).T))
            if abs(corr) >= options["threshold"]:
                result.append(
                    dict(
                        left=names[i], right=names[j], method=method, value=corr, strength=abs(corr)
                    )
                )
        del matrix
    return result, n


def _unique(frame, y, categorical, n_classes):
    """Chance-corrected contribution to the joint discrete information."""
    from .api import select
    from .data import Config

    if len(frame.columns) < 2 or len(np.unique(y)) != n_classes or n_classes < 2:
        return {}, None, None
    bins = max(2, min(4, int((len(y) / 8) ** (1 / len(frame.columns)))))
    report = select(
        frame,
        y,
        method="unique_mi",
        categorical=list(categorical),
        config=Config(bins=bins, max_categories=bins),
        device="cpu",
    )
    fraction = float(report.singleton_fraction.iloc[0])
    if fraction > 0.1:
        return {}, bins, fraction
    return dict(zip(report.feature, report.score)), bins, fraction


def _auto_prune(search, names, effort, *, generated=None):
    methods, limit = _LEVELS[effort]
    probe = search.probe
    memory_mb = max(4, search.cfg.pair_memory_mb)
    if effort == "heavy":
        limit = min(limit, (memory_mb << 20) // (1024 + 128 * len(probe.keys) + 32 * len(names)))
    rows = np.linspace(0, probe.start - 1, min(limit, probe.start), dtype=int)
    frame = pd.DataFrame(
        {c: probe.values[c].iloc[rows].reset_index(drop=True) for c in names},
        index=pd.RangeIndex(len(rows)),
        copy=False,
    )
    categorical = {
        c
        for c in names
        if not pd.api.types.is_numeric_dtype(frame[c]) or pd.api.types.is_bool_dtype(frame[c])
    }
    options = dict(
        methods=methods,
        threshold=0.95,
        vif_threshold=10.0,
        memory_mb=memory_mb,
    )
    priority = {
        r["feature"]: r["score"]
        for r in search.records
        if r["method"] == "mi" and np.isfinite(r["score"])
    }
    partial, partial_rows = (
        _partial_edges(frame, categorical, options) if effort != "light" else ([], 0)
    )
    unique, bins, fraction = {}, None, None
    if effort == "heavy":
        unique, bins, fraction = _unique(frame, probe.y[rows], categorical, len(probe.keys))
        for c, contribution in unique.items():
            if np.isfinite(contribution):
                priority[c] = priority.get(c, 0.0) + max(0.0, contribution)
    result = _reduce(
        frame,
        categorical,
        options,
        names,
        set(),
        _Check(probe, automatic=True),
        "relevance",
        lambda cols: {c: priority.get(c, 0) for c in cols},
        0.0,
        partial=partial,
        unary=_unary_sources(generated),
    )
    result["unique_mi"] = result.feature.map(unique).astype(float)
    result.attrs.update(partial_rows=partial_rows, unique_bins=bins, singleton_fraction=fraction)
    if partial_rows:
        result.attrs["methods"] += PARTIAL
    result.attrs["metric"] = "ap" if len(probe.keys) == 2 else "macro_ap"
    return result
