"""Audit-only paired loss intervals and bounded profiles for automatic reports."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import rel_entr
from sklearn.metrics import average_precision_score

from .auto_schema import numeric
from .auto_stability import _windows
from .operating import _inputs, _scores


def audit_contributions(y, full, without, *, independent=False, confidence_level=0.95):
    """Simultaneous Hoeffding intervals for paired Brier gains on independent audit units."""
    if not isinstance(independent, (bool, np.bool_)):
        raise ValueError("independent requires a boolean assertion")
    a, p = _inputs(y, full)
    if (
        not isinstance(without, pd.DataFrame)
        or not without.columns.is_unique
        or not len(without.columns)
    ):
        raise ValueError("Supply a DataFrame of frozen leave-one-out probabilities")
    for v in (y, full):
        if isinstance(v, pd.Series) and not v.index.equals(without.index):
            raise ValueError("Holdout rows must have the same order")
    if np.any((p < 0) | (p > 1)) or not 0 < confidence_level < 1:
        raise ValueError("Invalid probabilities or confidence")
    records = []
    radius = np.sqrt(2 * np.log(2 * len(without.columns) / (1 - confidence_level)) / len(a))
    for c in without:
        q = _scores(without[c], len(a))
        if np.any((q < 0) | (q > 1)):
            raise ValueError("Probabilities required")
        d = ((q - a) ** 2 - (p - a) ** 2).mean()
        records.append(
            dict(
                feature=c,
                brier_gain=d,
                low=max(-1.0, d - radius) if independent else np.nan,
                high=min(1.0, d + radius) if independent else np.nan,
                n=len(a),
                confidence_level=confidence_level if independent else np.nan,
            )
        )
    return pd.DataFrame(records)


def _encode(s, fit):
    if numeric(s.iloc[:fit]):
        a = pd.to_numeric(s, errors="coerce").to_numpy(float, na_value=np.nan)
        ok = np.isfinite(a)
        ref = a[:fit][ok[:fit]]
        edges = np.unique(np.quantile(ref, np.arange(1, 8) / 8)) if len(ref) else []
        bins = np.searchsorted(edges, a)
        missing = len(edges) + 1
        bins[~ok] = missing
        names = ["≤ " + format(x, ".5g") for x in edges] + [
            "> " + format(edges[-1], ".5g") if len(edges) else "Числа",
            "Пропуск",
        ]
        return bins, names
    levels = s.iloc[:fit].value_counts()
    seen = levels[levels > 0].nlargest(7).index
    codes = seen.get_indexer(s)
    codes[codes < 0] = len(seen)
    codes[s.isna()] = len(seen) + 1
    return codes, [f"Категория {j + 1}" for j in range(len(seen))] + ["Прочие", "Пропуск"]


def _counts(x, k):
    return np.bincount(x, minlength=k)


def _dist(counts):
    return (counts + 0.5) / (counts.sum() + len(counts) * 0.5)


def profiles(fs, search, clock, release):
    """Use a fixed discovery vocabulary and score for time comparisons. No audit rows."""
    p = search.probe
    bins = []
    history = []
    if (
        fs.review != "off"
        and p.valid
        and len(p.keys) == 2
        and p.train_weight is None
        and len(fs.passport_)
    ):
        windows = list(_windows(p, clock, release))
        if len(windows) == 4 and all(len(w[2]) for w in windows):
            groups = [
                ix[np.linspace(0, len(ix) - 1, min(len(ix), 1024), dtype=int)]
                for _, _, ix in windows
            ]
            rows = np.concatenate(groups)
            fit = len(groups[0]) + len(groups[1])
            y = p.y[rows]
            if len(np.unique(y[:fit])) == 2:
                for name in fs.passport_.feature:
                    s = search.values[name].iloc[rows]
                    codes, levels = _encode(s, fit)
                    k = len(levels)
                    a, b = [_counts(codes[:fit][y[:fit] == i], k) for i in [0, 1]]
                    pos, neg = _dist(b), _dist(a)
                    baseline = _dist(a + b)
                    woe = np.log(pos / neg)
                    risk = (b + 0.5) / (a + b + 1)
                    for j, label in enumerate(levels):
                        bins.append(
                            dict(
                                feature=name,
                                bin=label,
                                negative=a[j],
                                positive=b[j],
                                rate=b[j] / (a[j] + b[j]) if a[j] + b[j] else np.nan,
                                woe=woe[j],
                                iv=(pos[j] - neg[j]) * woe[j],
                            )
                        )
                    start = 0
                    for i, group in enumerate(groups):
                        stop = start + len(group)
                        x, g = codes[start:stop], y[start:stop]
                        start = stop
                        f = _dist(_counts(x, k))
                        psi = np.sum((f - baseline) * np.log(f / baseline))
                        mi = ap = np.nan
                        if g.min() != g.max():
                            table = _counts(x * 2 + g, 2 * k).reshape(-1, 2) / len(x)
                            mi = rel_entr(table, table.sum(1)[:, None] * table.sum(0)).sum()
                            ap = average_precision_score(g, risk[x])
                        history.append(
                            dict(
                                feature=name,
                                block=i + 1,
                                rows=len(x),
                                prevalence=g.mean(),
                                mi=mi,
                                ap=ap,
                                psi=psi,
                            )
                        )
    fs.profile_bins_ = pd.DataFrame(
        bins, columns=["feature", "bin", "negative", "positive", "rate", "woe", "iv"]
    )
    fs.profile_periods_ = pd.DataFrame(
        history, columns=["feature", "block", "rows", "prevalence", "mi", "ap", "psi"]
    )
    fs.passport_["iv"] = fs.passport_.feature.map(fs.profile_bins_.groupby("feature").iv.sum())


def transform_cost(operators, X, *, repeats=7):
    """Measure separate, frozen synchronous transform calls on a representative batch."""
    from time import perf_counter_ns

    if (
        not isinstance(operators, dict)
        or not operators
        or not len(X)
        or type(repeats) is not int
        or repeats < 2
    ):
        raise ValueError("Supply named fitted transformers, nonempty X and at least two repeats")
    rows = []
    for name, op in operators.items():
        out = op.transform(X)
        if len(out.shape) != 2 or out.shape[0] != len(X):
            raise ValueError("Shape must be rows by features")
        width = out.shape[1]
        size = (
            out.memory_usage(index=False, deep=True).sum()
            if isinstance(out, pd.DataFrame)
            else out.nbytes
        )
        del out
        durations = []
        for _ in range(repeats):
            start = perf_counter_ns()
            out = op.transform(X)
            durations.append((perf_counter_ns() - start) / 1000)
            del out
        median, p95 = np.quantile(durations, [0.5, 0.95])
        rows.append(
            dict(
                operator=name,
                rows=len(X),
                outputs=width,
                output_bytes=int(size),
                repeats=repeats,
                median_us=median,
                p95_us=p95,
                us_per_row=median / len(X),
            )
        )
    return pd.DataFrame(rows)
