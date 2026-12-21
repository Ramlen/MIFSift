"""Discovery-only grouping and exact comparisons across generator families."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import rankdata

from .auto_schema import numeric
from .cleaning import same_values
from .dependence import _pair, _prepare
from .sequences import _fingerprint

_BASIC = {"pearson", "spearman"}
_RICH = _BASIC | {"nmi"}
_FIELDS = [
    "stage",
    "family",
    "feature",
    "selected",
    "reason",
    "representative",
    "method",
    "strength",
    "conditional_mi",
]


def _information(x, y, z):
    """Plug-in I(X;Y|Z) in nats with first-order occupied-marginal bias correction."""
    if x is None or z is None:
        return np.nan
    width = int(x.max()) + 1
    k = int(y.max()) + 1
    counts = np.bincount((z * width + x) * k + y, minlength=(int(z.max()) + 1) * width * k)
    counts = counts.reshape(-1, width, k)
    zx, zy, nz = counts.sum(axis=2), counts.sum(axis=1), counts.sum(axis=(1, 2))
    df = ((zx > 0).sum(axis=1) - 1) * ((zy > 0).sum(axis=1) - 1)
    terms = [xlogy(a, a).sum() for a in (counts, nz, zx, zy)]
    return max(
        0.0, float((terms[0] + terms[1] - terms[2] - terms[3] - 0.5 * df[nz > 0].sum()) / len(y))
    )


class CandidateScreen:
    """Hold bounded profiles, never an all-pairs dependency matrix."""

    def __init__(self, bank, y, memory):
        self.bank = bank
        self.n = len(y)
        self.rows = np.linspace(0, self.n - 1, min(2048, self.n), dtype=np.intp)
        if len(np.unique(y[self.rows])) < len(np.unique(y)):
            self.rows = np.union1d(self.rows, np.unique(y, return_index=True)[1])
        self.probe = np.linspace(0, self.n - 1, min(40, self.n), dtype=np.intp)
        self.y = y[self.rows]
        self.support = np.bincount(self.y).min()
        self.cache_limit = max(1, memory // (16 * (1024 + 32 * len(self.rows))))
        self.profiles = {}
        self.signatures = defaultdict(list)
        self.rows_out = []
        self.alternatives = {}
        self.swaps = {}
        self.planning = []
        for c, s in bank.items():
            if numeric(s) or pd.api.types.is_bool_dtype(s):
                self.signatures[self.signature(s)].append(c)

    def signature(self, series):
        return _fingerprint(series.iloc[self.probe].to_numpy(dtype=float, na_value=np.nan))

    def profile(self, name):
        if name not in self.profiles:
            s = self.bank[name].iloc[self.rows]
            item = _prepare(s, not numeric(s) or pd.api.types.is_bool_dtype(s), _RICH, 10, 32, {})
            if len(self.profiles) < self.cache_limit:
                self.profiles[name] = item
            return item
        return self.profiles[name]

    def closest(self, item, choices, stage):
        methods = _BASIC if stage == "light" else _RICH
        winner = (None, None, 0.0)
        for c in choices:
            if c in self.alternatives:
                continue
            other = self.profile(c)
            for method, corr in _pair(item, other, methods, 0):
                if abs(corr) > winner[2]:
                    winner = (c, method, abs(corr))
            if winner[2] >= 1 - 1e-12:
                break
        return winner

    def sources(self, names, stage, limit):
        """Spend the formula budget on distinct groups first. Keep raw fields for the model."""
        chosen, deferred = [], []
        for name in names[: limit * 2]:
            rep, method, strength = self.closest(self.profile(name), chosen, stage)
            grouped = strength >= 0.98
            if grouped:
                deferred.append(name)
            else:
                chosen.append(name)
            self.planning.append(
                dict(
                    stage=stage,
                    feature=name,
                    representative=rep if grouped else name,
                    method=method if grouped else None,
                    strength=strength,
                    deferred=grouped,
                )
            )
            if len(chosen) == limit:
                break
        return (chosen + deferred)[:limit]

    def inspect(self, stage, family, name, s, proxy):
        part = s.iloc[: self.n]
        rep = method = None
        strength = cmi = np.nan
        reason = "selected"
        if proxy:
            reason = "target_proxy"
        elif part.nunique(dropna=False) <= 1:
            reason = "empty" if part.isna().all() else "constant"
        else:
            key = self.signature(part)
            # Even a complete hash match is insufficient to delete a column.
            for c in self.signatures[key]:
                if same_values(part, self.bank[c].iloc[: self.n]):
                    rep, method, strength, reason = c, "exact", 1.0, "duplicate"
                    break
            if rep is None:
                item = _prepare(part.iloc[self.rows], False, _RICH, 10, 32, {})
                match, mode, score = self.closest(item, self.bank, stage)
                if score >= 0.98:
                    rep, method, strength = match, mode, score
                    if stage != "light":
                        cmi = _information(item.codes, self.y, self.profile(rep).codes)
                    same_order = score >= 1 - 1e-12 and mode in ("spearman", "pearson")
                    if same_order:
                        reason = (
                            "monotone_alternative"
                            if _same_order(part, self.bank[rep].iloc[: self.n])
                            else "near_match"
                        )
                    elif self.support < 50 or _few_differences(item.codes, self.profile(rep).codes):
                        # Too few cases in a ten-bin screen to treat a
                        # vanishing conditional estimate as evidence of redundancy.
                        reason = "near_match"
                    elif np.isfinite(cmi) and cmi <= 1e-12:
                        reason = "group_alternative"
                    elif stage == "light" and score >= 0.9999:
                        reason = "group_alternative"
                    else:
                        reason = "conditional_signal" if cmi > 0 else "near_match"
                self.signatures[key].append(name)
                if reason.endswith("_alternative"):
                    self.alternatives[name] = rep
                    if reason == "group_alternative":
                        self.swaps[name] = rep
                else:
                    if len(self.profiles) < self.cache_limit:
                        self.profiles[name] = item
        keep = reason in ("selected", "conditional_signal", "near_match")
        self.rows_out.append((stage, family, name, keep, reason, rep, method, strength, cmi))
        return keep, ("duplicate of " + str(rep) if reason == "duplicate" else reason), rep

    def report(self):
        return pd.DataFrame(self.rows_out, columns=_FIELDS)


def _same_order(x, z):
    """Confirm ties and missingness on all discovery rows before suppressing a formula."""
    a = x.to_numpy(dtype=float, na_value=np.nan)
    b = z.to_numpy(dtype=float, na_value=np.nan)
    ok = np.isfinite(a)
    if not np.array_equal(ok, np.isfinite(b)):
        return False
    r, s = rankdata(a[ok]), rankdata(b[ok])
    return np.array_equal(r, s) or np.array_equal(r, len(s) + 1 - s)


def _few_differences(x, z):
    """Do not merge rare indicators on the strength of a handful of mismatches."""
    if x is None or z is None or len(np.unique(x)) > 2 or len(np.unique(z)) > 2:
        return False
    different = (x == x[0]) != (z == z[0])
    n = min(different.sum(), len(different) - different.sum())
    return 0 < n < 20
