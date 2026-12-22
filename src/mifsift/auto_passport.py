"""Source and utility summary for the finalists. Never store sample rows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .auto_cleaning import _information

_FIELDS = [
    "feature",
    "selected",
    "family",
    "sources",
    "formula",
    "dtype",
    "profile_rows",
    "missing_rate",
    "unique",
    "q10",
    "median",
    "q90",
    "mi",
    "nearest",
    "association",
    "strength",
    "conditional_mi",
    "frequency",
    "status",
    "distribution_tv",
    "early_missing",
    "recent_missing",
    "shadow_tail",
    "estimated_fdp",
    "loco",
    "family_loco",
    "family_seconds",
]


def _lineage(name, family, operators, generation):
    if family == "input":
        return (name,), str(name)
    key = name[len(family) + 2 :]
    report = generation[family]
    if "feature" in report:
        match = report.loc[report.feature == key]
        if len(match):
            row = match.iloc[0]
            text = row.get("formula", row.get("description", key))
            src = row.get(
                "sources", row.get("source", row.get("sequence", operators[family].columns))
            )
            if family == "segments":
                by = row.get("segment_by")
                if isinstance(by, (str, list, tuple)):
                    return tuple(dict.fromkeys([src, *([by] if isinstance(by, str) else by)])), text
            if isinstance(src, (tuple, list)):
                return tuple(src), text
            if isinstance(src, str) and src in operators[family].columns:
                return (src,), text
            return tuple(operators[family].columns), text
    return tuple(operators[family].columns), key


def passports(op, search, screen, origins, operators, generation, steps, initial, proposed):
    """Reuse the cleaning sample to describe the small pre/post-review union."""
    names = list(dict.fromkeys([*op.selected_features_, *initial, *proposed]))
    states = {r.feature: r._asdict() for r in op.stability_.itertuples()}
    shadows = {r.feature: r._asdict() for r in op.shadow_report_.itertuples()}
    elapsed = {s["method"]: s["seconds"] for s in steps}
    loco = {}
    families = {}
    for r in op.family_loco_.itertuples():
        if r.kind == "family":
            families.setdefault(r.family, r.contribution)
        if r.kind != "refresh" and len(r.removed) == 1:
            loco.setdefault(r.removed[0], r.contribution)
    result = []
    for c in names:
        family = origins[c]
        sources, formula = _lineage(c, family, operators, generation)
        col = search.values[c].iloc[screen.rows]
        quantiles = (np.nan,) * 3
        missing = col.isna().mean()
        if pd.api.types.is_numeric_dtype(col):
            vals = col.to_numpy(dtype=float, na_value=np.nan)
            ok = np.isfinite(vals)
            missing = 1 - ok.mean()
            if ok.any():
                quantiles = np.quantile(vals[ok], [0.1, 0.5, 0.9])
        item = screen.profile(c)
        # Compare with other finalists, never the entire wide table.
        nearest, method, strength = screen.closest(item, [k for k in names if k != c], "medium")
        cond = np.nan
        if nearest is not None:
            cond = _information(item.codes, screen.y, screen.profile(nearest).codes)
        mi = _information(item.codes, screen.y, np.zeros(len(screen.y), dtype=np.int32))
        entry = dict(
            feature=c,
            selected=c in op.selected_features_,
            family=family,
            sources=sources,
            formula=formula,
            dtype=str(col.dtype),
            profile_rows=len(col),
            missing_rate=float(missing),
            unique=col.nunique(),
            q10=quantiles[0],
            median=quantiles[1],
            q90=quantiles[2],
            mi=mi,
            nearest=nearest,
            association=method,
            strength=strength if nearest is not None else np.nan,
            conditional_mi=cond,
            loco=loco.get(c, np.nan),
            family_loco=families.get(family, np.nan),
            family_seconds=elapsed.get(family, 0.0),
        )
        entry.update({k: v for k, v in states.get(c, {}).items() if k in _FIELDS})
        entry.update({k: v for k, v in shadows.get(c, {}).items() if k in _FIELDS})
        result.append(entry)
    return pd.DataFrame(result, columns=_FIELDS)
