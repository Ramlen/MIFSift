"""Local aggregate-only reporting. No plotting dependencies are imported by select."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri

from .data import Config, Data, _names
from .direct import both_directions, grouped_scores, ordered_values
from .recommend import Recommendation


@dataclass
class Profile:
    feature: object
    kind: str
    n: int
    positives: int
    missing: int
    levels: int | None
    distribution: pd.DataFrame
    curves: dict | None


def _bounds(events, n):
    # Pointwise 95% Wilson score intervals for descriptive event proportions.
    z = ndtri(0.975)
    p = events / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return np.maximum(0, center - half), np.minimum(1, center + half)


def _thresholds(x, y, config):
    pos, neg = grouped_scores(x, y)
    metrics = both_directions(pos, neg, config)
    out = {}
    for i, step in enumerate((-1, 1)):
        tp = np.cumsum(pos[::step], dtype=np.int64)
        fp = np.cumsum(neg[::step], dtype=np.int64)
        # Exact scalar metrics. Retain a bounded set of curve coordinates only.
        if len(tp) > 400:
            grid = np.linspace(0, 1, 160)
            take = np.unique(
                np.r_[
                    np.searchsorted(tp, grid * tp[-1]),
                    np.searchsorted(fp, grid**2 * fp[-1]),
                    0,
                    len(tp) - 1,
                ]
            )
            take = take[take < len(tp)]
            tp, fp = tp[take], fp[take]
        out["higher" if i == 0 else "lower"] = dict(
            fpr=np.r_[0.0, fp / fp[-1]],
            recall=np.r_[0.0, tp / tp[-1]],
            precision=np.r_[1.0, tp / (tp + fp)],
            auc=metrics[i]["roc_auc"],
            ap=metrics[i]["ap"],
        )
    return out


def _numeric_bins(x, bins, binning):
    valid = np.isfinite(x)
    finite = x if valid.all() else x[valid]
    if not len(finite):
        return np.zeros(len(x), dtype=np.int32), ["Пропуск"]
    # Repeated quantiles are collapsed. Missing values never join a finite interval.
    ref = (
        finite
        if len(finite) <= 200_000
        else finite[np.linspace(0, len(finite) - 1, 200_000, dtype=int)]
    )
    low, high = finite.min(), finite.max()
    if binning == "quantile":
        cuts = np.unique(np.quantile(ref, np.arange(1, bins) / bins, method="inverted_cdf"))
    else:
        # Keep heavy tails in their own bins and show the shape of the central distribution.
        a, b = np.quantile(ref, [0.01, 0.99], method="inverted_cdf")
        if bins >= 4 and a < b and a > low and b < high:
            cuts = np.linspace(a, b, bins - 1)
        else:
            cuts = np.linspace(low, high, bins + 1)[1:-1]
        cuts = np.unique(cuts)
    cuts = cuts[cuts < high]
    if bins > 1 and not len(cuts) and low != high:
        cuts = np.array([low])
    codes = np.searchsorted(cuts, x, side="left")
    # Adjacent values near a large offset can have identical five-digit labels.
    edges = np.r_[low, cuts, high]
    distinct = len(np.unique(edges))
    for precision in range(5, 18):
        text = [f"{v:.{precision}g}" for v in edges]
        if len(set(text)) == distinct:
            break
    labels = [
        left if left == right else f"{'(' if j else '['}{left}, {right}]"
        for j, (left, right) in enumerate(zip(text, text[1:]))
    ]
    if len(finite) != len(x):
        codes[~valid] = len(labels)
        labels.append("Пропуск")
    return codes, labels


def _category_bins(s, limit, mask):
    counts = s.value_counts(dropna=True)
    counts = counts[counts > 0]
    shown = counts.nlargest(limit).index
    codes = pd.Index(shown).get_indexer(s)
    labels = [f"Категория {i + 1}" if mask else str(v) for i, v in enumerate(shown)]
    missing = s.isna().to_numpy()
    if len(shown) < len(counts):
        codes[codes < 0] = len(labels)
        labels.append(f"Прочие ({len(counts) - len(shown)})")
    if missing.any():
        codes[missing] = len(labels)
        labels.append("Пропуск")
    if not mask and (
        len(set(labels)) != len(labels)
        or any(not name.isprintable() or not name.strip() for name in labels)
    ):
        # Distinguish real strings from e.g. the missing bucket and integer IDs.
        labels[: len(shown)] = [repr(v) if isinstance(v, str) else str(v) for v in shown]
    return codes, labels, len(counts)


def _profile(d, name, bins, max_categories, mask, binning):
    nominal = name in d.cats
    if nominal:
        codes, labels, levels = _category_bins(d.frame[name], max_categories, mask)
        missing = int(d.frame[name].isna().sum())
    else:
        x = d.numerical(name)
        codes, labels = _numeric_bins(x, bins, binning)
        missing = int(np.isnan(x).sum())
        del x
        levels = None
    n = np.bincount(codes, minlength=len(labels))
    pos = np.bincount(codes, weights=d.y, minlength=len(labels)).astype(np.int64)
    del codes
    used = n > 0
    n, pos = n[used], pos[used]
    lower, upper = _bounds(pos, n)
    groups = pd.DataFrame(
        dict(
            label=np.asarray(labels)[used],
            count=n,
            events=pos,
            share=n / d.n,
            rate=pos / n,
            ci_low=lower,
            ci_high=upper,
        )
    )
    values = ordered_values(d, name)
    curves = None
    if values is not None and values.min() != values.max():
        curves = _thresholds(values, d.y, d.cfg)
    return Profile(
        name,
        "categorical" if nominal else "numeric",
        d.n,
        int(d.y.sum()),
        missing,
        levels,
        groups,
        curves,
    )


@dataclass
class FeatureReport:
    """Small summaries for plotting. Raw rows and predictions are not retained."""

    report: pd.DataFrame
    ranking: pd.DataFrame
    overview: pd.DataFrame | None
    audit: pd.DataFrame | None
    profiles: dict
    title: str
    masked: bool
    n_screen: int | None
    prevalence: float | None

    @property
    def _unconfirmed(self):
        if self.audit is None:
            return False
        row = self.audit.iloc[0]
        if "confirmed" in row:
            return bool(row.features) and not bool(row.confirmed)
        return bool(row.get("quick_rejected", False)) or (
            row.get("quick", False)
            and (
                row.status == "no_gain"
                or (row.status == "improved" and row.get("gain_vs_frozen", 1) <= 0)
            )
        )

    def plot(self, chart="ranking", *, feature=None, method=None):
        """Return a Matplotlib Figure. Use plot('profile', feature='...') for one column."""
        try:
            from .plots import draw
        except ModuleNotFoundError as e:
            if e.name == "matplotlib":
                raise ImportError("Install mifsift[viz] to render figures and HTML") from e
            raise
        return draw(self, chart, feature, method)

    def save(self, path, chart="ranking", *, feature=None, method=None, dpi=160):
        """Write one figure as PNG or SVG and return its path."""
        path = Path(path)
        if path.suffix.lower() not in (".png", ".svg"):
            raise ValueError("Choose a .png or .svg filename")
        fig = self.plot(chart, feature=feature, method=method)
        from .plots import save_figure

        save_figure(fig, path, path.suffix.lower()[1:], dpi=dpi)
        return path

    def to_html(self, path=None):
        """Return standalone HTML or write it to a UTF-8 file and return its path."""
        from .html_report import render

        content = render(self)
        if path is None:
            return content
        path = Path(path)
        path.write_text(content, encoding="utf-8")
        return path


def visualize(
    result,
    data=None,
    target=None,
    *,
    features=None,
    categorical=None,
    positive_label=None,
    top_n=12,
    bins=10,
    binning="uniform",
    max_categories=10,
    mask_categories=False,
    title="Отбор признаков",
):
    """Build summaries from select/recommend or a fitted rule or pattern search.

    Only discovery rows are used for Recommendation profiles. Supply original row order.
    Rule and pattern reports use only aggregates already collected during fitting.
    Category labels are visible unless mask_categories=True. HTML contains no row records.
    """
    for name, value in (("top_n", top_n), ("bins", bins), ("max_categories", max_categories)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if binning not in ("uniform", "quantile"):
        raise ValueError("binning must be uniform or quantile")
    if not isinstance(mask_categories, (bool, np.bool_)):
        raise ValueError("mask_categories must be boolean")
    if not isinstance(result, pd.DataFrame) or {"kind", "description", "support"} <= set(result):
        from .discovery_plots import discovery_view

        view = discovery_view(result, features, top_n, mask_categories, title)
        if view is not None:
            if data is not None or target is not None:
                raise ValueError("Rule and pattern reports use fit summaries. Omit data and target")
            return view
    rec = isinstance(result, Recommendation)
    report = result.report if rec else result
    if not isinstance(report, pd.DataFrame):
        raise ValueError("Expected a select report or Recommendation")
    required = {"method", "feature", "rank", "score", "selected", "metric"}
    if not required.issubset(report):
        raise ValueError(
            "Need method, feature, rank, score, selected, metric. Use columns='all' or 'compact'"
        )
    if (data is None) != (target is None):
        raise ValueError("Pass data and target together for feature profiles")
    if rec:
        ranking = result.ranking.copy()
    else:
        ranking = report.drop_duplicates("feature").copy()
        if {"combined_rank", "combined_score"}.issubset(ranking):
            ranking = ranking.sort_values("combined_rank", kind="stable")
        elif report.method.nunique() > 1 or {"combined_rank", "combined_score"}.intersection(
            ranking
        ):
            raise ValueError("A combined ranking needs both combined_rank and combined_score")
        else:
            ranking = ranking.sort_values("rank", kind="stable")
    chosen = _names(features) if features is not None else ranking.feature.iloc[:top_n].tolist()
    if (
        (not chosen and features is not None)
        or len(set(chosen)) != len(chosen)
        or not set(chosen).issubset(set(ranking.feature))
    ):
        raise ValueError("features must be distinct names in the ranking")
    ranking = ranking.loc[ranking.feature.isin(chosen)].reset_index(drop=True)
    table = report.loc[report.feature.isin(chosen)].copy()
    meta = report.attrs.get("mifsift", {})
    n_screen = meta.get("n_rows")
    prevalence = meta.get("prevalence")
    profiles = {}
    if data is not None and chosen:
        cats = set(_names(categorical)) | set(meta.get("categorical", ()))
        if "kind" in table:
            cats.update(table.loc[table.kind == "categorical", "feature"])
        pos = meta.get("positive_label") if positive_label is None else positive_label
        if (
            positive_label is not None
            and meta.get("positive_label") is not None
            and pos != meta["positive_label"]
        ):
            raise ValueError("positive_label differs from the original report")
        d = Data(
            data,
            target,
            chosen,
            None,
            cats.intersection(chosen),
            pos,
            3,
            None,
            None,
            "logit",
            "cpu",
            42,
            Config(),
            defer_object_types=rec,
        )
        expected = result._n_rows if rec else n_screen
        if expected is not None and d.n != expected:
            raise ValueError("Pass the same data in its original row order")
        if d.k != 2:
            raise ValueError(
                "Event profiles need a binary target. Omit data and target for an overview"
            )
        if rec:
            if result._screen is None:
                raise ValueError("Recommendation has no discovery indices")
            if n_screen is not None and len(result._screen) != n_screen:
                raise ValueError("Discovery positions differ in length from the screening report")
            if "categorical" in meta:
                # The recommendation already locked the column roles on discovery.
                # A nonnumeric token seen only at audit must not turn a numeric
                # profile into a categorical one.
                d.numeric_objects.update(d.pending_types)
                d.pending_types.clear()
            else:
                d.resolve_types(result._screen)
            source = d.frame
            d.y = d.y[result._screen]
            d.n = len(d.y)
        if prevalence is not None and not np.isclose(d.y.mean(), prevalence, rtol=0.0, atol=1e-12):
            raise ValueError("Target prevalence differs from the screening report")
        n_screen, prevalence = d.n, float(d.y.mean())
        for col in ranking.feature:
            if rec:
                # A discovery sample may be sparse. Gather just one column at a time.
                d.frame = source[col].iloc[result._screen].to_frame(name=col)
            profiles[col] = _profile(d, col, bins, max_categories, mask_categories, binning)
    return FeatureReport(
        table,
        ranking,
        result.overview.copy() if rec else None,
        result.audit.copy() if rec else None,
        profiles,
        str(title),
        bool(mask_categories),
        n_screen,
        prevalence,
    )
