"""Matplotlib renderers. Import lazily so statistics need no visualization stack."""

from __future__ import annotations

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

INK = "#142e43"
MUTED = "#506578"
TEAL = "#00786d"
BLUE = "#315ca8"
PALE = "#afc7df"
WARM = "#ad4e22"
RULE = "#dde6ed"
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "text.parse_math": False,
    "text.usetex": False,
    "svg.fonttype": "none",
    "axes.unicode_minus": False,
    "axes.labelcolor": MUTED,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}


def save_figure(fig, path, fmt, dpi=160):
    with mpl.rc_context(STYLE):
        fig.savefig(
            path,
            format=fmt,
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0.16,
            metadata={"Date": None} if fmt == "svg" else None,
        )


def _short(x, n=26):
    x = " ".join(str(x).split())
    if not x.isprintable():
        x = repr(x)
    return x if len(x) <= n else x[: n - 1] + "…"


def _tick_labels(names, n=26):
    labels = [_short(x, n) for x in names]
    if len(set(labels)) != len(labels):
        # Keep distinct categories and long feature names identifiable after truncation.
        return [f"{i}. {_short(x, n - 4)}" for i, x in enumerate(names, 1)]
    return labels


def _number(x):
    if abs(x) >= 1000:
        return f"{x:.5g}"
    return f"{x:.4f}" if abs(x) >= 0.001 or x == 0 else f"{x:.3g}"


def _fig(title, subtitle, height, width=10.4):
    fig = Figure(figsize=(width, height), dpi=110)
    fig.text(0.028, 1 - 0.16 / height, title, fontsize=15, weight="bold", va="top")
    fig.text(0.028, 1 - 0.49 / height, subtitle, fontsize=9.4, color=MUTED, va="top")
    return fig


def _axis(ax, grid="x"):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=7, labelsize=9.4)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=RULE, linewidth=0.8)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))


def _bars(names, values, colors, title, subtitle, intervals=None):
    n = len(names)
    h = max(3.0, 0.41 * n + 1.6)
    fig = _fig(title, subtitle, h)
    ax = fig.add_axes([0.245, 0.43 / h, 0.665, 1 - 1.36 / h])
    _axis(ax)
    y = np.arange(n)
    v = np.asarray(values, dtype=float)
    ax.barh(y, v, height=0.48, color=colors)
    ax.set_yticks(y, labels=_tick_labels(names))
    ax.set_ylim(n - 0.38, -0.62)
    ax.axvline(0, color="#98acbc", lw=0.9)
    if intervals is not None:
        for i, (lower, upper) in enumerate(intervals):
            if np.isfinite(lower) and np.isfinite(upper):
                ax.hlines(i, lower, upper, color=INK, lw=1.5)
                ax.vlines([lower, upper], i - 0.10, i + 0.10, color=INK, lw=1.3)
    for i, x in enumerate(v):
        ax.text(
            1.02,
            i,
            _number(x) if np.isfinite(x) else "—",
            color=INK,
            va="center",
            fontsize=9.7,
            transform=ax.get_yaxis_transform(),
            weight="bold",
        )
    ax.margins(x=0.08)
    return fig


def _metric_label(row):
    if row.metric in ("custom", "delta_custom") and isinstance(row.get("metric_name"), str):
        name = _short(row.metric_name, 26)
        return ("Прирост " if row.metric == "delta_custom" else "") + name
    return row.metric


def _scores(view, method):
    method = view.report.method.iloc[0] if method is None else method
    g = view.report.loc[view.report.method == method].sort_values("rank")
    if g.empty:
        raise ValueError(f"No scores for method {method!r}")
    intervals = None
    note = "Цветом отмечены прошедшие отбор"
    if {"ci_low", "ci_high"}.issubset(g) and (g.ci_low.notna() & g.ci_high.notna()).any():
        intervals = list(zip(g.ci_low, g.ci_high))
        level = g.confidence_level.iloc[0] if "confidence_level" in g else None
        note = "Отрезки — интервалы" if level is None else f"Отрезки — {level:.0%} ДИ"
    return _bars(
        g.feature,
        g.score,
        [TEAL if b else PALE for b in g.selected],
        f"Оценки признаков  /  {method}",
        f"{_metric_label(g.iloc[0])}    ·    {note}",
        intervals,
    )


def _ranking(view):
    r = view.ranking
    if "combined_score" not in r:
        return _scores(view, None)
    if view._unconfirmed:
        colors = [WARM if b else PALE for b in r.recommended]
        text = "Выделено предложение, которое не прошло контроль. Проверьте его на новых данных"
    elif "recommended" in r:
        colors = [TEAL if b else PALE for b in r.recommended]
        text = "Порядок итоговой рекомендации. Зелёным отмечены признаки в выбранном наборе"
    else:
        colors = [BLUE if v > 0 else PALE for v in r.combined_score]
        text = "Средние нормированные ранги с равным весом семейств методов"
    return _bars(r.feature, r.combined_score, colors, "Общий рейтинг", text)


def _agreement(view):
    names = view.ranking.feature.tolist()
    methods = view.report.method.drop_duplicates().tolist()
    lookup = view.report.set_index(["feature", "method"])
    n, k = len(names), len(methods)
    h = max(3.0, 0.46 * n + 2.25)
    w = max(9.0, 3.0 + 1.04 * k)
    fig = _fig(
        "Согласие методов",
        "Число — место в методе. Зелёная ячейка — выбран. Прочерк — нет оценки",
        h,
        w,
    )
    ax = fig.add_axes([2.35 / w, 0.98 / h, 1 - 2.6 / w, 1 - 1.84 / h])
    for i, c in enumerate(names):
        for j, m in enumerate(methods):
            key = (c, m)
            row = lookup.loc[key, :] if key in lookup.index else None
            valid = row is not None and np.isfinite(row.score)
            yes = valid and bool(row.selected)
            fill = TEAL if yes else "#e9eff5" if valid else "#f5f7f9"
            ax.add_patch(
                mpl.patches.Rectangle(
                    (j - 0.48, i - 0.46), 0.96, 0.92, facecolor=fill, edgecolor="none"
                )
            )
            ax.text(
                j,
                i,
                str(int(row["rank"])) if valid else "—",
                ha="center",
                va="center",
                color="white" if yes else MUTED,
                weight="bold" if yes else "normal",
            )
    ax.set_xlim(-0.5, k - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks(np.arange(n), labels=_tick_labels(names))
    ax.set_xticks(np.arange(k), labels=methods, rotation=26, ha="right")
    ax.tick_params(length=0, pad=6, labelsize=9.4)
    for s in ax.spines.values():
        s.set_visible(False)
    return fig


def _methods(view):
    if view.overview is None:
        raise ValueError("Method gains require recommend()")
    g = view.overview
    partial = "eliminated" in g and g.eliminated.any()
    if partial:
        # Keep scores from shorter runs out of the comparison of finalists.
        g = g.loc[~g.eliminated]
    winner = view.audit.iloc[0].get("winner") if view.audit is not None else None
    colors = [
        TEAL if m in ("final", winner) else WARM if v < 0 else BLUE if m == "combined" else PALE
        for m, v in zip(g.method, g.gain)
    ]
    names = [
        "Итог"
        if m == "final"
        else "Общий рейтинг"
        if m == "combined"
        else f"{m} · лидер"
        if m == winner
        else m
        for m in g.method
    ]
    return _bars(
        names,
        g.gain,
        colors,
        "Финалисты турнира"
        if partial
        else "Турнир селекторов"
        if "winner" in g
        else "Прирост по наборам",
        f"Проверочная выборка    ·    {g.model.iloc[0]}    ·    {_metric_label(g.iloc[0])}    ·    Положительное значение означает улучшение",
    )


def _audit(view):
    if view.audit is None:
        raise ValueError("An independent audit requires recommend()")
    row = view.audit.iloc[0]
    subtitle = f"Контрольная выборка    ·    {row.model}    ·    {_metric_label(row)}    ·    Событий {int(row.positives):,} из {int(row.n_scored):,}"
    if row.get("fallback", False):
        subtitle += "    ·    Предварительный набор"
    fig = _fig("Проверка итогового набора", subtitle, 3.8)
    a = fig.add_axes([0.15, 0.22, 0.33, 0.46])
    b = fig.add_axes([0.61, 0.22, 0.33, 0.46])
    for ax in (a, b):
        _axis(ax)
    a.barh([1, 0], [row.baseline, row.score], height=0.45, color=[PALE, TEAL])
    a.set_yticks([1, 0], labels=["База", "С набором"])
    for y, x in [(1, row.baseline), (0, row.score)]:
        a.annotate(
            _number(x),
            (x, y),
            xytext=(5 if x >= 0 else -5, 0),
            textcoords="offset points",
            ha="left" if x >= 0 else "right",
            va="center",
            weight="bold",
        )
    low, high = min(row.score, row.baseline, 0.0), max(row.score, row.baseline, 0.0)
    pad = 0.48 * (high - low or 1e-8)
    a.set_xlim(low - pad if low < 0 else 0.0, high + pad if high >= 0 else 0.0)
    b.axvline(0, color=MUTED, ls="--", lw=1)
    color = TEAL if row.gain > 0 else WARM
    lo, hi = row.get("ci_low", np.nan), row.get("ci_high", np.nan)
    ci = np.isfinite(lo) and np.isfinite(hi)
    if ci:
        b.hlines(0, lo, hi, lw=3, color=color)
        b.vlines([lo, hi], -0.07, 0.07, lw=2, color=color)
    b.scatter([row.gain], [0], s=95, zorder=3, color=color, edgecolor="white", linewidth=1.5)
    b.annotate(
        f"{row.gain:+.5f}",
        (row.gain, 0),
        xytext=(0, 15),
        textcoords="offset points",
        ha="center",
        weight="bold",
    )
    b.set_yticks([])
    b.set_ylim(-0.45, 0.45)
    b.margins(x=0.3)
    b.set_title(
        "Прирост" + (f" и {row.confidence_level:.0%} ДИ" if ci else ""), fontsize=11, weight="bold"
    )
    return fig


def _profile(view, p):
    g = p.distribution
    h = max(3.8, 0.40 * len(g) + 1.98)
    kind = "Категории" if p.kind == "categorical" else "Интервалы"
    subtitle = f"{kind}    ·    {p.n:,} строк    ·    Пропуски {p.missing / p.n:.2%}    ·    Общая доля событий {p.positives / p.n:.2%}"
    fig = _fig(f"Профиль  /  {_short(p.feature, 48)}", subtitle, h, 11.3)
    left = fig.add_axes([0.243, 0.47 / h, 0.26, 1 - 1.78 / h])
    right = fig.add_axes([0.602, 0.47 / h, 0.337, 1 - 1.78 / h])
    y = np.arange(len(g))
    for ax in (left, right):
        _axis(ax)
        ax.set_ylim(len(g) - 0.38, -0.62)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_yticks(y)
    left.set_title("Доля строк", loc="left", fontsize=10.5, weight="bold", pad=14)
    right.set_title(
        "Доля событий  ·  95% ДИ Уилсона", loc="left", fontsize=10.5, weight="bold", pad=14
    )
    left.set_yticklabels(_tick_labels(g.label, 28))
    right.set_yticklabels([])
    left.barh(y, g.share, color=PALE, height=0.53)
    left.set_xlim(0, g.share.max() * 1.34)
    for i, v in enumerate(g.share):
        left.annotate(
            f"{v:.1%}", (v, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.6
        )
    right.axvline(p.positives / p.n, ls="--", color=MUTED, lw=1.1)
    colors = [TEAL if r >= p.positives / p.n else BLUE for r in g.rate]
    right.hlines(y, g.ci_low, g.ci_high, color=colors, lw=2.2)
    right.scatter(
        g.rate, y, clip_on=False, s=47, c=colors, edgecolor="white", zorder=3, linewidth=0.9
    )
    right.set_xlim(0, min(1.02, g.ci_high.max() * 1.12))
    return fig


def _curves(p):
    if p.curves is None:
        raise ValueError("ROC/PR need a nonconstant ordered feature")
    note = "Прямое ранжирование по признаку. Оба направления, без обучения модели"
    fig = _fig(f"ROC и PR  /  {_short(p.feature, 44)}", note, 4.8)
    axes = [fig.add_axes([x, 0.15, 0.385, 0.59]) for x in (0.085, 0.575)]
    a, b = axes
    for ax in axes:
        _axis(ax, "both")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.025)
    a.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1.0)
    b.axhline(p.positives / p.n, ls="--", color=MUTED, lw=1.0)
    for direction, color, text in (("higher", TEAL, "По x"), ("lower", BLUE, "По −x")):
        curve = p.curves[direction]
        a.plot(
            curve["fpr"],
            curve["recall"],
            color=color,
            lw=2.0,
            label=f"{text}   AUC {curve['auc']:.4f}",
        )
        b.step(
            curve["recall"],
            curve["precision"],
            where="pre",
            color=color,
            lw=1.8,
            label=f"{text}   AP {curve['ap']:.4f}",
        )
    a.set(xlabel="False positive rate", ylabel="True positive rate")
    b.set(xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.015),
            frameon=False,
            ncol=2,
            handlelength=1.3,
            columnspacing=1.1,
            fontsize=8.7,
        )
    return fig


def draw(view, chart, feature, method):
    with mpl.rc_context(STYLE):
        if view.ranking.empty and chart in ("ranking", "agreement", "scores"):
            return _fig(
                "Нет признаков для отображения",
                "Для просмотра всех оценок повторите отбор с selected_only=False.",
                1.15,
                8.6,
            )
        if chart == "ranking":
            return _ranking(view)
        if chart == "scores":
            return _scores(view, method)
        if chart == "agreement":
            return _agreement(view)
        if chart == "methods":
            return _methods(view)
        if chart == "audit":
            return _audit(view)
        if chart in ("profile", "curves"):
            if feature is None:
                feature = next(iter(view.profiles), None)
            if feature not in view.profiles:
                raise ValueError("Pass data, target and a displayed feature to visualize()")
            p = view.profiles[feature]
            return _curves(p) if chart == "curves" else _profile(view, p)
        raise ValueError("Choose ranking, scores, agreement, methods, audit, profile or curves")
