"""Views of fitted rule and history searches. The HTML renderer needs no Matplotlib."""

from __future__ import annotations

from pathlib import Path
from textwrap import fill

import numpy as np
import pandas as pd

from .data import _names
from .graphs import GraphSelector
from .html_report import _CSS, _JS, _fmt, _text
from .patterns import PatternSelector
from .rules import RuleSelector
from .states import StateSelector
from .visualization import FeatureReport

_KINDS = {
    "rule": "Правило",
    "pattern": "Паттерн",
    "interval": "Интервал",
    "markov": "Переход",
    "hmm": "Скрытое состояние",
    "shapelet": "Фрагмент",
    "graph": "Связь",
}
_CHARTS = {"ranking": "Оценка", "support": "Поддержка", "observed": "Факт и ожидание"}
_FIELDS = {
    "feature": "Имя признака",
    "metric": "Шкала",
    "score": "Оценка",
    "support": "Поддержка",
    "positives": "Положительных",
    "coverage": "Доля строк",
    "confidence": "Доля событий",
    "lift": "Лифт",
    "observed": "Факт",
    "expected": "Ожидание",
    "scan_bin": "Бин поиска",
    "scan_support": "Строк в бине",
    "conditioning": "Условие",
    "penalty": "Штраф",
    "reason": "Решение",
}


def _mask(table):
    # Descriptions can contain arbitrary quoted values. Never try to redact them
    # by splitting on a textual delimiter. Pattern IDs also encode the tokens.
    labels, tokens = [], {}
    for row in table.itertuples():
        label = f"{_KINDS[row.kind]} {row.rank}"
        source = getattr(row, "source", None)
        if row.kind == "rule" and isinstance(source, tuple):
            label += " · " + " ∧ ".join(map(str, source))
        elif row.kind == "pattern" and isinstance(getattr(row, "pattern", None), tuple):
            codes = []
            for token in row.pattern:
                key = (source, type(token), repr(token))
                codes.append(f"С{tokens.setdefault(key, len(tokens) + 1)}")
            window = "всё" if pd.isna(row.window) else row.window
            label = f"{source} · {' → '.join(codes)} · {row.aggregation} · окно {window}"
        elif row.kind == "interval":
            label = str(row.description)
        labels.append(label)
    table["description"] = labels
    table["feature"] = [f"{kind}_{rank:04d}" for kind, rank in zip(table.kind, table["rank"])]
    # Drop free text, encoded token tuples and the original metadata in memory too.
    return table.loc[
        :, table.columns.isin({*_FIELDS, "kind", "rank", "method", "description", "selected"})
    ]


def discovery_view(result, features, top_n, mask, title):
    if isinstance(result, (RuleSelector, PatternSelector, GraphSelector, StateSelector)):
        if not hasattr(result, "report_"):
            raise ValueError("Fit the selector before plotting")
        result = result.report_
    if not isinstance(result, pd.DataFrame) or not {"kind", "description", "support"} <= set(
        result
    ):
        return None
    if not result.kind.isin(_KINDS).all():
        return None
    if not {"method", "metric", "feature", "score", "rank", "selected"} <= set(result):
        raise ValueError("Expected the complete rule or pattern report")
    if features is None:
        table = result.sort_values("rank", kind="stable").head(top_n)
    else:
        chosen = _names(features)
        if not chosen or len(set(chosen)) != len(chosen) or not set(chosen) <= set(result.feature):
            raise ValueError("features must be distinct names in the ranking")
        table = result[result.feature.isin(chosen)].sort_values("rank", kind="stable")
    table = table.reset_index(drop=True).copy()
    table.attrs.clear()
    if mask:
        table = _mask(table)
    meta = result.attrs.get("mifsift", {})
    n = meta.get("n_rows")
    if n is None and not table.empty and "n_scored" in result:
        n = result.n_scored.iloc[0]
    return _DiscoveryReport(
        table, table, None, None, {}, str(title), bool(mask), n, meta.get("prevalence")
    )


def _has_events(table):
    fields = ["observed", "expected"]
    return set(fields) <= set(table) and table[fields].notna().all().all()


class _DiscoveryReport(FeatureReport):
    def plot(self, chart="ranking", *, feature=None, method=None):
        """Draw discovery scores, support counts or observed and expected positives."""
        try:
            from . import plots
        except ModuleNotFoundError as e:
            if e.name == "matplotlib":
                raise ImportError("Install mifsift[viz] to render figures") from e
            raise
        if chart == "scores":
            chart = "ranking"
        table = self.report
        if feature is not None:
            table = table[table.feature == feature]
        if method is not None:
            table = table[table.method == method]
        if table.empty:
            raise ValueError("No matching rule or pattern to plot")
        if chart not in _CHARTS or chart == "observed" and not _has_events(table):
            raise ValueError("Choose ranking, support or observed (requires observed and expected)")
        with plots.mpl.rc_context(plots.STYLE):
            return _figure(plots, table, chart)

    def to_html(self, path=None):
        content = _render(self)
        if path is None:
            return content
        path = Path(path)
        path.write_text(content, encoding="utf-8")
        return path


def _figure(p, table, chart):
    labels = [
        fill(f"{row.rank}. {p._short(row.description, 140)}", 48, max_lines=3, placeholder="…")
        for row in table.itertuples()
    ]
    n = len(table)
    spacing = 0.53 + 0.19 * max(label.count("\n") for label in labels)
    height = max(3.2, 1.65 + n * spacing)
    colors = [p.TEAL if chosen else p.PALE for chosen in table.selected]
    paired = chart == "observed"
    note = "Бирюзовым выделены выбранные признаки"
    if paired:
        note = "Бирюзовый — факт, синий — ожидание. Выбранные признаки выделены жирным"
    elif chart == "ranking":
        note = f"{p._short(table.metric.iloc[0])}    ·    {note}"
    fig = p._fig(_CHARTS[chart], note, height, width=12)
    ax = fig.add_axes([0.445, 0.45 / height, 0.465, 1 - 1.4 / height])
    p._axis(ax)
    y = np.arange(n)
    ax.set_yticks(y, labels=labels)
    for tick, selected in zip(ax.get_yticklabels(), table.selected):
        if selected:
            tick.set_weight("bold")
    ax.set_ylim(n - 0.45, -0.55)
    ax.axvline(0, color=p.RULE, lw=0.9)
    columns = ["observed", "expected"] if paired else ["score" if chart == "ranking" else "support"]
    for i, column in enumerate(columns):
        values = table[column].to_numpy(dtype=float)
        levels = y + ((i - 0.5) * 0.35 if paired else 0)
        color = (p.TEAL, p.BLUE)[i] if paired else colors
        ax.barh(levels, values, height=0.29 if paired else 0.48, color=color)
        for level, value in zip(levels, values):
            label = f"{value:.5g}" if np.isfinite(value) else "—"
            ax.text(
                1.02,
                level,
                label,
                va="center",
                fontsize=9,
                transform=ax.get_yaxis_transform(),
                color=color if paired else p.INK,
            )
    return fig


_STYLES = """
summary{display:grid;grid-template-columns:30px 1.25fr 1fr;gap:12px;align-items:center;
  cursor:pointer;padding:15px 0;list-style:none}
summary::-webkit-details-marker{display:none}
summary strong{font-size:14px}summary small{display:block;color:var(--muted);margin-top:3px}
summary strong::after{content:" ＋";color:var(--teal)}details[open] strong::after{content:" −"}
details+details{border-top:1px solid var(--rule)}
details.chosen b{color:var(--teal)}h1,summary,dd{overflow-wrap:anywhere}
dl{display:flex;gap:12px 24px;flex-wrap:wrap;background:#f2f6fa;padding:14px 18px;
  margin:0 0 16px 42px;border-radius:10px;font-size:13px}
dt{color:var(--muted)}dd{margin:0;font-weight:600}
.bar{display:grid;grid-template-columns:auto 80px;gap:12px;text-align:right;font-size:13px;
  font-variant-numeric:tabular-nums;align-items:center}.bar i{position:relative;
  display:block;background:#eff3f7;height:10px;border-radius:2px}
.bar em{position:absolute;height:100%;background:#a2b9d1;border-radius:2px}
.bar i::after{content:"";position:absolute;top:-2px;height:14px;left:var(--zero);border-left:1px solid #7990a4}
.chosen em,.pair em{background:var(--teal)}.pair .bar+.bar em{background:var(--blue)}
nav label{display:flex;align-items:center;gap:6px;margin-left:auto;white-space:nowrap}
input{accent-color:var(--teal)}article{font-variant-numeric:tabular-nums;padding-block:10px}
@media(max-width:720px){summary{grid-template-columns:26px 1fr}.series{grid-column:2}dl{margin-left:0}}
"""


def _bar(value, low, high):
    span = high - low or 1
    zero = -100 * low / span
    pos = 100 * (value - low) / span
    start, width = min(zero, pos), abs(pos - zero)
    return (
        f'<span class="bar"><i style="--zero:{zero:.3f}%"><em style="left:{start:.3f}%;'
        f'width:{width:.3f}%"></em></i><span>{_text(_fmt(value))}</span></span>'
    )


def _render(view):
    t = view.report
    title = _text(view.title)
    body = [
        f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
    <style>{_CSS}{_STYLES}</style></head><body><header><div>
    <div class="brand"><i></i>MIFSIFT</div><h1>{title}</h1>
    <p>Показано {_text(len(t))} · Выбрано среди них {int(t.selected.sum())}"""
    ]
    if view.n_screen is not None:
        body.append(f" · Строк обучения {int(view.n_screen)}")
    if view.masked:
        body.append(" · Значения категорий скрыты")
    body.append("</p></div></header>")
    if t.empty:
        return "".join(body) + "<main>Нет кандидатов для показа.</main></body></html>"
    events = _has_events(t)
    body.append("<nav><div>")
    for key, chart in _CHARTS.items():
        if key != "observed" or events:
            active = "true" if key == "ranking" else "false"
            body.append(f'<button data-tab="{key}" aria-pressed="{active}">{chart}</button>')
    body.append("""<label><input id="only" type="checkbox"> Только выбранные</label></div></nav>
    <main><p class="sub">""")
    body.append(f"Шкала оценки · {_text(t.metric.iloc[0])}. Раскройте строку для подробностей.")
    if events:
        body.append(""" <span data-page="observed" hidden>Сверху показано фактическое число
        положительных исходов, снизу ожидаемое.""")
        if "scan_support" in t:
            body.append(" Для сканирования числа относятся к найденному бину.")
        body.append("</span>")
    body.append('</p><article><p id="none" hidden>В списке нет выбранных признаков.</p>')
    low, high, size = (
        min(0, float(t.score.min())),
        max(0, float(t.score.max())),
        float(t.support.max()),
    )
    if events:
        maximum = float(max(t.observed.max(), t.expected.max()))
    for _, row in t.iterrows():
        state = "Выбран" if row.selected else "Не выбран"
        cls = "chosen" if row.selected else ""
        kind = _KINDS[row.kind]
        body.append(f"""<details class="{cls}"><summary><span>{int(row["rank"])}</span>
            <span><strong>{_text(row.description)}</strong><small>{kind} · <b>{state}</b> ·
            Поддержка {int(row.support)}</small></span><span class="series">
            <span data-page="ranking">{_bar(float(row.score), low, high)}</span>
            <span data-page="support" hidden>{_bar(int(row.support), 0, size)}</span>""")
        if events:
            body.append(f"""<span data-page="observed" class="pair" hidden>
                {_bar(int(row.observed), 0, maximum)}{_bar(float(row.expected), 0, maximum)}</span>""")
        body.append("</span></summary><dl>")
        for name, label in _FIELDS.items():
            if name in row and pd.notna(row[name]):
                val = row[name] if name == "feature" else _fmt(row[name])
                if name == "reason" and val == "low_support":
                    val = "Мало наблюдений"
                body.append(f"<div><dt>{label}</dt><dd>{_text(val)}</dd></div>")
        body.append("</dl></details>")
    body.append("""</article></main><footer>Оценки рассчитаны на обучающей выборке.
    Проверьте полезность признаков на отдельном периоде.</footer><script>""")
    body.append(_JS)
    body.append("""const only=document.getElementById('only');
    function filterRows(){
      all('details').forEach(row=>row.hidden=only.checked&&!row.classList.contains('chosen'));
      document.getElementById('none').hidden=!only.checked||!!document.querySelector('.chosen');
    }
    only.addEventListener('change',filterRows);filterRows();</script></body></html>""")
    return "".join(body)
