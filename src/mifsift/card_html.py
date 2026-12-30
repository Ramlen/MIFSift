"""An offline, aggregate-only card per finalist. No dynamic HTML in scripts."""

from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd

from .auto_report import _grid

_STYLE = """<style>
#card-choice{width:100%;max-width:640px;font:inherit;color:#123650;background:white;
padding:9px 13px;border:1px solid #aac2d0;border-radius:7px}
[data-card] .numbers{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:10px}
[data-card] .numbers div{background:#edf5f6;border-radius:8px;padding:12px 14px;font-size:13px;color:#466375}
[data-card] .numbers b{display:block;color:#113e50;font-size:23px;margin-top:3px}
[data-card] .graph{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin:15px 0}
[data-card] .node,[data-card] [data-jump]{border-radius:8px;border:1px solid #bed3de;padding:9px 13px;
font:inherit;max-width:100%;overflow-wrap:anywhere;white-space:normal}
[data-card] .node{background:#193f56;color:white}
[data-card] [data-jump]{background:#e2f5ef;color:#076258;cursor:pointer}
[data-card] .hist{display:grid;grid-template-columns:minmax(72px,1fr) 3fr 1.8fr 56px;gap:12px;
font-size:13px;align-items:center;border-top:1px solid #e6eff2;padding:8px 0;font-variant-numeric:tabular-nums}
[data-card] .hist i{display:block;height:7px;border-radius:2px;margin:2px 0}
[data-card] .key{font-size:13px;color:#466375}
[data-card] h2{overflow-wrap:anywhere}
[data-card] .minis{display:flex;align-items:center;gap:20px;flex-wrap:wrap}
[data-card] .minis figure{margin:0;flex:1;min-width:min(230px,100%)}
[data-card] .columns{display:flex;align-items:end;gap:6px;min-height:84px;font-size:12px}.columns div{text-align:center;flex:1}.columns i{display:block;width:70%;margin:5px auto 0;border-radius:4px 4px 0 0}
[data-card] .minis figcaption{font-size:15px;font-weight:600;color:#18495b}
[data-card] .hist span{overflow-wrap:anywhere}
@media print{[data-card][hidden]{display:block!important}}
</style>"""


def _t(x):
    return escape(str(x), quote=True)


def _fmt(v):
    return "—" if pd.isna(v) or not np.isfinite(v) else f"{v:.5g}"


def _bar(v, color):
    return f'<i style="width:{v * 100:.3f}%;background:{color}"></i>'


def _hist(df):
    negative = df.negative.sum()
    positive = df.positive.sum()
    lines = [
        "<h3>Распределения и частота события</h3>",
        '<p class="key">Доли внутри класса. <b style="color:#426d99">Синий · 0</b> и <b style="color:#087667">зелёный · 1</b>. Справа — доля класса 1 в корзине. Числовые границы указаны сверху.</p>',
    ]
    scale = max(df.negative.max() / negative, df.positive.max() / positive)
    for r in df.itertuples():
        pct = f"{r.rate:.1%}" if np.isfinite(r.rate) else "—"
        lines.append(
            f'<div class="hist"><span>{_t(r.bin)}</span><div>{_bar(r.negative / negative / scale, "#426d99")}{_bar(r.positive / positive / scale, "#087667")}</div><div>{_bar(0 if pd.isna(r.rate) else r.rate, "#bf621e")}</div><b>{pct}</b></div>'
        )
    return (
        "".join(lines)
        + "<details><summary>Частоты, WoE и IV</summary><p>WoE = ln(доля среди событий / доля среди остальных). Для WoE и IV к каждой ячейке добавлено 0,5.</p>"
        + _grid(
            df,
            dict(
                bin="Корзина",
                negative="0",
                positive="1",
                rate="Доля событий",
                woe="WoE",
                iv="Вклад в IV",
            ),
        )
        + "</details>"
    )


def _spark(df):
    lines = ['<h3>Как менялась связь по времени</h3><div class="minis">']
    for col, name in [("mi", "MI, нат"), ("ap", "AP"), ("psi", "PSI")]:
        values = df[col].to_numpy()
        hi = max(1e-10, max((v for v in values if np.isfinite(v)), default=0))
        lines.append(f'<figure><figcaption>{name}</figcaption><div class="columns">')
        for i, v in enumerate(values):
            color = "#809cb5" if i < 2 else "#0a7868"
            height = max(0, 55 * v / hi) if np.isfinite(v) else 0
            txt = f"{v:.3g}" if np.isfinite(v) else "—"
            lines.append(
                f'<div>{txt}<i style="height:{height:.2f}px;background:{color}"></i></div>'
            )
        lines.append("</div></figure>")
    lines.append(
        '</div><p class="key">Первые два блока — поиск, последние два — подбор. Прогноз для AP равен сглаженной доле событий в корзине на поиске. PSI сравнивает блок с поиском. Шкалы графиков различаются.</p>'
    )
    return "".join(lines) + _grid(
        df, dict(block="Блок", rows="Строк", prevalence="Доля событий", ap="AP", mi="MI", psi="PSI")
    )


def cards(fs, contributions=None, costs=None):
    table = fs.passport_
    index = {c: i for i, c in enumerate(table.feature)}
    costs = {} if costs is None else dict(costs)
    if any(c not in index or not np.isfinite(v) or v < 0 for c, v in costs.items()):
        raise ValueError("Supply finite nonnegative microseconds per row for finalists")
    if contributions is not None:
        if (
            not {"feature", "brier_gain", "low", "high", "n", "confidence_level"}
            <= set(contributions)
            or contributions.feature.duplicated().any()
            or set(contributions.feature) - set(index)
        ):
            raise ValueError("Use audit_contributions for these finalists")
        contributions = contributions.set_index("feature")
    out = [
        _STYLE,
        '<article><label for="card-choice">Признак</label> &nbsp; <select id="card-choice">',
    ]
    out.extend(f'<option value="{i}">{_t(c)}</option>' for c, i in index.items())
    out.append("</select></article>")
    for i, r in enumerate(table.itertuples()):
        hidden = " hidden" if i else ""
        out.append(
            f'<article data-card="{i}"{hidden}><p class="key">{"В наборе" if r.selected else "Исключён"} · {_t(r.family)} · {_t(r.dtype)}</p><h2>{_t(r.feature)}</h2>'
        )
        out.append(
            f"<p>Источник · {_t(', '.join(map(str, r.sources)))}<br>Расчёт · {_t(r.formula)}</p>"
        )
        stats = [
            ("Пропуски", f"{r.missing_rate:.2%}"),
            ("MI, нат", _fmt(r.mi)),
            ("Условная MI", _fmt(r.conditional_mi)),
            ("IV", _fmt(getattr(r, "iv", np.nan))),
            (
                "Вклад в макро AP" if fs.audit_.iloc[0].metric == "macro_ap" else "Вклад в AP",
                _fmt(r.loco),
            ),
        ]
        out.append(
            '<div class="numbers">'
            + "".join(f"<div>{a}<b>{b}</b></div>" for a, b in stats)
            + "</div>"
        )
        notes = []
        if r.status in ("stable", "emerging", "fading", "reversed", "limited"):
            notes.append(
                {
                    "stable": "Связь воспроизводится в нескольких блоках.",
                    "emerging": "Связь появилась недавно. Проверьте следующий период.",
                    "fading": "На подборе связь ослабла.",
                    "reversed": "Направление сменилось. Сравните горизонты обучения.",
                    "limited": "Редких событий мало для проверки устойчивости.",
                }[r.status]
            )
        if pd.notna(r.loco):
            notes.append(f"Удаление поля изменило AP на подборе на {-r.loco:+.5f}.")
        else:
            notes.append("Вклад отдельного поля не измерен.")
        if r.strength >= 0.9:
            notes.append("Близкая зависимость с другим финалистом. Проверьте избыточность.")
        if r.missing_rate > 0:
            notes.append("Нужна обработка пропусков.")
        out.append("<p>" + " ".join(notes) + "</p>")
        if r.feature in costs:
            out.append(f"<p>Заданная стоимость расчёта · {costs[r.feature]:.4g} мкс/строку.</p>")
        else:
            out.append(
                "<p class='key'>Стоимость применения не задана. Время подбора семейства не оценивает задержку на новой операции.</p>"
            )
        if contributions is not None and r.feature in contributions.index:
            a = contributions.loc[r.feature]
            ci = (
                f" Интервал {a.confidence_level:.1%} от {a.low:.5g} до {a.high:.5g}."
                if pd.notna(a.low)
                else ""
            )
            out.append(
                f"<p>Внешний аудит · выигрыш по Brier {a.brier_gain:.5g} на {int(a.n)} строках.{ci}</p>"
            )
        neighbors = []
        if r.nearest in index:
            neighbors.append((r.nearest, r.association, r.strength))
        neighbors.extend(
            (u.feature, u.association, u.strength)
            for u in table.itertuples()
            if u.nearest == r.feature and u.feature != r.nearest
        )
        if neighbors:
            out.append(
                f'<h3>Ближайшие связи</h3><div class="graph"><span class="node">{_t(r.feature)}</span>'
            )
            for c, method, value in neighbors:
                out.append(
                    f'<span>⟷ {_t(method)} · {_fmt(value)}</span><button data-jump="{index[c]}">{_t(c)}</button>'
                )
            out.append("</div>")
        if hasattr(fs, "profile_bins_") and len(fs.profile_bins_):
            out.append(_hist(fs.profile_bins_[fs.profile_bins_.feature == r.feature]))
            out.append(_spark(fs.profile_periods_[fs.profile_periods_.feature == r.feature]))
        else:
            out.append(
                "<p>Графики требуют двух классов, четырёх периодов, включённой проверки и выборки без весов.</p>"
            )
        out.append("</article>")
    return "".join(out)
