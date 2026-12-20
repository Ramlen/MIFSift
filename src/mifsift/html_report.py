"""Offline HTML assembled from escaped aggregate tables and embedded SVG figures."""

from __future__ import annotations

from base64 import b64encode
from html import escape
from io import BytesIO

import numpy as np
import pandas as pd

_CSS = """
:root{color-scheme:light;--ink:#142e43;--muted:#516678;--teal:#00786d;--rule:#dbe4ed;--blue:#314f8b}
*{box-sizing:border-box}body{margin:0;color:var(--ink);font:15px/1.53 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:#f2f6f9}
main,header>div,nav>div,footer{max-width:1180px;padding:0 28px;margin:auto}
header{background:#102e43;color:#fff;border-top:5px solid #19b6a2}
header>div{padding-top:27px;padding-bottom:29px}
.brand{font-size:13px;font-weight:700;letter-spacing:1.9px;color:#84e3d2;display:flex;align-items:center;gap:12px}
.brand i{width:24px;height:20px;display:inline-block;background:linear-gradient(to right,#73dac7 23%,transparent 23% 38%,#73dac7 38% 61%,transparent 61% 76%,#73dac7 76%);clip-path:polygon(0 60%,38% 60%,38% 26%,76% 26%,76% 0,100% 0,100% 100%,0 100%)}
h1{font-size:clamp(25px,3vw,36px);line-height:1.2;letter-spacing:-.7px;margin:17px 0 11px}h2{font-size:19px;margin:0 0 12px}
h3{margin:0 0 10px;font-size:16px}p{margin:8px 0}header p{color:#cedce6}
.summary{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:18px;margin-top:24px}
.summary>div{border-left:2px solid #487080;padding-left:14px;min-width:0}
.summary b{font-size:25px;display:block;font-weight:650;font-variant-numeric:tabular-nums}
.summary span{color:#c6d9e3;font-size:13px}.good{color:#80ead6}.loss{color:#ffc49c}
nav{background:#fff;border-bottom:1px solid var(--rule);position:sticky;top:0;z-index:5}
nav>div{display:flex;gap:26px;overflow-x:auto}
button,select{font:inherit;color:inherit;cursor:pointer;background:#fff}
button{border:0;font-size:14px;font-weight:600}
nav button{white-space:nowrap;padding:16px 2px 13px;border-bottom:3px solid transparent;color:var(--muted)}
nav button[aria-pressed=true]{color:var(--teal);border-color:var(--teal)}
main{padding-top:23px}
article,.picker,.notice{border:1px solid var(--rule);border-radius:14px;background:white;padding:22px;margin-bottom:18px;min-width:0}
.notice{background:#e5f4f1;border-color:#cbe6df;color:#174e48}
.notice.warn{background:#fff5e7;border-color:#f2dec5;color:#75421e}
.notice b{font-size:16px}.notice p{margin:4px 0 0}
.picker{display:flex;align-items:center;gap:14px;flex-wrap:wrap;padding:16px 20px}
select{max-width:100%;border:1px solid #aebfcc;border-radius:8px;padding:7px 30px 7px 12px;font-weight:600}
label{color:var(--muted);font-size:14px}
img{display:block;width:100%;height:auto;max-width:1040px;margin:0 auto}
figure{margin:0;overflow:auto}figcaption{display:flex;justify-content:space-between;align-items:baseline;color:var(--muted);font-size:13px;margin-top:13px;gap:14px}
button.dl{color:var(--teal);padding:4px 0;white-space:nowrap;font-size:13px}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px;white-space:nowrap}
td,th{padding:10px 12px;text-align:right;border-bottom:1px solid #e6edf2}
tr:last-child td{border-bottom:0}th{background:#f2f6fa;font-size:12px;letter-spacing:.1px;color:#465c71}
td:first-child,th:first-child{text-align:left}td:first-child{font-weight:600}tr.ok{background:#ecf8f5}tr.ok td:first-child{color:#006d63}
tbody tr:hover{background:#f0f5ff}td button{color:var(--blue);background:transparent;text-decoration:underline;text-underline-offset:3px;padding:0}
.small,footer{font-size:13px;color:var(--muted)}footer{padding-top:2px;padding-bottom:32px}
[hidden]{display:none!important}.sub{color:var(--muted);margin:0 0 15px}
@media(max-width:680px){main,header>div,nav>div,footer{padding-left:14px;padding-right:14px}
article,.picker,.notice{padding:13px}.summary{grid-template-columns:1fr 1fr}.summary b{font-size:21px}
nav>div{gap:20px}figure img{min-width:650px}figcaption{font-size:12px}th,td{padding:8px}}
@media print{body{background:white}nav,.dl,.picker,footer{display:none!important}article{break-inside:avoid}
header{background:#fff;color:var(--ink)}.summary span,.summary b,header p,.brand{color:var(--ink)}}
"""
_JS = """
const all = sel => Array.from(document.querySelectorAll(sel));
function tab(name) {
  all('[data-tab]').forEach(x=>x.setAttribute('aria-pressed',String(x.dataset.tab===name)));
  all('[data-page]').forEach(x=>x.hidden=x.dataset.page!==name);
}
function pick(box) {
  const name=box.id;
  all('[data-choice="'+name+'"]').forEach(el=>el.hidden=el.dataset.index!==box.value);
}
all('[data-tab]').forEach(x=>x.addEventListener('click',()=>tab(x.dataset.tab)));
all('select').forEach(box=>{box.addEventListener('change',()=>pick(box));pick(box)});
all('[data-card]').forEach(x=>x.addEventListener('click',()=>{
  const box=document.getElementById('feature');
  box.value=x.dataset.card;pick(box);tab('profiles');
  window.scrollTo({top:document.querySelector('nav').offsetTop,behavior:'smooth'});
}));
all('.dl').forEach((button,i)=>button.addEventListener('click',()=>{
  const a=document.createElement('a');
  a.href=button.closest('article').querySelector('img').src;
  a.download='mifsift-'+(i+1)+'.svg';a.click();
}));
"""

_REASONS = {
    "recommended": "Включён",
    "not_confirmed": "Не подтверждён",
    "target_proxy": "Возможная копия цели",
    "unstable": "Нестабилен",
    "no_support": "Нет поддержки",
    "not_retained": "Не вошёл",
    "outside_search": "Вне поиска",
    "duplicate": "Дубликат",
    "below_min_gain": "Малый вклад",
    "unordered_category": "Нет порядка",
    "constant": "Константа",
    "selected": "Выбран",
    "below_threshold": "Ниже порога",
    "outside_top_k": "Вне топа",
    "no_lift": "Нет выигрыша",
    "redundant": "Повтор",
    "fdr": "Выше порога q",
    "calibration_only": "Только калибровка",
    "diagnostic_only": "Диагностика",
    "batch_no_gain": "Нет выигрыша набора",
    "no_test": "Нет проверки",
}


def _text(x):
    return escape(str(x), quote=True)


def _fmt(x):
    if x is None or pd.isna(x):
        return "—"
    if isinstance(x, (float, np.floating)):
        return f"{x:.5g}" if x != 0 else "0"
    if isinstance(x, (bool, np.bool_)):
        return "Да" if x else "Нет"
    return _REASONS.get(str(x), str(x))


def _table(data, fields, links=None, highlight=None):
    columns = [(k, v) for k, v in fields if k in data and data[k].notna().any()]
    head = "".join(f"<th>{_text(v)}</th>" for _, v in columns)
    rows = []
    for _, row in data.iterrows():
        cells = []
        for key, _ in columns:
            x = row[key]
            if key in ("feature", "label", "method", "metric"):
                value = _text(x)
            elif key == "features":
                value = _text(", ".join(map(str, x)) or "∅")
            else:
                value = _text(_fmt(x))
            if key == "feature" and links and x in links:
                value = f'<button data-card="{links[x]}">{value}</button>'
            cells.append("<td>" + value + "</td>")
        cls = ' class="ok"' if highlight and bool(row.get(highlight, False)) else ""
        rows.append(f"<tr{cls}>" + "".join(cells) + "</tr>")
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def _chart(v, chart, caption, **kwargs):
    fig = v.plot(chart, **kwargs)
    from .plots import save_figure

    buf = BytesIO()
    save_figure(fig, buf, "svg")
    svg = b64encode(buf.getvalue()).decode("ascii")
    fig.clear()
    return f"""<article><figure><img alt="{_text(caption)}" src="data:image/svg+xml;base64,{svg}"></figure>
    <figcaption><span>{_text(caption)}</span><button class="dl">Скачать SVG ↓</button></figcaption></article>"""


def _picker(key, label, names):
    options = "".join(f'<option value="{i}">{_text(x)}</option>' for i, x in enumerate(names))
    return f'<div class="picker"><label for="{key}">{label}</label><select id="{key}">{options}</select></div>'


def _panel(name, idx, body):
    hidden = " hidden" if idx else ""
    return f'<div data-choice="{name}" data-index="{idx}"{hidden}>{body}</div>'


def _encoder_details(group):
    if "encoder_by_fold" not in group:
        return ""
    records = []
    for _, row in group.iterrows():
        if not isinstance(row.encoder_by_fold, tuple):
            continue
        diagnostics = row.get("encoder_validation")
        for fold, winner in enumerate(row.encoder_by_fold, 1):
            detail = diagnostics[fold - 1] if isinstance(diagnostics, tuple) else {}
            metric = detail.get("metric_name", detail.get("metric", "—"))
            if "fallback" in detail:
                metric = "Мало событий"
            records.append(
                dict(
                    method=row.method,
                    fold=fold,
                    winner=winner,
                    metric=metric,
                    **detail.get("scores", {}),
                )
            )
    if not records:
        return ""
    comparison = _table(
        pd.DataFrame(records),
        [
            ("method", "Модель"),
            ("fold", "Окно"),
            ("winner", "Выбор"),
            ("metric", "Метрика"),
            ("native", "Native"),
            ("onehot", "One-hot"),
            ("frequency", "Частота"),
            ("ordered", "По порядку"),
        ],
    )
    return f'<article><h2>Кодирование по окнам</h2><p class="sub">Сравнение на внутренней проверке обучающей части каждого окна.</p>{comparison}</article>'


def _feature_panels(v):
    parts = [_picker("feature", "Признак", v.profiles)]
    for i, (name, p) in enumerate(v.profiles.items()):
        group = v.report.loc[v.report.feature == name]
        rows = _table(
            group,
            [
                ("method", "Метод"),
                ("rank", "Место"),
                ("score", "Оценка"),
                ("metric_name", "Функция"),
                ("greater_is_better", "Больше лучше"),
                ("base_custom", "Сравнение"),
                ("custom", "Значение"),
                ("encoder", "Кодирование"),
                ("p_value", "p"),
                ("q_value", "q"),
                ("reason", "Решение"),
            ],
            highlight="selected",
        )
        detail = f"Уровней без пропусков — {p.levels}. " if p.levels is not None else ""
        body = _chart(
            v,
            "profile",
            detail + "Пунктир показывает общую долю событий. Интервалы описывают отдельные группы.",
            feature=name,
        )
        summary = _table(
            p.distribution,
            [
                ("label", "Группа"),
                ("count", "Строки"),
                ("events", "События"),
                ("share", "Доля строк"),
                ("rate", "Частота"),
                ("ci_low", "Низ 95%"),
                ("ci_high", "Верх 95%"),
            ],
        )
        body += f"<article><h2>Состав групп</h2>{summary}</article>"
        if p.curves is not None:
            body += _chart(
                v,
                "curves",
                "Площади посчитаны по всем порогам. Для графика число точек ограничено.",
                feature=name,
            )
        else:
            body += '<div class="notice">Для неупорядоченной категории или константы прямые ROC и PR не строятся.</div>'
        body += f"<article><h2>Проверки признака</h2>{rows}</article>"
        body += _encoder_details(group)
        parts.append(_panel("feature", i, body))
    return "".join(parts)


def _method_panels(v, links):
    groups = v.report.groupby("method", sort=False)
    parts = [_picker("method", "Метод отбора", groups.groups)]
    for i, (name, g) in enumerate(groups):
        body = _chart(
            v,
            "scores",
            "Шкала относится только к выбранному методу. Зелёным отмечены прошедшие отбор.",
            method=name,
        )
        rows = _table(
            g,
            [
                ("feature", "Признак"),
                ("rank", "Место"),
                ("score", "Оценка"),
                ("metric_name", "Функция"),
                ("greater_is_better", "Больше лучше"),
                ("base_custom", "Сравнение"),
                ("custom", "Значение"),
                ("encoder", "Кодирование"),
                ("ci_low", "Низ ДИ"),
                ("ci_high", "Верх ДИ"),
                ("p_value", "p"),
                ("q_value", "q"),
                ("reason", "Решение"),
            ],
            links,
            highlight="selected",
        )
        body += f"<article><h2>Результаты метода</h2>{rows}</article>"
        parts.append(_panel("method", i, body))
    return "".join(parts)


def render(v):
    from . import __version__

    links = {c: i for i, c in enumerate(v.profiles)}
    meta = [
        (
            "Методов",
            str(
                v.report.method.nunique()
                or len(v.report.attrs.get("mifsift", {}).get("methods", ()))
            ),
            "",
        ),
        ("Признаков на экране", str(len(v.ranking)), ""),
    ]
    if v.n_screen is not None:
        meta.append(("Строк при отборе", f"{v.n_screen:,}".replace(",", " "), ""))
    if v.prevalence is not None:
        meta.append(("Событий при отборе", f"{v.prevalence:.2%}", ""))
    notice = ""
    candidates = v.ranking
    if v.audit is not None:
        row = v.audit.iloc[0]
        meta.append(
            (
                f"Прирост {row.get('metric_name', row.metric.upper())} на контроле",
                f"{row.gain:+.5f}",
                "good" if row.gain > 0 else "loss",
            )
        )
        chosen = ", ".join(str(x) for x in row.features)
        status = {
            "empty": "Ни один набор не прошёл отбор.",
            "improved": "На контроле метрика улучшилась.",
            "no_gain": "На контроле выигрыш не подтвердился.",
        }[row.status]
        message = f"Рекомендованы — {_text(chosen)}" if chosen else "Сохранить базовую модель"
        if v._unconfirmed:
            message = f"Проверены — {_text(chosen)}" if chosen else "Сохранить базовую модель"
            status = (
                "Быстрый отбор вернул пустой список, поскольку на контроле нет прироста."
                if row.status == "no_gain"
                else (
                    "Быстрый отбор вернул пустой список, поскольку AP не выросла относительно исходного скора."
                    if row.metric == "ap"
                    else "Быстрый отбор не подтвердил улучшение относительно исходного скора."
                )
                if row.get("gain_vs_frozen", 1) <= 0
                else "Недостаточно контрольных блоков с обоими классами. Быстрый отбор вернул пустой список."
                if row.get("quick_reason") == "insufficient_blocks"
                else "Прирост метрики недостаточно устойчив по контрольным блокам. Быстрый отбор вернул пустой список."
            )
            if row.get("fallback", False):
                message = f"Предварительный набор — {_text(chosen)}"
                status = (
                    "Прирост не подтверждён. Набор возвращён с предупреждением. "
                    "Проверьте его на новых данных перед использованием."
                )
            elif not row.get("quick", False):
                status = (
                    "Прирост относительно исходного скора не подтверждён."
                    if row.get("gain_vs_frozen", 1) <= 0
                    else "На контроле выигрыш не подтвердился."
                )
            candidates = v.ranking.copy()
            candidates.loc[candidates.recommended, "decision"] = "not_confirmed"
        warn = "" if row.status == "improved" and not v._unconfirmed else " warn"
        notice = f'<div class="notice{warn}"><b>{message}</b><p>{status} Модель — {_text(row.model)}. Событий на контроле — {int(row.positives)}.</p></div>'
    cards = "".join(
        f'<div><span>{_text(k)}</span><b class="{color}">{_text(val)}</b></div>'
        for k, val, color in meta
    )
    ranking = _table(
        candidates,
        [
            ("feature", "Признак"),
            ("rank", "Место"),
            ("combined_rank", "Общий ранг"),
            ("combined_score", "Общая оценка"),
            ("support", "Поддержка"),
            ("loss_if_removed", "Вклад"),
            ("decision", "Решение"),
        ]
        if v.audit is not None
        else [
            ("feature", "Признак"),
            ("combined_rank", "Общий ранг"),
            ("combined_score", "Общая оценка"),
            ("family_support", "Семейства"),
            ("support", "Поддержка"),
        ]
        if "combined_rank" in v.ranking
        else [
            ("feature", "Признак"),
            ("rank", "Место"),
            ("score", "Оценка"),
            ("reason", "Решение"),
        ],
        links,
        "recommended" if v.audit is not None and not v._unconfirmed else None,
    )
    lead = (
        "Нажмите на имя признака, чтобы открыть его карточку."
        if links
        else "Передайте исходные данные в visualize для карточек признаков."
    )
    if v.ranking.empty:
        summary = notice + (
            "<article><h2>Нет признаков для отображения</h2>"
            "<p>Для просмотра всех оценок повторите отбор с <code>selected_only=False</code>.</p></article>"
        )
    else:
        summary = (
            notice + f'<article><h2>Кандидаты</h2><p class="sub">{lead}</p>{ranking}</article>'
        )
        summary += _chart(v, "ranking", "Баллы помогают сравнить кандидатов внутри этого запуска.")
    if v.report.method.nunique() > 1:
        summary += _chart(
            v, "agreement", "Прочерк также возможен, если часть строк скрыта фильтром вывода."
        )
    pages = {"summary": ("Обзор", summary)}
    if v.audit is not None:
        check = _chart(
            v,
            "audit",
            "Оценка на отдельной выборке после фиксации набора. Прирост учитывает направление метрики.",
        )
        stats = _table(
            v.audit,
            [
                ("model", "Модель"),
                ("winner", "Победитель"),
                ("budget", "Лимит методов"),
                ("n_eliminated", "Выбыло"),
                ("time_windows", "Окон"),
                ("metric", "Метрика"),
                ("metric_name", "Функция"),
                ("greater_is_better", "Больше лучше"),
                ("baseline", "База"),
                ("score", "Итог"),
                ("gain", "Прирост"),
                ("ci_low", "Низ ДИ"),
                ("ci_high", "Верх ДИ"),
                ("p_value", "p"),
                ("gain_vs_frozen", "К исходному скору"),
                ("quick_margin", "Запас прироста"),
            ],
        )
        extra = ""
        if isinstance(row.get("encoders"), dict):
            selected = ", ".join(
                f"{_text(col)} — {_text(code)}" for col, code in row.encoders.items()
            )
            extra = f'<p class="small">Кодирование при итоговом обучении · {selected}</p>'
        check += f"<article><h2>Контрольный период</h2>{stats}{extra}</article>"
        if row.get("strategy") in ("tournament", "auto") and row.get("quick"):
            note = (
                "Быстрый турнир. Каждый метод предлагает один набор на первом периоде. "
                "Совпадающие наборы проверяются один раз."
            )
        elif row.get("strategy") in ("tournament", "conditional_tournament"):
            note = "Турнир на прошлых окнах. Для финалистов наборы пересчитаны на всей истории до контроля."
            if row.get("strategy") == "conditional_tournament":
                note += " Для каждого метода сравнивались размеры добавки к базе."
            if row.get("n_eliminated"):
                note += " Выбывшие методы оценены только на ранних окнах. Их баллы несопоставимы с итогами финалистов."
        else:
            note = "Подбор наборов на втором периоде. Эти оценки зависят от поиска."
        check += _chart(v, "methods", note)
        overview = _table(
            v.overview,
            [
                ("method", "Метод"),
                ("time_windows", "Окон"),
                ("eliminated_after", "Выбыл после окна"),
                ("prefix", "Лимит признаков"),
                ("features", "Набор"),
                ("size", "Размер"),
                ("score", "Значение"),
                ("gain", "Прирост"),
            ],
        )
        check += f"<article><h2>Проверенные предложения</h2>{overview}</article>"
        pages["validation"] = ("Наборы и контроль", check)
    if not v.report.empty:
        pages["methods"] = ("По методам", _method_panels(v, links))
    if links:
        pages["profiles"] = ("Карточки признаков", _feature_panels(v))
    menu = "".join(
        f'<button data-tab="{key}" aria-pressed="{str(key == "summary").lower()}">{name}</button>'
        for key, (name, _) in pages.items()
    )
    content = "".join(
        f'<section data-page="{key}"{"" if key == "summary" else " hidden"}>{body}</section>'
        for key, (_, body) in pages.items()
    )
    subtitle = (
        "Отбор, сравнение наборов и независимый контроль"
        if v.audit is not None
        else "Результаты первичного отбора"
    )
    note = (
        "Значения категорий скрыты."
        if v.masked
        else "Значения категорий показаны как в исходных данных."
    )
    if not any(p.kind == "categorical" for p in v.profiles.values()):
        note = ""
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
    <title>{_text(v.title)} · MIFSift</title><style>{_CSS}</style></head>
    <body><header><div><div class="brand"><i></i>MIFSIFT &nbsp; / &nbsp; {__version__}</div>
    <h1>{_text(v.title)}</h1><p>{subtitle}</p><div class="summary">{cards}</div></div></header>
    <nav aria-label="Разделы"><div>{menu}</div></nav><main>{content}</main>
    <footer>Графики рассчитаны локально. {note} Для карточек использованы только строки первичного отбора.</footer>
    <script>{_JS}</script></body></html>"""
