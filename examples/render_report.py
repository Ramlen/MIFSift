"""Offline HTML view of two actual runs of examples/report.py. No server or JS needed."""

from html import escape
from pathlib import Path

from report import dataset, example

from mifsift import __version__

METHODS = {
    "raw_roc_auc": (
        "ROC-AUC по признаку",
        "У age_days выше риск при меньшем значении. Из двух направлений выбирается лучшее. Двусторонний тест Манна–Уитни учитывает этот выбор.",
    ),
    "raw_ap": (
        "Average Precision по признаку",
        "При доле событий 1,52% у age_days средняя точность достигает 6,34%. В каждом повторе нулевого бутстрепа заново выбирается направление.",
    ),
    "raw_pr_auc": (
        "Площадь под PR-кривой",
        "У двоичного known_copy всего два уровня. Прямые между точками кривой дают большую площадь даже под нулевой гипотезой. Проверьте AP и q-value.",
    ),
    "mi": (
        "Условная взаимная информация",
        "После учёта known признак age_days объясняет около 7,5% оставшейся энтропии с поправкой на случайность. Копия known больше ничего не объясняет.",
    ),
    "newton": (
        "Снижение log-loss",
        "Поправка к замороженным логитам проверена на трёх фолдах. Для velocity и age_days выигрыш положителен, у noise потеря растёт.",
    ),
}
REASONS = {
    "selected": "Выбран",
    "fdr": "Выше порога q",
    "redundant": "Дубликат",
    "below_threshold": "Ниже порога",
    "no_lift": "Нет выигрыша",
}
STYLES = """
:root{color-scheme:light;--green:#006456;--ink:#172e3c;--rule:#d8e2e4}
*{box-sizing:border-box} body{margin:0 auto;padding:38px 28px 60px;max-width:1220px;font:15px/1.5 system-ui,sans-serif;color:var(--ink);background:#fafcfb}
header{margin-bottom:20px} header b{color:var(--green);font-size:13px;letter-spacing:1.6px}
h1{font-size:clamp(26px,4vw,36px);line-height:1.15;letter-spacing:-.03em;margin:10px 0}
h2{font-size:20px;letter-spacing:-.02em;line-height:1.2;margin:0 0 8px} h2 small{font:13px monospace;color:#526777;margin-left:10px}p{margin:6px 0 12px;color:#405868;max-width:95ch}
input{accent-color:var(--green);margin-left:0}label{display:inline-block;margin:4px 24px 4px 2px;cursor:pointer;font-size:14px;font-weight:600}
section{padding:24px 0 8px;border-top:1px solid #aebfc2;margin-top:22px;scroll-margin-top:12px}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;background:white;white-space:nowrap}
td,th{padding:11px 12px;border-bottom:1px solid var(--rule);text-align:right}th{font-size:12px;background:#edf3f2;color:#335052}td:first-child,th:first-child,td:nth-child(2),th:nth-child(2),td:last-child,th:last-child{text-align:left}
td:nth-child(2){font:14px ui-monospace,monospace;font-weight:600}td strong,.yes{color:var(--green);font-weight:700}
.no{color:#87512a}td small{font-size:12px;color:#526777}article{margin-top:24px;background:#e6f4f0;border-left:3px solid var(--green);padding:16px 20px}
article p{margin:5px 0}main{margin-top:16px}footer{margin-top:26px;font-size:13px;color:#526777}
#strict:checked~main .before,#strict:not(:checked)~main .after,#stats:not(:checked)~main .infer,
#only:checked~#strict:checked~main tr.reject,#only:checked~#strict:not(:checked)~main tr.base-reject{display:none}
@media(max-width:680px){body{padding:24px 14px}td,th{padding:9px 10px}h2 small{display:block;margin:6px 0}label{margin-right:12px}}
@media print{body{padding:0}section{break-inside:avoid}label,input{display:none}td,th{padding:5px;font-size:10px}}
"""


def number(x):
    return (f"{x:.3g}" if 0 < abs(x) < 0.001 else f"{x:.5f}").replace(".", ",")


def decision(r, mode):
    state = "yes" if r.selected else "no"
    return (
        f'<span class="{mode} {state}" title="{r.reason}">{REASONS.get(r.reason, r.reason)}</span>'
    )


def table(name, rows, plain):
    raw = name.startswith("raw_")
    head = "<th>По x</th><th>По −x</th><th>Риск выше</th>" if raw else ""
    body = []
    for r in rows.itertuples():
        b = plain.loc[(name, r.feature)]
        classes = ("reject " if not r.selected else "") + ("base-reject" if not b.selected else "")
        direction = ""
        if raw:
            side = {"lower": "при меньшем x", "higher": "при большем x", "tie": "одинаково"}[
                r.direction
            ]
            direction = f"<td>{number(r.score_up)}</td><td>{number(r.score_down)}</td><td><small>{side}</small></td>"
        body.append(f"""<tr class="{classes}"><td>{r.rank}</td><td>{escape(r.feature)}</td>{direction}
        <td><strong>{number(r.score)}</strong></td>
        <td class="infer" title="{r.ci_method}">[{number(r.ci_low)} · {number(r.ci_high)}]</td>
        <td class="infer" title="{r.p_method}">{number(r.p_value)}</td><td class="infer">{number(r.q_value)}</td>
        <td>{decision(r, "after")}{decision(b, "before")}</td></tr>""")
    title, note = METHODS[name]
    return f"""<section><h2>{title}<small>{name}</small></h2><p>{note}</p>
    <div class="scroll"><table><thead><tr><th>№</th><th>Признак</th>{head}<th>Score</th>
    <th class="infer">95% ДИ</th><th class="infer">p-value</th><th class="infer">q-value</th><th>Решение</th></tr></thead>
    <tbody>{"".join(body)}</tbody></table></div></section>"""


def render():
    report = example()
    plain = example(filter_by_q=False, p_value=False).set_index(["method", "feature"])
    df = dataset()
    tables = "".join(table(n, g, plain) for n, g in report.groupby("method", sort=False))
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>MIFSift · Пример отбора признаков</title><style>{STYLES}</style>
    <body><header><b>MIFSIFT / {__version__}</b><h1>Какие признаки добавляют информацию о риске?</h1>
    <p>Синтетическая выборка · {len(df):,} строк · {df.fraud.sum()} событий · 4 кандидата · 5 методов</p></header>
    <input id="only" type="checkbox"><label for="only">Только выбранные</label>
    <input id="strict" type="checkbox" checked><label for="strict">Фильтр q ≤ 0,05</label>
    <input id="stats" type="checkbox" checked><label for="stats">Показать p, q и интервалы</label>
    <main><article><strong>Как читать отчёт</strong><p>Первые три таблицы показывают самостоятельную связь с событием. Две последние проверяют, что остаётся после учёта известной информации.</p>
    <p>Условная MI и снижение log-loss подтверждают вклад velocity и age_days. Проверить их вместе нужно на следующем периоде.</p></article>
    {tables}</main><footer>Пример из examples/report.py. Переключатели меняют представление готовых расчётов. Скрытие статистики не меняет решения.
    Коррекция Бенджамини–Хохберга применяется внутри каждого метода. Для бутстрепа использовано 499 повторов.
    Интервалы относятся к отдельным оценкам. Это демонстрация на искусственных данных.</footer></body></html>""".replace(
        "6,000 строк", "6 000 строк"
    )


if __name__ == "__main__":
    Path(__file__).with_name("report.html").write_text(render(), encoding="utf-8")
