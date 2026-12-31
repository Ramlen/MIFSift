"""Build the offline API reference from the imported MIFSift source tree."""

import argparse
import re
from html import escape
from pathlib import Path

from automatic import GROUP as AUTO
from file_io import GROUP as FLOW
from generation import GROUP as DISCOVERY
from history import GROUP as HISTORY
from intelligence import GROUP as INTEL
from pages import CONFIG, METHODS, build_pages

import mifsift as ms

HERE = Path(__file__).parent
VERSION = ms.__version__
ROUTES = [
    (
        "generate_features",
        "Хочу создать признаки из таблицы",
        "Получить формулы и расстояния до более ранних примеров разных классов.",
    ),
    (
        "prune_redundancy",
        "Есть похожие признаки",
        "Найти связанные поля и проверить, как их исключение влияет на модель.",
    ),
    (
        "auto_select",
        "Нужен полный автомат",
        "Распознать данные, выбрать набор и получить отчёт по одному уровню усилий.",
    ),
    (
        "AutoSelector",
        "Нужен готовый трансформер",
        "Обучить отбор внутри Pipeline и применять формулы на новых строках.",
    ),
    (
        "OperatingPolicy",
        "Выбрать признаки под лимит FPR",
        "Сравнить наборы по полноте и расходам на двух блоках подбора.",
    ),
    (
        "optimize_cutoff",
        "Подобрать порог",
        "Сопоставить расходы за проверки и ошибки и оценить экономию на новом периоде.",
    ),
    (
        "diagnose_drift",
        "Проверить дрейф FPR и полноты",
        "Оценить, хватит ли обновления порога или потребуется проверить модель.",
    ),
    (
        "streaming",
        "Потоковая обработка",
        "Оценить колонки на всех строках или применить обученный отбор порциями.",
    ),
    (
        "s3",
        "Подключение и авторизация в S3",
        "Прочитать объект через роль, профиль AWS или клиент boto3 со своим адресом.",
    ),
    (
        "discover_states",
        "Ищу скрытые режимы",
        "Сравнить марковские переходы, состояния и числовые фрагменты.",
    ),
    (
        "discover_graphs",
        "Ищу связи объектов",
        "Выбрать временные пути и проверить распространение риска.",
    ),
    (
        "select",
        "Есть таблица признаков",
        "Получить рейтинг готовых колонок, интервалы и причины отказа.",
    ),
    (
        "select_sequences",
        "Есть история событий",
        "Построить признаки из журнала операций или массивов в ячейках.",
    ),
    (
        "discover_rules",
        "Нужны правила",
        "Найти сочетания условий и проверить, где модель недооценивает риск.",
    ),
    (
        "discover_sequences",
        "Нужны цепочки и интервалы",
        "Найти порядок событий или подобрать обе границы окна.",
    ),
    (
        "quick_select",
        "Нужен быстрый отбор",
        "Получить решение по AP или своей метрике и проверить его статус.",
    ),
    (
        "segments",
        "Нужен срез по категории",
        "Сравнить каналы, валюты и их сочетания в истории клиента.",
    ),
    ("recommend", "У меня есть модель", "Сравнить наборы поверх базы на независимой части данных."),
    (
        "SequenceSelector",
        "У меня новый период",
        "Восстановить выбранные признаки по истории без повторного отбора.",
    ),
    ("MIFSiftSelector", "Я строю Pipeline", "Повторять отбор внутри каждой обучающей части."),
    ("visualize", "Мне нужны графики", "Создать карточки признаков, HTML или фигуру для ноутбука."),
]

SHORTCUTS = {
    "BatchSource": [
        ("s3", "Подключение и авторизация в S3"),
        ("streaming", "Потоковая обработка"),
    ],
    "select_stream": [
        ("streaming", "Обработка по частям"),
        ("BatchSource", "Источник данных"),
        ("s3", "Настройка S3"),
    ],
    "AutoSelector.transform_batches": [
        ("streaming", "Пример с файлами"),
        ("AutoSelector.checkpoint_status", "Состояние обработки"),
    ],
    "select": [
        ("METHODS", "Все методы"),
        ("report", "Поля отчёта"),
        ("select_sequences", "Перейти к истории событий"),
    ],
    "select_sequences": [
        ("sequence_data", "Формат данных"),
        ("segments", "Сегменты"),
        ("sequence_report", "Поля отчёта"),
        ("SequenceSelector", "Применить к новым данным"),
        ("select", "Готовые признаки"),
    ],
    "SequenceSelector": [
        ("select_sequences", "Отбор по истории"),
        ("SequenceSelector.transform", "Передать контекст"),
        ("MIFSiftSelector", "Отбор готовых колонок"),
    ],
    "MIFSiftSelector": [
        ("select", "Табличный отбор"),
        ("SequenceSelector", "Признаки из истории"),
    ],
    "segments": [
        ("segment_window", "Как выбрать окно"),
        ("same_as_current", "Текущий ключ"),
        ("select_sequences", "Все параметры"),
    ],
}


def inline(text):
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", escape(text))


def code(value):
    return f"<pre><code>{escape(value)}</code></pre>"


def mdcode(value):
    return f"```python\n{value}\n```"


def render_page(p, names):
    tag = escape(p.name)
    subtitle = (
        p.title
        if p.key != "start"
        and p.group not in ("Как читать результат", "Руководства")
        and p.title != "Практика"
        else ""
    )
    title = p.title if p.key == "start" else p.name
    html = [
        f'<article id="{p.key}" data-group="{p.group}" data-name="{tag}"><div class="paper"><div class="crumb">{p.group}</div><h1>{escape(title)}</h1>'
    ]
    md = [f'<a id="{p.key}"></a>', f"## {title}", "[К оглавлению](#contents)"]
    toc = []

    def heading(text, anchor=None):
        target = p.key + "--" + (anchor or str(len(toc) + 1))
        toc.append(f'<a href="#{target}">{escape(text)}</a>')
        html.append(f'<h2 id="{target}">{escape(text)}</h2>')
        md.append("### " + text)

    def table(headers, rows):
        buf = [
            '<div class="table"><table><thead><tr>',
            *["<th>" + h + "</th>" for h in headers],
            "</tr></thead><tbody>",
        ]
        lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
        for i, row in enumerate(rows):
            anchor = f"{p.key}--table-{len(toc)}-{i + 1}"
            if p.params:
                anchor = f"{p.key}--{row[0].strip('`*')}"
            buf.append(
                f'<tr id="{anchor}">' + "".join("<td>" + inline(c) + "</td>" for c in row) + "</tr>"
            )
            lines.append("| " + " | ".join(c.replace("|", r"\|") for c in row) + " |")
        html.append("".join(buf) + "</tbody></table></div>")
        md.append("\n".join(lines))

    if subtitle:
        html.append('<div class="subtitle">' + inline(subtitle) + "</div>")
        md.append("**" + subtitle + "**")
    html.append('<p class="lead">' + inline(p.intro) + "</p>")
    md.append(p.intro)
    if p.key in SHORTCUTS:
        links = SHORTCUTS[p.key]
        html.append(
            '<div class="links">'
            + "".join(f'<a href="#{key}">{escape(label)} ↗</a>' for key, label in links)
            + "</div>"
        )
        md.append(" · ".join(f"[{label}](#{key})" for key, label in links))
    if p.extra:
        html.append(
            '<div class="tags">' + "".join(f"<span>{item}</span>" for item in p.extra) + "</div>"
        )
        md.append(" · ".join(p.extra))
    if p.key == "start":
        html.append('<div class="routes">')
        for key, label, desc in ROUTES:
            html.append(
                f'<a href="#{key}"><strong>{label}</strong><span>{desc}</span><b>{key} ↗</b></a>'
            )
            md.append(f"**[{key}](#{key})**. {desc}")
        html.append("</div>")
        heading("Установка")
        setup = "Для Python 3.10+ выполните `python -m pip install mifsift`. Для чтения из S3 и Parquet установите `python -m pip install 'mifsift[io]'`, для всех дополнений — `python -m pip install 'mifsift[all]'`."
        html.append("<p>" + inline(setup) + "</p>")
        md.append(setup)
    if p.key == "METHODS":
        for group in dict.fromkeys(entry.group for entry in METHODS.values()):
            heading(group)
            for key, entry in METHODS.items():
                if entry.group == group:
                    modes = "2–128" if entry.multi else "2"
                    if key in ("tree", "boost", "permutation", "loco"):
                        modes += "*"
                    html.append(
                        f'<a class="method" href="#{key}"><b>{key}</b><span>{entry.title}</span><small>{modes} кл.</small></a>'
                    )
                    md.append(f"[`{key}`](#{key}) · {entry.title} · классов {modes}")
            if group == METHODS["tree"].group:
                note = "Для tree, boost, permutation и loco при числе классов больше двух доступны logloss и пользовательская метрика на матрице вероятностей."
                html.append("<p>" + note + "</p>")
                md.append(note)
    if p.signature:
        html.append('<div class="signature">' + code(p.signature) + "</div>")
        md.append(mdcode(p.signature))
    if p.key in {"data", "sequence_data"}:
        heading("Подготовка примера")
        html.append(code(p.setup))
        md.append(mdcode(p.setup))
    if p.params:
        heading("Параметры")
        rows = [
            ("`" + n + "`", "`" + t + "`", "`" + v + "`" if v else "обязательный", desc)
            for n, t, v, desc in p.params
        ]
        table(["Имя", "Тип", "По умолчанию", "Назначение"], rows)
    if p.returns:
        heading("Результат")
        value = "`" + p.returns[0] + "` — " + p.returns[1]
        html.append("<p>" + inline(value) + "</p>")
        md.append(value)
    for name, value in p.sections:
        heading(name)
        html.append("<p>" + inline(value) + "</p>")
        md.append(value)
    heading("Пример", "example")
    if p.setup and p.key not in {"data", "sequence_data"}:
        html.append(
            "<details><summary>Подготовка данных для примера</summary>"
            + code(p.setup)
            + "</details>"
        )
        anchor = "sequence_data" if p.group in (HISTORY, DISCOVERY, AUTO, INTEL, FLOW) else "data"
        md.append(f"Используется [таблица из примера](#{anchor}).")
    html.append(code(p.example))
    md.append(mdcode(p.example))
    for title, items in p.tables:
        heading(title)
        rows = [(" ".join("`" + v + "`" for v in key.split()), val) for key, val in items.items()]
        table(["Имя", "Интерпретация"], rows)
    heading("См. также")
    if p.key in {"vector_mi", "normalization", "unique_mi", "shapley_mi"}:
        md.append("[Многомерная взаимная информация](../MULTIVARIATE_MI.md)")
    if p.key in {"wide_mi", "loco", "masked_mine"}:
        md.append("[Вклад признаков в широких таблицах](../WIDE_MI.md)")
    if p.group == FLOW or p.key in {
        "auto_select",
        "AutoSelector.fit",
        "AutoSelector.transform_batches",
        "AutoSelector.checkpoint_status",
    }:
        md.append(
            "[Потоковая обработка](../STREAMING.md) · [Подключение и авторизация в S3](../S3.md) · [Файлы](../SOURCES.md) · [Контрольные точки](../CHECKPOINTS.md)"
        )
    if p.key == "s3":
        md.append(
            "[Учётные данные boto3](https://docs.aws.amazon.com/boto3/latest/guide/credentials.html) · [AWS CLI и SSO](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sso.html) · [HeadObject](https://docs.aws.amazon.com/boto3/latest/reference/services/s3/client/head_object.html) · [GetObject](https://docs.aws.amazon.com/boto3/latest/reference/services/s3/client/get_object.html)"
        )
    if p.key in {"decision_cost", "optimize_cutoff", "OperatingPolicy"}:
        md.append("[Стоимость ошибок и выбор порога](../COSTS.md)")
    if p.key in {"diagnose_drift", "adaptive_cutoff", "audit_cutoff"}:
        md.append("[Диагностика дрейфа](../MONITOR.md) · [Обновление порога](../ADAPTIVE.md)")
    if p.group == AUTO:
        md.append("[Руководство по автоматическому отбору](../AUTO.md)")
    if p.group == INTEL:
        md.append("[Состояния](../STATES.md) · [Графы](../GRAPHS.md)")
    if p.key == "recommend":
        md.append("[Цена набора и поиск Парето](../COST_SEARCH.md)")
    if p.group == DISCOVERY:
        md.append("[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)")
    if p.group == HISTORY:
        md.append("[Руководство по последовательностям](../SEQUENCES.md)")
    if p.key in {
        "segments",
        "same_as_current",
        "segment_window",
        "select_sequences",
        "SequenceSelector",
    }:
        md.append("[Сегменты истории](../SEGMENTS.md)")
    html.append(
        '<div class="links">'
        + "".join(f'<a href="#{k}">{escape(names[k])} ↗</a>' for k in p.links)
        + "</div>"
    )
    md.append(" · ".join(f"[{names[k]}](#{k})" for k in p.links))
    html.append("</div><aside><b>На странице</b>" + "".join(toc) + "</aside></article>")
    return "".join(html), "\n\n".join(md)


def build():
    pages = build_pages()
    names = {p.key: p.name for p in pages}
    nav = []
    menu = []
    blocks = []
    parts = []
    last = None
    for p in pages:
        if p.group != last:
            last = p.group
            nav.append('<div class="group">' + last + "</div>")
            menu.append("\n\n**" + last + "**\n\n")
        else:
            menu.append(" · ")
        name = p.name.removeprefix(p.name.split(".")[0] + ".") if "." in p.name else p.name
        nav.append(
            f'<a href="#{p.key}" title="{escape(p.title)}" class="{"child" if "." in p.key else ""}">{escape(name)}</a>'
        )
        menu.append(f"[{p.name}](#{p.key})")
        block, part = render_page(p, names)
        parts.append(part)
        blocks.append(block)
    markdown = (
        f'# MIFSift {VERSION} · Справочник API\n\n<a id="contents"></a>\n\n'
        + "[Начало работы](#start) · [Потоковая обработка](#streaming) · [Авторизация в S3](#s3) · [Готовые признаки](#select) · [История событий](#select_sequences) · [Сегменты](#segments) · [Каталог методов](#METHODS)"
        + "".join(menu)
        + "\n\n"
        + "\n\n".join(parts)
        + "\n"
    )
    css = (HERE / "reference.css").read_text(encoding="utf-8")
    js = (HERE / "reference.js").read_text(encoding="utf-8")
    document = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MIFSift {VERSION} · Справочник API</title><style>{css}</style></head>
<body><a class="skip" href="#start">К началу</a>
<header><button id="menu" aria-label="Оглавление" aria-expanded="false">☰</button>
<a class="brand" href="#start"><svg viewBox="0 0 32 32" width="31" height="31" aria-hidden="true">
<rect width="32" height="32" rx="8" fill="#087568"/><path d="M7 23V9l9 9 9-9v14" fill="none" stroke="#fff" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/></svg>MIFSift <span>{VERSION}</span></a>
<div class="find"><span aria-hidden="true">⌕</span><input id="query" type="search" aria-label="Поиск по справочнику" placeholder="Поиск по методам, аргументам и полям" autocomplete="off"><kbd>/</kbd><div id="results" hidden></div></div>
<a class="catalog" href="#METHODS">Методы · {len(METHODS)}</a></header>
<nav aria-label="Справочник">{"".join(nav)}</nav><main>{"".join(blocks)}</main><script>{js}</script></body></html>"""
    ids = re.findall(' id="([^"]+)"', document)
    internal = set(re.findall(r'href="#([^"]+)"', document))
    if len(set(ids)) != len(ids) or internal - set(ids):
        raise ValueError(f"Bad document IDs: {internal - set(ids)}")
    if set(re.findall(r"\]\(#([^)]+)\)", markdown)) - set(names) - {"contents"}:
        raise ValueError("Broken Markdown links")
    print(
        f"{len(pages)} pages, {len(METHODS)} methods, {len(CONFIG)} Config fields, {sum(len(p.params) for p in pages)} parameters."
    )
    return document, markdown


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Path to self-contained HTML")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify Markdown and optional HTML without writing files",
    )
    args = parser.parse_args()
    html, md = build()
    targets = [(HERE / "API.md", md)]
    if args.output is not None:
        targets.append((args.output, html))
    for path, text in targets:
        if args.check:
            if path.read_text(encoding="utf-8") != text:
                raise ValueError(f"Rebuild {path}")
        else:
            path.write_text(text, encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
