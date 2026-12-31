"""Build the static site from the public MIFSift documentation and demos."""

import argparse
import json
import re
import shutil
from collections import defaultdict
from html import escape
from pathlib import Path
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup
from icons import icon
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from latex2mathml.converter import convert
from layers import layers
from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin
from notebook_view import render_notebook
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from pygments.util import ClassNotFound
from results_01011 import load_results

root = Path(__file__).resolve().parent
repo = root.parent
docs = repo / "docs"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=root / "dist", help="Empty output directory")
parser.add_argument("--ref", default="main", help="Git commit used for source links")
parser.add_argument("--tag", default="", help="If set, require v<version> from the API")
args = parser.parse_args()
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=True)
if any(out.iterdir()):
    parser.error(f"Choose an empty output directory: {out}")
if not re.fullmatch(r"main|[0-9a-f]{40}", args.ref):
    parser.error("Use main or a full commit SHA for --ref")
github = "https://github.com/Ramlen/MIFSift"
env = Environment(loader=FileSystemLoader(root), undefined=StrictUndefined)
env.globals.update(icon=icon, github=github)


def soup(html):
    return BeautifulSoup(html, "html.parser")


def short(el):
    return " ".join(el.get_text(" ", strip=True).split()) if el else ""


def portable_html(path, data):
    # Use document-relative URLs. The same files work under /MIFSift/ or at
    # a custom domain root. Same-page fragments must stay on the current page.
    prefix = "../" * len(Path(path.lstrip("/")).parts) or "./"
    data = re.sub(
        r'(<(?:a|img|link|script)\b[^<>]*?\s(?:href|src)=")/(?!/)',
        lambda match: match[1] + prefix,
        data,
    )
    for kind in ("tree", "blob"):
        data = data.replace(f'href="{github}/{kind}/main/', f'href="{github}/{kind}/{args.ref}/')
    return data


def write(path, data):
    dest = out / path.lstrip("/")
    if path.endswith("/"):
        dest = dest / "index.html"
        data = portable_html(path, data)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(data, encoding="utf-8")


def math(tex, options):
    block = options["display_mode"]
    markup = convert(tex.strip(), display="block" if block else "inline")
    # MathML is read directly by the browser. No third-party runtime.
    return markup


md = MarkdownIt("commonmark", {"html": True}).enable("table").use(dollarmath_plugin, renderer=math)
ref = soup((docs / "reference/index.html").read_text())
version = ref.select_one(".brand span").text
if args.tag and args.tag != f"v{version}":
    raise ValueError(f"Release {args.tag} does not match the API version {version}")
articles = {a["id"]: a for a in ref.select("article")}
methods = [a["href"][1:] for a in articles["METHODS"].select("a.method")]
groups = defaultdict(list)
for key, item in articles.items():
    groups[item["data-group"]].append(key)
api_names = {k: a["data-name"] for k, a in articles.items()}
api_names["METHODS"] = "Все методы"
api_names["start"] = "Справочник API"
api_home, method_home, examples = "/api/", "/methods/", "/examples/"
main = [
    ("/", "Документация"),
    (method_home, "Методы"),
    (api_home, "Справочник API"),
    (examples, "Примеры"),
]


def api(key):
    if key == "start":
        return api_home
    if key == "METHODS":
        return method_home
    return (method_home if key in methods else api_home) + key + "/"


tasks = [
    ("quick_select", "Получить короткий список признаков для бинарной цели"),
    ("auto_select", "Подобрать признаки и обучить трансформер"),
    ("reduction_path", "Проверить сокращение относительно полной модели"),
    ("select", "Сравнить методы и ранжировать столбцы"),
    ("clean_features", "Убрать пустые, постоянные и совпадающие колонки"),
    ("generate_features", "Построить формулы и расстояния до классов"),
    ("prune_redundancy", "Проверить, какие зависимые признаки можно исключить"),
    ("recommend", "Проверить набор на фоне готового прогноза"),
    ("select_sequences", "Выбрать окна и агрегаты истории"),
    ("DecayFeatures", "Учесть задержки и дать больший вес недавним событиям"),
    ("discover_rules", "Найти комбинации условий"),
    ("discover_graphs", "Исследовать связи между объектами"),
    ("select_stream", "Рассчитать статистики по частям"),
    ("FeaturePlan", "Воспроизвести формулы из JSON"),
    ("allocate_alerts", "Распределить места в готовой очереди"),
    ("compare_alerts", "Сравнить две очереди при неполной разметке"),
    ("visualize", "Построить графики и сохранить отчёт"),
]
scripts = [
    ("quick", "Отбор за один вызов"),
    ("automatic", "Автоматический отбор"),
    ("production", "Отбор, проверка входа, обучение и ограничение очереди"),
    ("tabular", "Табличные формулы и соседи из прошлого"),
    ("redundancy", "Проверка избыточности"),
    ("conditional", "Добавка к готовой модели"),
    ("tournament", "Соревнование методов"),
    ("business_metrics", "Метрика на Python"),
    ("vector_mi", "Совместная информация"),
    ("wide_mi", "Вклад в широкой таблице"),
    ("encoders", "Категориальные признаки"),
    ("sequences", "История операций"),
    ("segments", "Смешанные агрегаты"),
    ("discovery", "Правила и паттерны"),
    ("pipeline", "Интеграция со scikit-learn"),
    ("visual", "Графики и отчёты"),
]


def benchmark_version(path):
    # The version in the title disambiguates names like 091 and 0102.
    header = path.read_text().splitlines()[0]
    match = re.search(r"\b(\d+)\.(\d+)\.(\d+)\b", header)
    return tuple(map(int, match.groups())) if match else (0, 0, 0)


latest_benchmark = max(sorted(docs.glob("BENCHMARK_*.md")), key=benchmark_version).stem
guides = [
    (
        "Начало работы",
        [
            ("", "Обзор", "intro"),
            ("/#install", "Установка", "box"),
            ("/#quickstart", "Быстрый старт", "bolt"),
            ("/examples/", "Примеры", "code"),
        ],
    ),
    (
        "Отбор признаков",
        [
            ("AUTO", "Авторежим", "magic"),
            ("REDUCTION", "Сокращение полной модели", "select"),
            ("PRODUCTION", "Перенос в пайплайн", "stack"),
            ("FAMILIES", "Турнир генераторов", "stack"),
            ("REVIEW", "Устойчивость и вклад", "chart"),
            ("EVIDENCE", "Статистический аудит", "chart"),
            ("CERTIFICATE", "Потеря информации", "select"),
            ("FPR", "Порог и дрейф FPR", "graph"),
            ("ADAPTIVE", "Обновление порога", "graph"),
            ("DECISIONS", "Отбор по FPR и полноте", "select"),
            ("COSTS", "Стоимость решений", "chart"),
            ("MONITOR", "Мониторинг дрейфа", "graph"),
            ("CLEANING", "Очистка столбцов", "select"),
            ("REDUNDANCY", "Избыточность признаков", "nodes"),
            ("QUICK", "Быстрый отбор", "bolt"),
            ("/methods/", "Методы отбора", "select"),
            ("RECOMMEND", "Сравнение наборов", "chart"),
            ("/api/baseline/", "Условный отбор", "stack"),
            ("TOURNAMENT", "Турниры", "nodes"),
            ("COST_SEARCH", "Бюджет признаков", "sliders"),
            ("BUSINESS_METRICS", "Своя метрика", "graph"),
        ],
    ),
    (
        "Генерация признаков",
        [
            ("ADVANCED", "Время и эмбеддинги", "nodes"),
            ("DECAY", "Затухающая история", "clock"),
            ("TABULAR", "Формулы и соседи", "nodes"),
            ("SEQUENCES", "Последовательности", "clock"),
            ("SEGMENTS", "Смешанные агрегаты", "stack"),
            ("RULES", "Правила", "branch"),
            ("PATTERNS", "Цепочки и интервалы", "graph"),
            ("STATES", "Скрытые состояния", "chart"),
            ("GRAPHS", "Временные графы", "nodes"),
        ],
    ),
    (
        "Большие данные",
        [
            ("STREAMING", "Потоковая обработка", "stack"),
            ("SOURCES", "CSV и Parquet", "file"),
            ("S3", "Подключение к S3", "cloud"),
            ("CHECKPOINTS", "Контрольные точки", "clock"),
            ("LARGE", "Ресурсы и память", "db"),
        ],
    ),
    (
        "Методология",
        [
            ("METHODS", "Шкалы и формулы", "intro"),
            ("CATEGORIES", "Категории и пропуски", "sliders"),
            ("CLASSICAL", "Классические фильтры", "select"),
            ("MRMR", "mRMR", "nodes"),
            ("MULTIVARIATE_MI", "Многомерная MI", "stack"),
            ("WIDE_MI", "Широкие таблицы", "db"),
            ("NEURAL", "MINE и MINERVA", "nodes"),
            ("INTERACTIONS", "Взаимодействия", "branch"),
            ("SCREENING", "Распределения", "chart"),
        ],
    ),
    (
        "Проверка и применение",
        [
            ("INFERENCE", "Значимость и интервалы", "graph"),
            ("TEMPORAL", "Временной дрейф", "clock"),
            ("VISUALIZATION", "Визуализация", "chart"),
            ("PIPELINE", "Pipeline", "branch"),
            (latest_benchmark, "Сравнение версий", "list"),
            ("SCALE_0106", "Нагрузочные проверки", "chart"),
            ("NOISE_0106", "Устойчивость к шуму", "chart"),
            ("DRIFT_0106", "Временной дрейф", "chart"),
            ("VALIDATION", "Проверки", "check"),
        ],
    ),
]


def guide(key):
    return (
        key
        if key.startswith("/")
        else "/guides/" + key.lower().replace("_", "-") + "/"
        if key
        else "/"
    )


guide_nav = [
    (label, [(guide(key), name, ico) for key, name, ico in rows]) for label, rows in guides
]
guide_labels = {
    key: (name, label)
    for label, rows in guides
    for key, name, _ in rows
    if key and not key.startswith("/")
}
guide_labels.update(
    {
        s.stem: (s.stem, "Сравнения версий")
        for s in sorted(docs.glob("*.md"))
        if s.stem not in guide_labels and ("BENCHMARK" in s.stem or s.stem == "INTERACTIONS_083")
    }
)
# Keep new guides discoverable until they get a dedicated navigation entry.
extra = []
for document in sorted(docs.glob("*.md")):
    if document.stem not in guide_labels and document.stem not in {"RELEASE", "ROADMAP"}:
        title = short(soup(md.render(document.read_text())).h1)
        guide_labels[document.stem] = (title, "Другие руководства")
        extra.append((guide(document.stem), title, "file"))
if extra:
    guide_nav.append(("Другие руководства", extra))

method_nav = [("Каталог", [(method_home, f"Все методы ({len(methods)})", "select")])]
api_nav = [
    (
        "Справочник",
        [(api_home, "Обзор API", "intro"), (method_home, "Методы отбора", "select")],
    )
]
for title, keys in groups.items():
    if keys[0] in ("start", "METHODS"):
        continue
    nav = method_nav if keys[0] in methods else api_nav
    nav.append((title, [(api(k), api_names[k], "") for k in keys]))


def url_for(path):
    if path.startswith(("/", "https://", "http://", "#", "mailto:")):
        return path
    p, sep, frag = unquote(path).partition("#")
    if p in ("reference/API.md", "reference/index.html"):
        return api(frag or "start")
    if Path(p).suffix == ".md" and Path(p).stem in guide_labels:
        return guide(Path(p).stem) + sep + frag
    origin = (docs / p).resolve()
    rel = origin.relative_to(repo).as_posix()
    if rel.startswith("examples/gallery/") or rel in (
        "examples/report.html",
        "docs/comparison_080.html",
    ):
        target = "/gallery/" + origin.name
        if origin.suffix == ".html":
            target = "/gallery/" + origin.stem + "/"
            write(target, origin.read_text())
        else:
            (out / "gallery").mkdir(exist_ok=True)
            shutil.copyfile(origin, out / "gallery" / origin.name)
        return target + sep + frag
    assert origin.exists(), rel
    return f"{github}/blob/main/{rel}{sep}{frag}"


def slug(text):
    return re.sub(r"[^\w -]", "", text.lower()).replace(" ", "-")


formatter = HtmlFormatter(nowrap=True)
code_count = 0


def decorate(doc):
    global code_count
    for table in doc.select("table"):
        headers = [short(th) for th in table.select("thead th")]
        if table.select_one("tr[id]") and len(headers) == 4:
            table["class"] = ["params"]
            for row in table.select("tr[id]"):
                for cell, label in zip(row.find_all("td"), headers):
                    cell["data-caption"] = label
        if "table" not in table.parent.get("class", []):
            table.wrap(doc.new_tag("div", attrs={"class": "table"}))
        for tr in table.select("tr[id]"):
            field = tr.select_one("td code")
            if field:
                if "_" in field.text:
                    parts = field.text.split("_")
                    field.clear()
                    for part in parts[:-1]:
                        field.extend([part + "_", doc.new_tag("wbr")])
                    field.append(parts[-1])
                field.wrap(doc.new_tag("a", href="#" + tr["id"], title="Ссылка на поле"))
    for c in doc.select("pre code"):
        language = next(
            (x.removeprefix("language-") for x in c.get("class", []) if x.startswith("language-")),
            "python",
        )
        value = c.text
        pre = c.parent
        source = pre.wrap(doc.new_tag("div", attrs={"class": "source"}))
        if not source.find_parent(class_="install"):
            title = doc.new_tag("div", attrs={"class": "code-label"})
            title.string = {
                "python": "Python",
                "bash": "Shell",
                "sh": "Shell",
                "text": "Текст",
            }.get(language, language.upper())
            source.insert(0, title)
        try:
            rendered = highlight(
                value,
                get_lexer_by_name(language, stripnl=False, ensurenl=False),
                formatter,
            )
            rendered = rendered.rstrip("\n") + "\n" * (len(value) - len(value.rstrip("\n")))
            c.clear()
            # Keep indentation and empty lines between highlighted tokens.
            c.extend(list(soup("<pre>" + rendered + "</pre>").pre.contents))
            assert c.get_text() == value, f"Code changed during highlighting: {value[:100]}"
            code_count += 1
        except ClassNotFound:
            pass


search = []
routes = {}
links = []


def page(url, raw, section, crumb, source, nav, title=None):
    doc = soup(raw)
    title = title or short(doc.h1)
    if section == api_home and "." in title and title.isascii():
        doc.h1.clear()
        prefix, suffix = title.split(".", 1)
        doc.h1.extend([prefix + ".", doc.new_tag("wbr"), suffix])
    assert title and doc.h1, url
    desc = short(doc.select_one("p.lead") or doc.find("p"))[:200]
    toc = []
    taken = set()
    for h in doc.select("h2, h3"):
        name = short(h)
        key = h.get("id") or slug(name)
        if key in taken:
            key += f"-{len(taken)}"
        taken.add(key)
        h["id"] = key
        if h.name == "h2":
            toc.append((key, name))
        link = doc.new_tag(
            "a",
            href="#" + key,
            attrs={"class": "anchor", "aria-label": "Ссылка на раздел «" + name + "»"},
        )
        link.append(soup(icon("link")))
        h.append(link)
    fields = [
        [short(tr.select_one("td")), tr["id"]] for tr in doc.select("tr[id]") if tr.find("td")
    ]
    summary = short(doc.select_one(".subtitle")) or desc
    caption = dict(main)[section]
    search.append(
        [
            url,
            title,
            caption,
            summary,
            toc,
            fields,
            " ".join(short(n) for n in doc.select("p,li,td,h3,.tags")),
        ]
    )
    decorate(doc)
    for el in doc.select("a[href]"):
        el["href"] = url_for(el["href"])
    output = env.get_template("layout.html").render(
        title=title,
        desc=desc,
        main=main,
        version=version,
        body=str(doc),
        url=url,
        nav=nav,
        section=section,
        section_name=caption,
        crumb=crumb,
        toc=toc,
        source=source,
    )
    assert [c.text for c in soup(output).select("article pre code")] == [
        c.text for c in soup(raw).select("pre code")
    ], f"Code mismatch on {url}"
    write(url, output)
    ids = re.findall(' id="([^"]+)"', output)
    assert len(set(ids)) == len(ids), (url, "duplicate ids")
    routes[url] = set(ids)
    links.extend(
        (url, href)
        for href in re.findall('(?:href|src)="([^"]+)"', output)
        if href.startswith(("/", "#"))
    )


shutil.copytree(root / "assets", out / "assets")
shutil.copyfile(repo / "LICENSE", out / "license.txt")
shutil.copyfile(root / "examples/demo.ipynb", out / "demo.ipynb")
shutil.copyfile(root / "examples/production.ipynb", out / "production.ipynb")
demo = (root / "examples/demo.html").read_text()
demo_version = soup(demo).select_one(".brand .version").text
notebook = json.loads((out / "demo.ipynb").read_text())
assert any(f"=={demo_version}" in "".join(c["source"]) for c in notebook["cells"]), (
    "Check the demo version"
)
demo = re.sub(github + r"/blob/main/docs/(\w+\.md)", lambda match: url_for(match[1]), demo)
write("/demo/", demo)
write(
    "/gallery/results-01011/",
    env.get_template("results_01011.html").render(results=load_results(repo / "benchmarks")),
)
page(
    "/",
    env.get_template("home.html").render(layers=layers(), tasks=tasks, method_count=len(methods)),
    "/",
    "Документация",
    github,
    guide_nav,
    "Отбор и генерация признаков",
)
example_nav = [
    (
        "Примеры",
        [
            (examples, "Обзор", "intro"),
            ("/examples/production/", "От события до очереди", "code"),
            ("/demo/", "Отбор на платежах", "code"),
            (examples + "#reports", "Отчёты", "chart"),
            (examples + "#scripts", "Сценарии", "file"),
        ],
    )
] + guide_nav[1:]
page(
    examples,
    env.get_template("examples.html").render(scripts=scripts, demo_version=demo_version),
    examples,
    "Сценарии",
    github + "/tree/main/examples",
    example_nav,
)
page(
    "/examples/production/",
    render_notebook(out / "production.ipynb"),
    examples,
    "Ноутбук",
    github + "/blob/main/website/examples/production.ipynb",
    example_nav,
    "От события до очереди проверок",
)

for key, article in articles.items():
    paper = article.select_one(".paper")
    paper.select_one(".crumb").decompose()
    is_method = key == "METHODS" or key in methods
    section = method_home if is_method else api_home
    if key == "METHODS":
        paper.h1.string = "Методы отбора"
        paper.select_one(
            ".subtitle"
        ).string = f"Число методов для готовых признаков — {len(methods)}"
    if key == "start":
        paper.h1.string = "Справочник API"
        paper.select_one(
            ".lead"
        ).string = (
            "Выберите задачу, чтобы открыть сигнатуру функции, описание параметров и пример вызова."
        )
        for el in paper.select(".routes a"):
            el.strong.string = api_names[el["href"][1:]]
            el.b.decompose()
        for title, keys in groups.items():
            if keys[0] in ("start", "METHODS") or keys[0] in methods:
                continue
            paper.append(soup("<h2>" + escape(title) + "</h2>"))
            paper.append(
                soup(
                    '<div class="links">'
                    + "".join(f'<a href="#{key}">{api_names[key]}</a>' for key in keys)
                    + "</div>"
                )
            )
    for el in paper.select("a[href]"):
        el["href"] = api(el["href"][1:])
        if el.string:
            el.string = el.text.replace(" ↗", "")
    raw = paper.decode_contents()
    page(
        api(key),
        raw,
        section,
        article["data-group"],
        github + "/blob/main/docs/reference/API.md#" + key,
        method_nav if is_method else api_nav,
    )

for key, (name, label) in guide_labels.items():
    text = (docs / (key + ".md")).read_text()
    raw = md.render(text)
    nav = guide_nav
    if label == "Сравнения версий":
        nav = [
            (
                "Сравнения",
                [
                    (
                        guide(k),
                        short(soup(md.render((docs / (k + ".md")).read_text())).h1),
                        "",
                    )
                    for k in guide_labels
                    if "BENCHMARK" in k or k == "INTERACTIONS_083"
                ],
            )
        ] + guide_nav
    page(guide(key), raw, "/", label, github + "/blob/main/docs/" + key + ".md", nav)

write(
    "/version.json",
    json.dumps(
        {
            "version": version,
            "commit": args.ref,
            "notebook": demo_version,
            "notebooks": {"demo": demo_version, "production": "0.10.11"},
        }
    )
    + "\n",
)
write("/search.json", json.dumps(search, ensure_ascii=False, separators=(",", ":")))
bad = set()
for url, href in links:
    link = urlsplit(href)
    path = link.path or url
    if path in routes:
        if link.fragment and unquote(link.fragment) not in routes[path]:
            bad.add((url, href))
    else:
        f = out / path.lstrip("/")
        if not (f / "index.html" if path.endswith("/") else f).is_file():
            bad.add((url, href))
if bad:
    raise ValueError(f"Unresolved links: {bad}")
print(
    f"MIFSift {version}: {len(articles)} reference pages, {len(methods)} methods, {len(guide_labels)} guides and comparisons. {len(routes)} indexed pages. {len(links)} internal links checked, {code_count} unchanged code blocks."
)
