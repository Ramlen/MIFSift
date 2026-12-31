"""Документация с проверкой покрытия импортированного API."""

import inspect
from dataclasses import dataclass, fields
from textwrap import fill

import advanced
import automatic
import catalog
import file_io
import generation
import history
import intelligence
import pipeline
import production
import tabular
from guides import GUIDES, PAGES
from methods import METHODS
from parameters import PARAMS
from reports import NORMALIZATION, TABLES
from settings import CONFIG

import mifsift as ms
from mifsift.consensus import FAMILY
from mifsift.normalization import MODES
from mifsift.sequence_features import AGGREGATIONS, CURRENT_AGGREGATIONS, KERNELS
from mifsift.sequence_plan import CHANGES

API = {
    **catalog.API,
    **pipeline.API,
    **tabular.API,
    **history.API,
    **generation.API,
    **intelligence.API,
    **automatic.API,
    **advanced.API,
    **production.API,
}
ARGS = {
    **PARAMS,
    **pipeline.PARAMS,
    **tabular.PARAMS,
    **history.PARAMS,
    **generation.PARAMS,
    **intelligence.PARAMS,
    **automatic.PARAMS,
    **advanced.PARAMS,
    **production.PARAMS,
}
ENTRY = "Начало работы"
CALLS = "Функции"
CLASSES = "Объекты и параметры"
SK = "scikit-learn"
REPORT = "Как читать результат"
HOWTO = "Руководства"
INDEX = "Каталог методов"


@dataclass
class Page:
    key: str
    group: str
    name: str
    title: str
    intro: str
    example: str
    links: list
    signature: str = ""
    params: tuple = ()
    sections: tuple = ()
    returns: tuple = ()
    tables: tuple = ()
    extra: tuple = ()
    setup: str = catalog.DATA


def check_keys(got, expected, what):
    missing = sorted(set(expected) - set(got))
    unknown = sorted(set(got) - set(expected))
    if missing or unknown:
        raise ValueError(f"{what}: missing={missing}, unknown={unknown}")


def object_names():
    keys = list(ms.__all__)
    for name in (
        "Config",
        "Recommendation",
        "FeatureReport",
        "FeatureGenerator",
        "MIFSiftSelector",
        "ReductionSelector",
        "SequenceSelector",
        "RuleSelector",
        "PatternSelector",
        "GraphSelector",
        "StateSelector",
        "AutoSelector",
        "DecayFeatures",
        "FeaturePlan",
    ):
        cls = getattr(ms, name)
        for member in dir(cls):
            obj = getattr(cls, member)
            if member.startswith("_") or not (callable(obj) or isinstance(obj, property)):
                continue
            keys.append(name + "." + member)
    return keys


def signature(key, used):
    obj = ms
    for part in key.split("."):
        obj = getattr(obj, part)
    if isinstance(obj, (property, tuple)):
        return key, ()
    if obj is ms.UnconfirmedSelectionWarning:
        parameters = [inspect.Parameter("args", inspect.Parameter.VAR_POSITIONAL)]
    else:
        parameters = inspect.signature(obj).parameters.values()
    params = []
    args = []
    kw_only = False
    for p in parameters:
        if p.name == "self":
            continue
        if key == "Config":
            typ = str(p.annotation)
            desc = CONFIG[p.name]
        else:
            field = key + "." + p.name if key + "." + p.name in ARGS else p.name
            typ, desc = ARGS[field]
            used.add(field)
        name = p.name
        if p.kind == p.VAR_KEYWORD:
            name = "**" + name
        elif p.kind == p.VAR_POSITIONAL:
            name = "*" + name
        elif p.kind == p.KEYWORD_ONLY and not kw_only:
            args.append("*")
            kw_only = True
        default = "" if p.default is p.empty else repr(p.default)
        if default == "<factory>":
            default = "{}"
        if not typ or not desc:
            raise ValueError(key + "." + name)
        args.append(name + ("=" + default if default else ""))
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            default = "—"
        params.append((name, typ, default, desc))
    prefix = ("mifsift." if "." not in key else "") + key + "("
    sig = fill(
        ", ".join(args) + ")",
        width=81,
        initial_indent=prefix,
        subsequent_indent="    ",
        break_long_words=False,
        break_on_hyphens=False,
    )
    return sig, params


def make_api(key, used):
    title, intro, typ, description, example, sections, links = API[key]
    sig, params = signature(key, used)
    parent = key.split(".")[0]
    group = (
        file_io.GROUP
        if key in file_io.API_KEYS
        else production.GROUP
        if key in production.API
        else tabular.GROUP
        if key in tabular.API
        else automatic.GROUP
        if key in automatic.API
        else intelligence.GROUP
        if key in intelligence.API
        else generation.GROUP
        if key in generation.API
        else history.GROUP
        if key in history.API
        else SK
        if parent == "MIFSiftSelector"
        else CLASSES
        if inspect.isclass(getattr(ms, parent))
        else CALLS
    )
    if key == parent:
        links = list(dict.fromkeys([k for k in API if k.startswith(parent + ".")] + links))
    if key in {"select", "quick_select", "recommend", "Config", "MIFSiftSelector"}:
        links = ["custom_metrics", *links]
    if key in {"select", "recommend", "Config"}:
        links = ["normalization", "vector_mi", "wide_mi", *links]
    if key in {"select", "quick_select", "recommend", "MIFSiftSelector"}:
        links = [
            *links,
            "clean_features",
            "generate_features",
            "select_sequences",
            "discover_rules",
            "discover_sequences",
        ]
    if key == "select_sequences":
        links = [*links, "select", "METHODS"]
    return Page(
        key,
        group,
        key,
        title,
        intro,
        example,
        links,
        sig,
        params,
        sections,
        (typ, description),
        setup=""
        if key in {"decision_cost", "optimize_cutoff", "diagnose_drift"}
        else history.DATA
        if key in history.API
        or key in generation.API
        or key in automatic.API
        or key in intelligence.API
        else catalog.DATA,
    )


def method_page(key, entry):
    binary = "2–128 классов" if entry.multi else "2 класса"
    if key in ("tree", "boost", "permutation", "loco"):
        binary += " · при числе классов > 2 доступны logloss и функция"
    details = [
        ("Как вычисляется score", entry.score),
        ("Роль условных признаков", entry.base),
        ("Что проверяет p-value", entry.test),
        ("Как интерпретировать", entry.note),
    ]
    options = entry.config.split()
    params = [("Параметры Config", {k: CONFIG[k] for k in options})] if options else []
    direct = key.startswith("raw_")
    args = '    df, "fraud", features=new,' + ("" if direct else ' conditional=["amount"],')
    args += '\n    method="' + key + '", device="cpu",'
    if entry.example:
        args += "\n    " + entry.example + ","
    fields = ["feature", "score", "selected", "reason"]
    if direct:
        fields[2:] = ["score_up", "score_down", "direction"]
    elif key == "pair_mi":
        fields[2:] = ["pair_partner", "pair_gain"]
    elif key == "unique_mi":
        fields[2:] = ["unique_mi", "without_mi", "joint_mi"]
    elif key == "shapley_mi":
        fields[2:] = ["shapley_mi", "shapley_se", "joint_score"]
    elif key == "loco":
        fields[2:] = ["logloss", "base_logloss", "batch_delta_logloss"]
    elif key == "masked_mine":
        fields[2:] = ["masked_delta_nats", "single_mask_steps"]
    code = "table = ms.select(\n" + args.rstrip() + "\n)\nprint(table[" + repr(fields) + "])"
    links = ["select", "report", "inference", *entry.links.split()]
    if key in {"mi", "stats", "pair_mi", "unique_mi", "shapley_mi"}:
        links.insert(1, "normalization")
    if key in {
        "tree",
        "boost",
        "newton",
        "catboost",
        "catboost_batch",
        "permutation",
        "loco",
        "oof_bins",
    }:
        details.append(
            (
                "Собственная шкала",
                "Задайте `metric=fn` и передайте дополнительные данные через `metric_data`. Для минимизации установите `greater_is_better=False`. Значение `score` совпадает с направленным выигрышем `delta_custom`. Для этой проверки доступен парный бутстреп.",
            )
        )
        links.append("custom_metrics")
    if options:
        links.append("Config")
    return Page(
        key,
        entry.group,
        key,
        entry.title,
        entry.purpose,
        code,
        links,
        sections=details,
        tables=params,
        extra=(binary, entry.device, FAMILY.get(key, "диагностика")),
    )


def build_pages():
    check_keys(METHODS, ms.METHODS, "METHODS")
    check_keys(NORMALIZATION, MODES, "MI normalizations")
    check_keys(history.AGGREGATIONS, AGGREGATIONS, "history aggregates")
    check_keys(history.CURRENT, CURRENT_AGGREGATIONS, "current-value contrasts")
    check_keys(history.CHANGES, CHANGES, "successive-window contrasts")
    check_keys(history.KERNELS, KERNELS, "history filters")
    check_keys(CONFIG, [f.name for f in fields(ms.Config)], "Config")
    check_keys([*API, "METHODS"], object_names(), "API")
    used = set()
    pages = [
        Page(
            "start",
            ENTRY,
            "С чего начать",
            "Справочник MIFSift",
            "Очищайте входные столбцы через `clean_features`, создавайте новые через `generate_features` и оценивайте готовые признаки через `select`. Для истории операций используйте `select_sequences`.",
            'r = ms.quick_select(df, "fraud", return_report=True)\nprint(r.confirmed_features)\nprint(r.audit[["decision", "baseline", "score", "gain"]])',
            [
                "data",
                "clean_features",
                "generate_features",
                "METHODS",
                "sequence_data",
                "segments",
                "normalization",
                "vector_mi",
                "wide_mi",
                "custom_metrics",
                "strategies",
                "FeaturePlan",
                "DecayFeatures",
                "allocate_alerts",
                "compare_alerts",
                "inference",
                "compute",
            ],
        )
    ]
    for key, (name, intro, sections, code, links) in file_io.PAGES.items():
        pages.append(
            Page(
                key,
                file_io.GROUP,
                name,
                "Практика",
                intro,
                code,
                links.split(),
                sections=sections,
                setup="",
            )
        )
    for key, (title, intro, sections, code, links, tables) in history.PAGES.items():
        pages.append(
            Page(
                key,
                history.GROUP,
                title,
                "Практика",
                intro,
                code,
                links.split(),
                sections=sections,
                tables=tables,
                setup=history.DATA,
            )
        )
    for key in ["quick_select", "select", "recommend", "visualize", "device_info", *API]:
        if not any(p.key == key for p in pages):
            pages.append(make_api(key, used))
    check_keys(used, ARGS, "parameters")
    pages.append(
        Page(
            "METHODS",
            INDEX,
            "METHODS",
            "Методы отбора скалярных признаков",
            "Кортеж строк `mifsift.METHODS` содержит основные имена для `select` и `recommend`. Для одного метода укажите строку, для нескольких — последовательность имён без повторений. Откройте метод для описания шкалы, проверки гипотезы и ограничений. Для массивов и длинных таблиц событий используйте отдельный интерфейс `select_sequences`.",
            'print(ms.METHODS)\nr = ms.select(df, "fraud", method=["mi", "ks", "pair_mi"])\nprint(r[["method", "feature", "score", "combined_rank"]])',
            ["select", "Config", "ranking", "select_sequences"],
        )
    )
    for key in ms.METHODS:
        pages.append(method_page(key, METHODS[key]))
    for key, (title, intro, code, links) in PAGES.items():
        tables = list(TABLES[key])
        if key == "ranking":
            tables.append(
                (
                    "Семейства",
                    {
                        k: " · ".join("`" + n + "`" for n, v in FAMILY.items() if v == k)
                        for k in sorted(set(FAMILY.values()))
                    },
                )
            )
        pages.append(
            Page(
                key,
                REPORT,
                title,
                "Таблицы и диагностика",
                intro,
                code,
                links.split(),
                tables=tables,
            )
        )
    for key, (title, intro, sections, code, links) in GUIDES.items():
        tables = [("Знаменатели семи шкал", NORMALIZATION)] if key == "normalization" else []
        pages.append(
            Page(
                key,
                HOWTO,
                title,
                "Практика",
                intro,
                code,
                links.split(),
                sections=sections,
                tables=tables,
            )
        )
    keys = [p.key for p in pages]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate page")
    for p in pages:
        if set(p.links) - set(keys):
            raise ValueError((p.key, set(p.links) - set(keys)))
        compile(p.example, p.key, "exec")
    compile(catalog.DATA, "data", "exec")
    compile(history.DATA, "sequence_data", "exec")
    order = [
        ENTRY,
        file_io.GROUP,
        CALLS,
        tabular.GROUP,
        automatic.GROUP,
        production.GROUP,
        history.GROUP,
        generation.GROUP,
        intelligence.GROUP,
        INDEX,
        *dict.fromkeys(m.group for m in METHODS.values()),
        CLASSES,
        SK,
        REPORT,
        HOWTO,
    ]
    return sorted(pages, key=lambda p: order.index(p.group))
