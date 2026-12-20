"""Executable examples of automatic selection, including deployment and costs."""

import generation
import history

GROUP = "Авторежим"
EFFORT = (
    "str",
    "`light` сравнивает MI и ANOVA, простые окна и частоты. `medium` добавляет mRMR, Extra Trees и генерацию взаимодействий. `heavy` расширяет поиск до пар, состояний, фрагментов и двух методов оптимизации набора. Выборка и аудит остаются общими.",
)
SCHEMA = (
    "mapping | None",
    "Роли полей. При неоднозначности задайте `entity` и `time`, `links` для связей, `events` и `values` для колонок журнала. `sequences` и `symbols` задают массивы прошлых чисел и категорий. `label_available_at` задаёт время разметки. `features` перечисляет исходные кандидаты, `ignore` исключает поля. `{'mode':'table'}` выбирает табличную интерпретацию.",
)
CONTEXT = (
    "DataFrame | None",
    "Предыстория в порядке времени, заканчивающаяся строго раньше первой строки X. При её отсутствии генератор для нового периода использует сохранённый конец истории без меток.",
)
PARAMS = {
    "AutoSelector.effort": EFFORT,
    "auto_select.effort": EFFORT,
    "AutoSelector.schema": SCHEMA,
    "auto_select.schema": SCHEMA,
    "AutoSelector.set_transform_request.context": generation.ROUTING,
    "AutoSelector.transform.context": CONTEXT,
    "AutoSelector.transform_batches.context": CONTEXT,
    "AutoSelector.transform_batches.batch_size": (
        "int",
        "Желаемый размер порции. Для одновременных событий и ограниченной памяти границы корректируются.",
    ),
    "AutoSelector.to_html.path": (
        "str | Path | None",
        "Путь для автономного HTML. Если путь не указан, возвращается строка разметки.",
    ),
    "recommend.costs": (
        "mapping | None",
        "Неотрицательная стоимость каждого кандидата в стратегиях `pareto` и `stochastic`. По умолчанию единица.",
    ),
    "recommend.resources": (
        "mapping | None",
        "Имя признака → один или несколько общих ресурсов. Для полей из `conditional` их ресурсы уже оплачены.",
    ),
    "recommend.resource_costs": (
        "mapping | None",
        "Неотрицательная стоимость каждого ресурса из `resources`. Для одного набора учитывается один раз.",
    ),
    "recommend.max_cost": (
        "float | None",
        "Максимальная дополнительная цена набора. None отключает ограничение.",
    ),
    "recommend.search_budget": (
        "int",
        "Предел проверок непустых наборов в стохастическом или эволюционном поиске. База, последующее исключение и финальная проверка считаются отдельно.",
    ),
}
SETUP = """X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.AutoSelector(effort="light")
"""
FIT = SETUP + "fs.fit(X.iloc[:1600], y.iloc[:1600])\n"
INFO = [
    (
        "Результат",
        "`report_` содержит ранжирование, `trials_` сравнивает наборы, `steps_` отражает работу по этапам, `generation_` хранит отчёты генераторов. `selected_features_` — замороженное предложение. При слабой проверке оно сохраняется с предупреждением, а `confirmed_features_` пуст. См. `audit_` и `conclusion_`.",
    ),
    (
        "Временной порядок",
        "Строки идут от прошлого к будущему. Массивы содержат только прошлые наблюдения в том же порядке. Для журнала могут сохраняться недавние исходные события без цели. Защищайте сериализованный объект так же, как входные данные.",
    ),
]
LINKS = [
    "quick_select",
    "recommend",
    "discover_rules",
    "discover_sequences",
    "discover_states",
    "discover_graphs",
]
INTRO = "Автоматически определяет доступные источники и сравнивает наборы по Average Precision на более поздних строках."
OUT = "Обученный трансформер с полями `schema_`, `sample_`, `report_`, `audit_` и `selected_features_`."
API = {
    "auto_select": (
        "Автоматический отбор",
        INTRO,
        "AutoSelector",
        OUT,
        """result = ms.auto_select(events, "fraud", effort="medium")
print(result.conclusion_)
print(result.selected_features_)
print(result.audit_)""",
        INFO,
        ["AutoSelector", *LINKS],
    ),
    "AutoSelector": (
        "Автоматический отбор в Pipeline",
        INTRO,
        "AutoSelector",
        OUT,
        FIT + "print(fs.transform(X.iloc[1600:]).head())",
        INFO,
        ["auto_select", *LINKS],
    ),
}
MEMBERS = {
    "fit": (
        "Обучение и проверка",
        "Распознаёт структуру и проверяет ровно один выбранный набор на последнем периоде.",
        "AutoSelector",
        OUT,
        FIT + "print(fs.steps_)",
    ),
    "fit_transform": (
        "Обучение и применение",
        "Для оценки всей процедуры оставьте отдельный тестовый период.",
        "DataFrame",
        "Выбранные столбцы обучающей части в исходном порядке строк.",
        SETUP + "print(fs.fit_transform(X, y).head())",
    ),
    "transform": (
        "Перенос на другой период",
        "Воспроизводит выбранные формулы без меток, повторного поиска и изменения состояния.",
        "DataFrame",
        "Типы и пропуски выбранных исходных полей сохранены. Генераторы могут вернуть пропуски для коротких историй.",
        FIT + "print(fs.transform(X.iloc[1600:]).head())",
    ),
    "transform_batches": (
        "Применение порциями",
        "В пределах вызова автоматически обновляет контекст. Не разделяет одновременные события.",
        "iterator",
        "Порции DataFrame в исходном порядке.",
        FIT
        + "for part in fs.transform_batches(X.iloc[1600:], batch_size=256):\n    print(part.shape)",
    ),
    "to_html": (
        "Отчёт об отборе",
        "Формирует автономный отчёт с решением, сравнением вариантов и диагностикой.",
        "str | Path",
        "Содержимое или путь к файлу. Возможно присутствие имён и значений категорий.",
        FIT + "print(len(fs.to_html()))",
    ),
    "set_params": (
        "Изменение настроек",
        "Обучите трансформер заново после изменения параметров.",
        "AutoSelector",
        "Этот же объект.",
        SETUP + 'print(fs.set_params(effort="medium"))',
    ),
    "get_params": (
        "Настройки",
        "Возвращает параметры конструктора.",
        "dict",
        "Усилие и схема.",
        SETUP + "print(fs.get_params())",
    ),
}
for key in ("get_feature_names_out", "get_metadata_routing", "set_transform_request", "set_output"):
    label, desc, typ, res, code = history.MEMBERS[key]
    MEMBERS[key] = (
        label.replace("агрегатов", "признаков"),
        desc,
        typ.replace("SequenceSelector", "AutoSelector"),
        res,
        SETUP + code,
    )
for key, parts in MEMBERS.items():
    API[f"AutoSelector.{key}"] = (*parts, [], ["AutoSelector", "auto_select"])
