"""Reference entries for the frozen discovery estimators."""

import history

GROUP = "Поиск новых признаков"
SCORING = (
    "str",
    "`mi` оценивает связь с целью с поправкой на случайность, `mdl` вычитает стоимость описания, `bias_scan` ищет недооценку риска. `auto` выбирает Bias Scan при наличии прогноза, иначе MI.",
)
BASE = (
    "column | array-like | None",
    "Внешний прогноз для каждой строки, полученный без её метки. Для Bias Scan нужны откалиброванные вероятности или их логиты. Передайте вектор в fit или имя колонки в конструкторе.",
)
ROUTING = (
    "bool | str | None",
    "Запрос метаданных scikit-learn при включённой маршрутизации. True запрашивает параметр, строка задаёт псевдоним.",
)
PARAMS = {
    "discovery": (
        "RuleSelector | PatternSelector | StateSelector | GraphSelector | list | None",
        "Генератор или список, заранее обученный на отдельном периоде. В сравнение входят его выходы и явно указанные `features`. Служебные поля автоматически не добавляются. Колонки должны иметь разные имена.",
    ),
    "context": (
        "DataFrame | None",
        "Прошлые события до первого момента анализируемой выборки. Для обученных генераторов по журналу. Метки не нужны.",
    ),
    "discover_rules.options": (
        "kwargs",
        "Именованные аргументы конструктора RuleSelector, включая `features`, `search` и `method`.",
    ),
    "discover_sequences.kwargs": (
        "kwargs",
        "Параметры PatternSelector. Задайте `entity`, `time` и хотя бы один источник `events` или `values`.",
    ),
    "discover_sequences.data": (
        "DataFrame",
        "Журнал с одной строкой на событие. Время решения задайте как datetime или строку ISO.",
    ),
    "RuleSelector.bins": (
        "int",
        "Число квантильных интервалов от 2 до 254. Порогам соответствуют условия ≤ и >. Пропуски проверяются отдельно.",
    ),
    "RuleSelector.max_categories": (
        "int",
        "Число наиболее частых значений, для которых строятся условия равенства, отдельно для каждого поля.",
    ),
    "RuleSelector.method": SCORING,
    "RuleSelector.features": (
        "sequence | None",
        "Явные источники условий. При None используются доступные столбцы за вычетом цели, условий и базы, переданных по имени. Исключайте идентификаторы и признаки, которые появятся позже.",
    ),
    "RuleSelector.search": (
        "str",
        "`beam` сохраняет лучшие префиксы, `rit` пересекает положительные строки, `mcts` исследует дерево условий. `hybrid` начинает с RIT и продолжает MCTS.",
    ),
    "RuleSelector.budget": (
        "int",
        "Общий предел числа уникальных проверок, включая отсечённые по поддержке. В hybrid до 40% выделяется на RIT.",
    ),
    "max_depth": (
        "int",
        "Максимальное число условий в правиле. Один столбец используется не более одного раза.",
    ),
    "beam_width": ("int", "Число расширяемых префиксов на уровне beam."),
    "min_support": (
        "int",
        "Минимальное число наблюдений с выполненным условием, совпадением шаблона или конечным значением агрегата.",
    ),
    "min_positives": (
        "int",
        "Минимальное число событий положительного класса среди совпадений правила.",
    ),
    "max_overlap": (
        "float",
        "Порог сходства Жаккара с ранее выбранными правилами в (0, 1]. При 1 удаляются только точные дубли масок.",
    ),
    "refine": (
        "int | None",
        "Для Bias Scan уточнить точное отношение правдоподобий у лучших по приближению, как минимум top_k. None включает уточнение всех прошедших поддержку.",
    ),
    "memory_mb": (
        "int",
        "Лимит кэша битовых масок в МиБ. Входные данные, результаты и рабочие векторы учитываются отдельно.",
    ),
    "PatternSelector.method": (
        "str | sequence",
        "`patterns` для цепочек, `intervals` для статистик между границами, оба имени списком. `auto` включает поиск по всем заданным источникам.",
    ),
    "PatternSelector.budget": (
        "int",
        "Предельное число оцениваемых столбцов, общее для двух семейств, полей, окон и статистик.",
    ),
    "PatternSelector.top_k": (
        "int | None",
        "Максимум выбранных признаков. None оставляет все уникальные допустимые с положительным score.",
    ),
    "PatternSelector.fit.X": (
        "DataFrame",
        "События с доступными на момент решения полями. Клиент и время обязательны.",
    ),
    "PatternSelector.transform.X": (
        "DataFrame",
        "Новая порция журнала. Индекс и порядок сохраняются, цель не требуется.",
    ),
    "PatternSelector.entity": (
        "str",
        "Колонка идентификатора субъекта. История разных субъектов не смешивается.",
    ),
    "PatternSelector.time": (
        "str",
        "Колонка времени решения. Доступны только более ранние операции того же субъекта.",
    ),
    "values": ("str | list | None", "Числовые источники агрегатов со смещением."),
    "events": ("str | list | None", "Символьные поля. Цепочки ищутся в каждом источнике отдельно."),
    "max_length": ("int", "Максимальная длина шаблона от 2 до 16 событий."),
    "max_gap": (
        "int | str | None",
        "Сколько событий можно пропустить между соседними элементами либо максимальная пауза. По умолчанию соседние позиции.",
    ),
    "max_span": (
        "int | str | None",
        "Общая ширина шаблона в событиях или максимальная длительность от первого элемента до последнего.",
    ),
    "PatternSelector.windows": (
        "sequence | 'auto'",
        "Глубины в событиях или длительности. Для интервалов обе границы выбираются внутри одной шкалы с добавлением нуля.",
    ),
    "PatternSelector.aggregations": (
        "sequence",
        "Статистики числовых интервалов из каталога функций истории.",
    ),
    "pattern_features": (
        "sequence",
        "`presence`, `count`, `recency` для уже завершённых шаблонов.",
    ),
    "score": SCORING,
    "as_of": (
        "datetime | str | None",
        "Время обучения. При указанной дате нужны строго более ранние операция и доступность её метки.",
    ),
    "PatternSelector.fit.label_available_at": (
        "str | None",
        "Колонка даты получения метки. Используйте вместе с as_of вместо label_delay.",
    ),
    "PatternSelector.fit.label_delay": (
        "duration | None",
        "Постоянная задержка разметки с as_of. Для разных сроков используйте label_available_at.",
    ),
}
for key in ("label_delay", "label_available_at"):
    PARAMS["discover_sequences." + key] = PARAMS["PatternSelector.fit." + key]
for cls in ("RuleSelector", "PatternSelector"):
    fn = "discover_rules" if cls == "RuleSelector" else "discover_sequences"
    for prefix in (cls, cls + ".fit", fn):
        PARAMS[prefix + ".baseline"] = BASE
    PARAMS[cls + ".conditional"] = (
        "sequence | None",
        "Условные поля для MI и MDL. Bias Scan проверяет переданный прогноз. Отдельно эти поля к нему не подгоняются.",
    )
    PARAMS[cls + ".set_fit_request.baseline"] = ROUTING
for field in ("as_of", "label_available_at", "label_delay"):
    PARAMS["PatternSelector.set_fit_request." + field] = ROUTING
PARAMS["PatternSelector.set_transform_request.context"] = ROUTING

RULES = """X = events[["amount", "channel", "fee"]]
y = events["fraud"]
fs = ms.RuleSelector(budget=40, top_k=3, device="cpu")
"""
PATTERNS = """X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.PatternSelector(entity="client", time="at", events="channel",
                        values="amount", windows=[1, 3, 5], budget=32, device="cpu")
"""
API = {}
for cls, fn, setup, title, intro, call in [
    (
        "RuleSelector",
        "discover_rules",
        RULES,
        "Поиск логических правил",
        "Фиксирует пороги и выводит индикаторы сочетаний условий. Каждый индикатор можно перенести в SQL.",
        'rules = ms.discover_rules(events.iloc[:1200], "fraud", features=["amount", "channel"],\n                          method="mdl", search="hybrid", budget=60, device="cpu")\nprint(rules.report_.head(3))',
    ),
    (
        "PatternSelector",
        "discover_sequences",
        PATTERNS,
        "Поиск шаблонов и интервалов",
        "Оценивает завершённые цепочки и сравнивает интервалы с разными началом и концом.",
        """patterns = ms.discover_sequences(events.iloc[:1200], "fraud",
    entity="client", time="at", events=["channel"], values="amount",
    windows=[1, 3, 5], max_length=3, device="cpu")
print(patterns.transform(events.iloc[1200:], context=events.iloc[:1200]).head())""",
    ),
]:
    sections = [
        (
            "Проверка на будущем",
            "`report_` относится к периоду поиска. Передайте обученный объект через `discovery` в `select`, `quick_select` или `recommend` на других строках. Для отчёта используйте `ms.visualize(fs)` и графики `ranking`, `support`, `observed`.",
        )
    ]
    out = "Оценщик с полями `report_` и `selected_features_`. На новых данных вызовите `transform`."
    links = ["recommend", "select", "visualize"]
    API[fn] = (title, intro, cls, out, call, sections, [cls, *links])
    API[cls] = (
        title + " в конвейере",
        intro,
        cls,
        out,
        setup + "fs.fit(X, y)\nprint(fs.report_.head(3))",
        sections,
        [fn, *links],
    )
    members = {
        "fit": (
            "Обучение генератора",
            "Отбирает определения по тренировочным строкам. Для массива прогнозов используйте `baseline` в fit.",
            cls,
            out,
            "fs.fit(X, y)\nprint(fs.selected_features_)",
        ),
        "fit_transform": (
            "Получение обучающей матрицы",
            "Обучение и вычисление на тех же строках. Для проверки оставьте отдельный период.",
            "DataFrame",
            "Колонки в порядке рейтинга.",
            "print(fs.fit_transform(X, y).head())",
        ),
        "transform": (
            "Применение формул",
            "Используются только уже отобранные определения. Цель не нужна.",
            "DataFrame",
            "Те же индексы, что у X. При пустом выборе нет столбцов.",
            "fs.fit(X.iloc[:1600], y.iloc[:1600])\nprint(fs.transform(X.iloc[1600:]"
            + (", context=X.iloc[:1600]" if cls == "PatternSelector" else "")
            + ").head())",
        ),
        "get_params": (
            "Параметры конструктора",
            "Прочитайте настройки без обученных формул.",
            "dict",
            "Имена параметров и их значения.",
            "print(fs.get_params()['budget'])",
        ),
        "set_params": (
            "Изменить параметры",
            "После изменения заново вызовите fit.",
            cls,
            "Оценщик с новыми настройками.",
            "print(fs.set_params(top_k=2).fit_transform(X, y).shape)",
        ),
        "set_fit_request": (
            "Передача скора",
            "Маршрутизация метаданных scikit-learn.",
            cls,
            "Обновлённые запросы.",
            "from sklearn import config_context\nwith config_context(enable_metadata_routing=True):\n    fs.set_fit_request(baseline=True)\n    print(fs.get_metadata_routing())",
        ),
    }
    for name in ("get_feature_names_out", "set_output", "get_metadata_routing"):
        label, desc, kind, res, code = history.MEMBERS[name]
        members[name] = (
            label.replace("агрегатов", "признаков"),
            desc,
            kind.replace("SequenceSelector", cls),
            res,
            code,
        )
    if cls == "RuleSelector":
        members["to_sql"] = (
            "Правила для SQL",
            "Условия CASE WHEN для конечных чисел, строк и NULL. Предварительно согласуйте типы, пропуски и сравнение строк в СУБД.",
            "dict",
            "Имена колонок и соответствующие выражения SQL.",
            "print(fs.fit(X, y).to_sql())",
        )
    else:
        label, desc, _, res, code = history.MEMBERS["set_transform_request"]
        members["set_transform_request"] = (label, desc, cls, res, code)
    for name, entry in members.items():
        API[f"{cls}.{name}"] = (*entry[:4], setup + entry[4], [], [cls, fn])
