"""API reference for historical graphs, discrete state models and shapelets."""

import generation
import history

GROUP = "Графы и состояния"

TARGET = (
    "column | array-like",
    "Имя колонки или вектор бинарных меток в порядке строк. В оцениваемой части нужны оба класса. Индекс Series должен совпадать с индексом таблицы.",
)
JOURNAL = (
    "pandas.DataFrame",
    "Журнал с одной строкой на операцию. В момент решения должны быть известны идентификатор клиента, время и значения текущих связей.",
)
HISTORIES = (
    "pandas.DataFrame",
    "События в длинной таблице с ключами `entity` и `time` или уже прошлые наблюдения в массивах по строкам. Задайте хотя бы один источник из `events` или `values`.",
)
PARAMS = {
    "discover_graphs.kwargs": (
        "keyword arguments",
        "Параметры GraphSelector. Обязательны `entity`, `time`, `links`. Для риска по известным исходам передайте также `risk_label` и `label_available_at`.",
    ),
    "GraphSelector.entity": (
        "str",
        "Колонка идентификатора клиента или другого субъекта. Пропуски недопустимы.",
    ),
    "GraphSelector.time": (
        "str",
        "Колонка времени решения в формате datetime или ISO. События с одинаковым временем не видят друг друга.",
    ),
    "GraphSelector.links": (
        "str | Sequence[str]",
        "Например, `['device', 'merchant']`. Каждый столбец задаёт отдельный двудольный граф. Пропущенный ключ даёт NaN и не создаёт ребро.",
    ),
    "GraphSelector.windows": (
        "str | None | Sequence",
        "От 1 до 32 разных длительностей. Окно `'6h'` охватывает [t − 6 часов, t). `None` использует всё доступное прошлое. `'auto'` задаёт одни и семь суток. Количество операций здесь не применяется.",
    ),
    "GraphSelector.aggregations": (
        "str | Sequence[str]",
        "`pair_count`, `entity_degree`, `link_degree`, `shared_neighbors`, `temporal_paths`. При наличии двух полей разметки доступны также `link_risk` и `neighbor_risk`. Режим `'auto'` включает все доступные варианты.",
    ),
    "GraphSelector.max_neighbors": (
        "int",
        "Сколько последних различных соседей обходить с каждой стороны при поиске косвенных связей. Лимит может уменьшить число найденных совпадений. Прямые счётчики и `link_risk` точны независимо от него.",
    ),
    "GraphSelector.risk_label": (
        "str | None",
        "Колонка исходов для распространения риска. На оцениваемых строках значения должны совпадать с исходными метками цели. Требует `label_available_at`.",
    ),
    "GraphSelector.label_available_at": (
        "str | None",
        "Колонка с моментом появления результата. Для графового риска учитываются только результаты, ставшие известными строго до прогноза. NaT означает неизвестный исход. С `as_of` можно ограничить обучение по дате разметки и без `risk_label`.",
    ),
    "GraphSelector.transform.X": (
        "pandas.DataFrame",
        "Новые события с ключами графа и временем. Если меток нет, для риска используются только раскрытые исходы из `context`. Для обновления риска в новой порции нужны обе колонки разметки.",
    ),
    "GraphSelector.transform.context": (
        "pandas.DataFrame | None",
        "Более ранний журнал. Максимальное время контекста должно быть строго меньше минимального времени X. Без контекста расчёт начинается с пустого графа.",
    ),
    "StateSelector.entity": history.SHARED["entity"],
    "StateSelector.time": history.SHARED["time"],
    "StateSelector.timestamps": history.SHARED["timestamps"],
    "StateSelector.order": history.SHARED["order"],
    "StateSelector.events": (
        "str | Sequence[str] | None",
        "Категориальные источники для марковских моделей. Каждая колонка задаёт свой поток символов. Пропуск и категории вне обученного словаря получают разные коды.",
    ),
    "StateSelector.values": (
        "str | Sequence[str] | None",
        "Числовые источники. Для марковских моделей отдельное значение кодируется по обучающим границам, для shapelets используются последовательные числовые фрагменты. Не повторяйте имена из `events`.",
    ),
    "StateSelector.method": (
        "str | Sequence[str]",
        "`'markov'` оценивает переходы, `'hmm'` моделирует скрытые состояния, `'shapelets'` ищет близкие по форме фрагменты в `values`. Допустим список. `'auto'` включает все подходящие методы.",
    ),
    "StateSelector.windows": (
        "int | str | None | Sequence",
        "До 64 разных окон. Целое число задаёт последние N событий, длительность требует дат. `None` берёт доступную историю в пределах `max_history`. `'auto'` задаёт 5, 10 и 20 событий.",
    ),
    "StateSelector.budget": (
        "int",
        "Общий предел оцениваемых колонок. Распределяется между методами и источниками. При малом бюджете часть сочетаний может не попасть в поиск.",
    ),
    "StateSelector.n_states": (
        "int",
        "Количество скрытых состояний HMM от 2 до 12. Номера состояний не задают порядок риска и могут измениться при переобучении.",
    ),
    "StateSelector.n_iter": (
        "int",
        "Число итераций алгоритма Баума — Велша от 1 до 100. Модель обучается по наблюдаемым символам.",
    ),
    "StateSelector.max_symbols": (
        "int",
        "Размер словаря марковской модели от 3 до 256, включая служебные коды. Для чисел используются до восьми групп плюс пропуск.",
    ),
    "StateSelector.max_train_events": (
        "int",
        "Предел числа прошлых наблюдений для обучения каждой марковской модели. Истории разделяются на независимые блоки до 64 событий. При превышении лимита берётся случайная выборка блоков.",
    ),
    "StateSelector.max_history": (
        "int",
        "Предел длины каждого окна от 1 до 4096 наблюдений. Сохраняются последние позиции. Ограничение действует также для длительности и `None`.",
    ),
    "StateSelector.shapelet_lengths": (
        "tuple[int, ...] | list[int]",
        "Уникальные длины числовых шаблонов от 3 до 64. Фрагмент должен целиком помещаться в окно. Пропуски и постоянные значения внутри фрагмента исключают его из сравнения.",
    ),
    "StateSelector.transform.X": (
        "pandas.DataFrame",
        "Новый журнал или массивы в том же формате и порядке элементов, что при обучении. Нужны ключи, даты и источники выбранных колонок. Цель не требуется.",
    ),
    "StateSelector.transform.context": history.PARAMS["SequenceSelector.transform.context"],
    "discover_states.kwargs": (
        "keyword arguments",
        "Параметры StateSelector. Для журнала задайте `entity` и `time`, для готовых массивов оставьте `entity=None`. В обоих случаях укажите `values` или `events`.",
    ),
}

for cls, fn, table in (
    ("GraphSelector", "discover_graphs", JOURNAL),
    ("StateSelector", "discover_states", HISTORIES),
):
    PARAMS[fn + ".data"] = table
    PARAMS[fn + ".target"] = TARGET
    PARAMS[cls + ".score"] = generation.SCORING
    PARAMS[cls + ".conditional"] = generation.PARAMS["PatternSelector.conditional"]
    PARAMS[cls + ".min_support"] = (
        "int",
        "Минимум обучающих строк с конечным значением признака. Нули учитываются. Условие не ограничивает число положительных меток.",
    )
    PARAMS[cls + ".top_k"] = generation.PARAMS["PatternSelector.top_k"]
    PARAMS[cls + ".device"] = (
        "str",
        "Доступный ускоритель для поддерживаемых операций MI. По умолчанию `'auto'`. Сами признаки рассчитываются на CPU.",
    )
    PARAMS[cls + ".config"] = (
        "Config | None",
        "Параметры оценки кандидатов, включая разбиение чисел на группы, учёт условий и нормировку MI.",
    )
    PARAMS[cls + ".baseline"] = generation.BASE
    PARAMS[cls + ".get_feature_names_out.input_features"] = (
        "array-like | None",
        "Если переданы имена исходных колонок, они должны совпасть с именами и порядком входа при обучении.",
    )
    for prefix in (cls + ".fit", fn):
        PARAMS[prefix + ".baseline"] = generation.BASE
        PARAMS[prefix + ".as_of"] = generation.PARAMS["as_of"]
    for prefix in (cls + ".fit", cls + ".fit_transform"):
        PARAMS[prefix + ".X"] = table
        PARAMS[prefix + ".y"] = TARGET
    extras = ", `label_available_at`, `label_delay`" if cls == "StateSelector" else ""
    PARAMS[cls + ".fit_transform.fit_params"] = (
        "keyword arguments",
        f"Параметры `fit` для текущей части данных. Допустимы `baseline`, `as_of`{extras}.",
    )
    for name in ("baseline", "as_of"):
        PARAMS[f"{cls}.set_fit_request.{name}"] = generation.ROUTING
    PARAMS[cls + ".set_transform_request.context"] = generation.ROUTING

for name in ("label_available_at", "label_delay"):
    for prefix in ("discover_states", "StateSelector.fit"):
        PARAMS[f"{prefix}.{name}"] = generation.PARAMS["PatternSelector.fit." + name]
    PARAMS["StateSelector.set_fit_request." + name] = generation.ROUTING

GRAPH_SETUP = """X = events[["client", "at", "channel"]]
y = events["fraud"]
fs = ms.GraphSelector(
    entity="client", time="at", links="channel", windows=["6h", "1d"],
    top_k=3, device="cpu",
)
"""
STATE_SETUP = """X = events[["client", "at", "channel", "amount"]]
y = events["fraud"]
fs = ms.StateSelector(
    entity="client", time="at", events="channel", values="amount",
    windows=[5, 10], budget=20, top_k=3, device="cpu",
)
"""

CHECK = (
    "Оценка на будущем периоде",
    "Рейтинг в `report_` получен при обучении. Для проверки отложите следующий период и передайте обученный объект как `discovery` в `select`, `quick_select` или `recommend`. Для журнала передайте также `context`. Для обзора оценок вызовите `ms.visualize(fs)`.",
)
GRAPH_SECTIONS = [
    (
        "Какие связи учитываются",
        "Для текущей пары A–Q учитываются только более ранние операции. `pair_count` считает прошлые обращения A к Q. Степени вершин считают разных соседей. `shared_neighbors` считает других пользователей Q, которые встречались с A на ином объекте P. Для `temporal_paths` требуется последовательность A–P → B–P → B–Q со строго возрастающим временем. Каждый B засчитывается один раз.",
    ),
    (
        "Риск и доступность меток",
        "`link_risk` оценивает долю положительных исходов на Q. `neighbor_risk` считает эту долю на других объектах у соседей Q, исключая A. В обоих случаях нужны исходы с известным временем раскрытия строго до текущего решения. Без известных исходов результат равен NaN.",
    ),
    (
        "Как читать поддержку",
        "`support` считает строки с конечным значением, `active_rows` — строки со значением больше нуля, `positives` — положительные метки среди строк с конечным значением.",
    ),
    CHECK,
]
STATE_SECTIONS = [
    (
        "Вероятности переходов и состояний",
        "`markov` оценивает неожиданность перехода как отрицательный логарифм вероятности, долю смен символа и энтропию следующего символа. Для `hmm` в каждом окне выполняется прямая фильтрация от левой границы. Признаки `state_0`, `state_1` и далее дают вероятности состояний в конце окна.",
    ),
    (
        "Сходство формы",
        "Из прошлых наблюдений обоих классов выбираются короткие числовые фрагменты. Для каждого образца в `template` ищется минимальное среднеквадратическое расстояние после раздельной стандартизации образца и фрагментов окна. Чем ближе к нулю, тем больше сходство. Если нет подходящего фрагмента, результат равен NaN.",
    ),
    (
        "Какие наблюдения доступны",
        "В журнале используются только более ранние операции клиента. Для массивов лучше передать времена элементов через `timestamps`, чтобы проверить отсутствие будущих значений. Без меток времени вход должен уже содержать только прошлые данные.",
    ),
    CHECK,
]

API = {}
for cls, fn, setup, title, intro, sections, call in (
    (
        "GraphSelector",
        "discover_graphs",
        GRAPH_SETUP,
        "Поиск графовых признаков",
        "Проверьте, связаны ли с целью прошлые контакты клиента с объектом, общие соседи или риск по уже известным исходам.",
        GRAPH_SECTIONS,
        """past = events.iloc[:1600].copy()
past["known"] = past["at"] + pd.Timedelta("2h")
future = events.iloc[1600:][["client", "at", "channel"]]
graph = ms.discover_graphs(
    past, "fraud", entity="client", time="at", links="channel",
    risk_label="fraud", label_available_at="known", as_of=future["at"].min(),
    windows=["1d"], top_k=3, device="cpu",
)
print(graph.report_[["feature", "support", "active_rows", "selected"]])
print(graph.transform(future, context=past).head())""",
    ),
    (
        "StateSelector",
        "discover_states",
        STATE_SETUP,
        "Поиск переходов, скрытых состояний и формы сигнала",
        "Сравните марковскую цепь, скрытую марковскую модель и расстояния до коротких шаблонов в истории.",
        STATE_SECTIONS,
        """states = ms.discover_states(
    cells.iloc[:1600], "fraud", events="channels", values="past",
    time="at", timestamps="when", windows=[5, "3h"],
    method=["markov", "hmm", "shapelets"], top_k=3, device="cpu",
)
future = cells.iloc[1600:][["at", "when", "channels", "past"]]
print(states.report_[["feature", "kind", "score", "selected"]].head())
print(states.transform(future).head())""",
    ),
):
    trained = "Обученный объект с рейтингом `report_` и выходными именами `selected_features_`."
    links = ["select", "recommend", "visualize", "PatternSelector", "SequenceSelector"]
    API[fn] = (title, intro, cls, trained, call, sections, [cls, *links])
    API[cls] = (
        title + " в конвейере",
        intro,
        cls,
        "Оценщик с заданными параметрами. Вызовите `fit` до расчёта на новых строках.",
        setup + "fs.fit(X, y)\nprint(fs.report_.head(3))",
        sections,
        [fn, *links],
    )
    members = {
        "fit": (
            "Обучение по доступным меткам",
            "Оценивает кандидаты по обучающей части. Передайте момент отсечения через `as_of`. Сведения о доступности меток нужны при задержке разметки.",
            cls,
            trained,
            'cutoff = X["at"].iloc[1600]\nfs.fit(X, y, as_of=cutoff)\nprint(fs.selected_features_)',
        ),
        "fit_transform": (
            "Обучение и расчёт на тех же строках",
            "Вызывает `fit`, затем преобразует весь переданный X. Для независимой оценки оставьте следующий период отдельно.",
            "pandas.DataFrame",
            "Значения выбранных признаков в исходном порядке строк.",
            "print(fs.fit_transform(X, y).head())",
        ),
        "transform": (
            "Применение к новым событиям",
            "Использует зафиксированные определения. Предыстория не сохраняется в оценщике. Обновляйте её при переходе к следующей порции журнала.",
            "pandas.DataFrame",
            "Только выбранные столбцы с индексом X. При пустом выборе результат имеет ноль столбцов.",
            """fs.fit(X.iloc[:1600], y.iloc[:1600])
future = X.iloc[1600:]
generated = fs.transform(future, context=X.iloc[:1600])
assert generated.index.equals(future.index)
print(generated.head())""",
        ),
        "set_fit_request": (
            "Передача прогноза и времени отсечения",
            "Настройте запросы метаданных `fit` у внешнего оценщика scikit-learn. Для прямого вызова `fit` маршрутизация не требуется.",
            cls,
            "Оценщик с обновлёнными запросами.",
            """from sklearn import config_context
with config_context(enable_metadata_routing=True):
    fs.set_fit_request(baseline=True, as_of=True)
    print(fs.get_metadata_routing())""",
        ),
        "set_params": (
            "Изменение параметров",
            "После изменения настроек повторите обучение.",
            cls,
            "Тот же оценщик с новыми настройками.",
            "fs.set_params(top_k=2).fit(X, y)\nprint(fs.get_feature_names_out())",
        ),
    }
    for member in (
        "get_feature_names_out",
        "get_metadata_routing",
        "get_params",
        "set_output",
        "set_transform_request",
    ):
        label, desc, kind, result, code = history.MEMBERS[member]
        members[member] = (
            label.replace("агрегатов", "признаков"),
            desc,
            kind.replace("SequenceSelector", cls),
            result,
            code,
        )
    for name, entry in members.items():
        API[f"{cls}.{name}"] = (*entry[:4], setup + entry[4], [], [cls, fn])
