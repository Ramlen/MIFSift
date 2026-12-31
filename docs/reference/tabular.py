"""Справочник по очистке и генерации табличных признаков."""

GROUP = "Табличные признаки"
LABELS = (
    "str | int | array-like | None",
    "Имя столбца, позиция в массиве или вектор меток. Индекс Series должен совпадать "
    "с индексом таблицы. Среди доступных меток нужно от 2 до 128 классов. "
    "Без цели доступны формулы по строкам без рейтинга и ограничения `top_k`.",
)
TRAIN = (
    "DataFrame | array-like",
    "Непустая обучающая таблица. При передаче отдельного вектора меток исключите цель "
    "из входов. Для геометрии расположите строки от старых событий к новым.",
)
FUTURE = (
    "DataFrame | array-like",
    "Новые строки с источниками выбранных формул и сохраняемыми полями. Для массива "
    "сохраните число и порядок входов. При геометрии обязателен заданный при обучении "
    "столбец `time` со временем строго после конца обучения. Метки не требуются.",
)
OPTIONS = {
    "features": (
        "str | int | sequence | None",
        "Источники формул. По умолчанию все поля, кроме указанной цели, столбцов "
        "времени и `conditional`. Укажите список явно, чтобы исключить идентификаторы "
        "и другие служебные поля. Порядок влияет на перебор пар и выбор среди копий.",
    ),
    "conditional": (
        "str | int | sequence | None",
        "Защищённые входы базовой модели. Их учитывает условная MI при оценке "
        "формул. Не включайте их в `features`. Генератор не строит по ним формулы.",
    ),
    "categorical": (
        "str | int | sequence | None",
        "Поля, которые нужно считать категориями, например числовые коды. "
        "Строки, логические значения и тип category распознаются автоматически.",
    ),
    "effort": (
        "str",
        "`light`, `medium` и `heavy` задают набор операций и три лимита. "
        "На формулы отводится 48, 160 или 512 мест, на каждую категориальную "
        "колонку берутся 3, 6 или 12 частых значений по равномерной сетке до 65 536 строк, для MI выбираются до "
        "4096, 8192 или 16384 строк. Для недостающих классов добавляются примеры.",
    ),
    "feature_set": (
        "str",
        "`interpretable` оставляет построчные формулы. `all` также разрешает "
        "геометрию по классам при наличии числовых входов и меток в `medium` или `heavy`.",
    ),
    "operations": (
        "str | sequence[str] | None",
        "Явный список операций без повторов заменяет стандартный набор. Например, "
        "`['product', 'log', 'gate']`. Семейство `geometry` включается целиком "
        "и требует `feature_set='all'`, меток и уровня от `medium`.",
    ),
    "top_k": (
        "int | None",
        "Положительный предел числа новых колонок по рейтингу MI. Нужна цель. "
        "Сохраняются только конечные положительные оценки при ненулевом покрытии. "
        "`None` возвращает все построенные формулы, в том числе с нулевой оценкой.",
    ),
    "keep_original": (
        "bool",
        "Добавить перед новыми полями сначала `conditional`, затем прошедшие "
        "очистку входы `features`. Эти поля не расходуют `top_k`.",
    ),
    "time": (
        "str | int | None",
        "Колонка времени событий без пропусков в неубывающем порядке. "
        "События с одинаковой меткой времени остаются в одном блоке. "
        "Без `time` в `fit_transform` геометрия рассчитывается по порядку строк. "
        "Для применения к новым данным укажите `time` уже при обучении.",
    ),
    "label_available_at": (
        "str | int | None",
        "Время появления метки, не раньше события. Требует `time` и цель. Для соседей "
        "метка должна стать известна строго до начала блока. В рейтинг MI и итоговый "
        "набор опор входят метки, известные к концу обучения включительно. "
        "`NaT` означает неизвестную метку. Без столбца метка доступна сразу.",
    ),
    "n_blocks": (
        "int",
        "Число последовательных блоков для геометрии на обучении, от 2. "
        "При короткой истории или совпадающем времени блоков может быть меньше. "
        "Чем больше блоков, тем чаще обновляются опоры и масштабирование.",
    ),
    "max_per_class": (
        "int | None",
        "Положительный предел числа опор в каждом классе. По умолчанию 256 для "
        "`medium` и 1024 для `heavy`. Выборка равномерная без возвращения.",
    ),
    "budget": (
        "int | None",
        "Положительный лимит кандидатов до ранжирования вместо лимита `effort`. "
        "Сначала резервируются места под всю запрошенную геометрию. Если их "
        "не хватает, возникнет ошибка. Остальные операции чередуются.",
    ),
    "batch_size": (
        "int",
        "Число строк в порции `transform_batches` и верхний предел размера "
        "запроса при расчёте расстояний. Должно быть положительным.",
    ),
    "random_state": (
        "int",
        "Неотрицательное начальное значение генератора для выборки строк под MI "
        "и выбора опор каждого класса.",
    ),
    "config": (
        "Config | None",
        "Настройки оценки MI на CPU, включая нормировку. `feature_batch_size` "
        "управляет числом формул в порции, `threads` ограничивает число потоков, "
        "`pair_memory_mb` ограничивает рабочую память для расстояний в пределах 64 МБ.",
    ),
}

PARAMS = {
    "clean_features.features": (
        "str | int | sequence | None",
        "Проверяемые столбцы в порядке приоритета. Остальные сохраняются без проверки. "
        "По умолчанию проверяются все поля, кроме `conditional`.",
    ),
    "clean_features.conditional": (
        "str | int | sequence | None",
        "Защищённые поля вне списка кандидатов. При совпадении с ними удаляется "
        "кандидат. Сами защищённые поля всегда сохраняются.",
    ),
    "clean_features.return_report": ("bool", "Вернуть также таблицу решений по кандидатам."),
    "generate_features.target": LABELS,
    "generate_features.return_report": ("bool", "Вернуть также таблицу всех проверенных формул."),
    "FeatureGenerator.fit.X": TRAIN,
    "FeatureGenerator.fit.y": LABELS,
    "FeatureGenerator.fit_transform.X": TRAIN,
    "FeatureGenerator.fit_transform.y": LABELS,
    "FeatureGenerator.transform.X": FUTURE,
    "FeatureGenerator.transform_batches.X": FUTURE,
    "FeatureGenerator.get_feature_names_out.input_features": (
        "array-like | None",
        "Если переданы, имена и порядок входов должны совпадать с `feature_names_in_`.",
    ),
}
for prefix in ("FeatureGenerator", "generate_features"):
    PARAMS.update({f"{prefix}.{arg}": spec for arg, spec in OPTIONS.items()})

FORMULAS = [
    (
        "Базовые операции",
        "`light` строит произведение `product`, разность `difference`, квадрат `square`, "
        "знаковый логарифм `log` по формуле `sign(x) × ln(1 + |x|)`, индикатор пропуска "
        "`missing` и индикаторы частых категорий `indicator`.",
    ),
    (
        "Поиск взаимодействий",
        "Для бинарной цели в режиме auto поиск пар активируется при top_k и более восьми очищенных входах или двух категориальных полях. В pair_report_ виден выигрыш логарифмического прогноза на второй части истории. Повторяемые пары получают приоритет в рамках budget. Столбцы без сильного одиночного эффекта также участвуют. Режим guided включает дополнительный поиск редких условий. Наиболее сильные пары не обязаны давать лучший набор для модели.",
    ),
    (
        "Явные операции над парами",
        "`xor` проверяет, что истинно ровно одно условие, `both` требует оба. Пропущенное значение не удовлетворяет условию. `same` сравнивает категории и даёт NaN при пропуске. `relative_gap` равен |x−y|/(|x|+|y|), `log_ratio` равен ln(1+|x|)−ln(1+|y|). Укажите их в operations. Предварительный поиск также может предложить xor и both автоматически.",
    ),
    (
        "Дополнительные операции",
        "`medium` добавляет отношение в обе стороны `ratio`, сумму `sum`, модуль `abs`, "
        "знаковый корень `sqrt` по формуле `sign(x) × √|x|`, модуль разности `absdiff` "
        "и значение числового поля внутри категории `gate`. Вне категории `gate` даёт "
        "ноль. Для незнакомого уровня все соответствующие индикаторы равны нулю.",
    ),
    (
        "Расширенный набор",
        "`heavy` добавляет обратную величину `inverse`, минимум `minimum`, максимум "
        "`maximum`, относительную разность `contrast` по формуле `(x − y) / (|x| + |y|)` "
        "и длину вектора `hypot` по формуле `√(x² + y²)`. При делении на ноль или "
        "неконечном результате числовой формулы возвращается `NaN`.",
    ),
]
GEOMETRY = [
    (
        "Что считается соседом",
        "Для `geometry` каждая опора принадлежит уже размеченному событию из более "
        "раннего блока. На доступных к началу блока строках повторяется очистка "
        "числовых координат. Если все они исключены, значения геометрии равны `NaN`. "
        "Евклидово расстояние измеряется по оставшимся входам после "
        "вычитания медианы и деления на межквартильный размах опор. При нулевом "
        "размахе используется стандартное отклонение. Константы и пропуски "
        "получают нулевую координату.",
    ),
    (
        "Расстояния и граница классов",
        "В `medium` для каждого класса рассчитываются расстояние до ближайшей опоры "
        "`nearest` и среднее по трём ближайшим `mean_distance`. Обозначим это "
        "среднее через D. `log_margin` равен `ln(1 + D ближайшего другого класса) "
        "− ln(1 + D данного класса)`. Положительное значение означает, что данный "
        "класс ближе. Без опор класса или без соперника для сравнения получится `NaN`.",
    ),
    (
        "Локальное окружение",
        "`heavy` добавляет `log_distance`, логарифм единицы плюс среднее расстояние "
        "до 10 ближайших опор класса, `local_center`, расстояние до центра его 32 "
        "ближайших опор, и `neighbor_share`, долю класса среди 16 ближайших опор всех "
        "классов. Из-за лимита опор доля может отличаться от вероятности события. "
        "Если опор меньше, берутся доступные. Для двух классов `log_margin` и "
        "`neighbor_share` рассчитываются только для второго класса в порядке сортировки.",
    ),
]
REPORT = [
    (
        "Как читать отчёт",
        "`feature` даёт имя колонки, `operation` и `sources` указывают операцию и входы. "
        "`formula` показывает расчёт, `description` поясняет смысл. Для построчных "
        "формул `interpretable=True` и `reference='row'`. Для соседей `reference='past_only'`, "
        "`class_label` и `k` указывают класс и запрошенное число соседей.",
    ),
    (
        "Как выбираются колонки",
        "При наличии цели `metric` и `score` показывают меру и оценку MI, `coverage` "
        "даёт долю конечных значений на проверенных строках, `rank` начинается с 1. "
        "При равенстве выше стоит первая формула. `selected` и `reason` показывают "
        "решение. Выход сохраняет порядок генерации. Для оценки выигрыша модели "
        "оставьте отдельный период вне обучения генератора.",
    ),
    (
        "Объём поиска",
        "В атрибутах таблицы отчёта (`attrs`) записаны число кандидатов `n_evaluated` "
        "и число строк для рейтинга `n_scored`. При `truncated=True` часть формул не поместилась в "
        "`budget`. Чтобы проверить конкретную гипотезу, сузьте `features` и `operations`.",
    ),
]

API = {
    "clean_features": (
        "Очистка входных столбцов",
        "Убирает полностью пустые колонки, константы и точные копии. "
        "Передайте только предикторы или перечислите кандидатов в `features`.",
        "DataFrame | tuple[DataFrame, DataFrame]",
        "Таблица с сохранением индекса, типов и исходного порядка столбцов. При "
        "`return_report=True` второй элемент содержит по строке на кандидата.",
        """X = df.drop(columns="fraud").assign(copy=df.amount, empty=np.nan, flag=1)
train, report = ms.clean_features(
    X.iloc[:1800], conditional=["amount"], return_report=True,
)
print(report[["feature", "selected", "reason", "duplicate_of"]])
future = X.iloc[1800:].loc[:, train.columns]
assert train.columns.equals(future.columns)""",
        [
            (
                "Основание решения",
                "`reason` принимает значения `empty`, `constant`, `duplicate` или "
                "`selected`. Для копии `duplicate_of` указывает сохранённое поле. "
                "Значения должны совпадать во всех строках, включая позиции пропусков. "
                "Поле с одним наблюдаемым значением и пропусками сохраняется, поскольку "
                "само наличие пропуска может быть информативно.",
            ),
            (
                "Применение схемы",
                "Выберите столбцы на обучении и перенесите список в следующие периоды. "
                "Внутри кросс-валидации повторяйте очистку на обучающих строках каждого "
                "разбиения. Для проверки близких по смыслу полей используйте "
                "`dependence_report` и `prune_redundancy`.",
            ),
        ],
        ["generate_features", "FeatureGenerator", "dependence_report", "prune_redundancy"],
    ),
    "generate_features": (
        "Формулы и оценка новых признаков",
        "За один вызов очищает входы, строит признаки и при наличии цели оценивает "
        "их по MI. Для применения тех же формул в будущем используйте `FeatureGenerator`.",
        "DataFrame | tuple[DataFrame, DataFrame]",
        "Обучающая матрица с исходным индексом. При `return_report=True` второй "
        "элемент описывает все рассмотренные формулы, включая исключённые.",
        """Z, report = ms.generate_features(
    df, "fraud", features=["amount", "velocity", "channel"],
    operations=["product", "log", "ratio", "gate"],
    top_k=4, return_report=True,
)
fields = ["feature", "formula", "score", "selected"]
print(report.sort_values("rank")[fields].to_string(index=False))
print(Z.head(3))""",
        [*FORMULAS, *GEOMETRY, *REPORT],
        ["FeatureGenerator", "FeatureGenerator.fit_transform", "clean_features", "mi", "Config"],
    ),
    "FeatureGenerator": (
        "Генератор для scikit-learn",
        "Обучается на одной части данных и воспроизводит выбранные формулы на новых "
        "строках. Для обучения модели используйте `fit_transform`. Для следующих "
        "периодов вызывайте `transform`.",
        "FeatureGenerator",
        "Необученный трансформер. В Pipeline он повторяет обучение на каждом разбиении.",
        """from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline

X = df[["amount", "velocity", "noise"]].assign(
    t=pd.date_range("2025-01-01", periods=len(df), freq="h")
)
y = df["fraud"]
pipe = make_pipeline(
    ms.FeatureGenerator(time="t", feature_set="all", keep_original=True, top_k=8),
    HistGradientBoostingClassifier(max_iter=30, random_state=42),
)
pipe.fit(X.iloc[:1800], y.iloc[:1800])
chosen = pipe[0].report_.query("selected")
print(chosen[["feature", "formula", "score"]].to_string(index=False))
print(pipe.predict_proba(X.iloc[1800:])[:3, 1])""",
        [
            (
                "Состояние после обучения",
                "`cleaning_` содержит решения по исходным полям, `report_` описывает "
                "формулы. В `selected_features_` входят только новые колонки. "
                "`get_feature_names_out()` перечисляет весь результат. "
                "`feature_names_in_` и `n_features_in_` хранят имена и число входов.",
            ),
            *FORMULAS,
            *GEOMETRY,
            *REPORT,
        ],
        ["generate_features", "clean_features", "Config", "MIFSiftSelector"],
    ),
}

SETUP = """X = df.drop(columns="fraud")
train, future = X.iloc[:1800], X.iloc[1800:]
y = df["fraud"].iloc[:1800]
"""
MEMBERS = {
    "fit": (
        "Определить формулы и опоры",
        "Очищает источники, выбирает уровни категорий, оценивает формулы при наличии "
        "меток и сохраняет опоры выбранных геометрических признаков для будущих строк.",
        "FeatureGenerator",
        "Тот же объект после обучения. Если нужна обучающая матрица, вызовите "
        "`fit_transform` вместо повторного применения опор к своим же строкам.",
        """gen = ms.FeatureGenerator(conditional=["velocity"], top_k=5)
gen.fit(train, y)
print(gen.cleaning_)
print(gen.report_.sort_values("rank")[["formula", "score"]].head())""",
    ),
    "fit_transform": (
        "Построить обучающую матрицу",
        "Геометрия каждого блока использует только опоры из более ранних блоков "
        "с доступными метками. В первом блоке все расстояния пропущены. Очистка, "
        "список категорий и выбор формул относятся ко всей обучающей части. "
        "Повторяйте обучение внутри каждого временного разбиения.",
        "pandas.DataFrame",
        "Обучающие строки в исходном порядке. Сохраните этот результат для обучения "
        "модели. Повторный `transform` с итоговыми опорами предназначен для будущих строк.",
        """events = train.assign(t=pd.date_range("2025-01-01", periods=len(train), freq="h"))
events["known"] = events["t"] + pd.Timedelta("24h")
gen = ms.FeatureGenerator(
    feature_set="all", operations="geometry", effort="heavy",
    time="t", label_available_at="known", n_blocks=6, max_per_class=128,
)
Z = gen.fit_transform(events, y)
print(gen.report_[["operation", "class_label", "k", "coverage"]])
print(Z.iloc[[0, -1]])""",
    ),
    "transform": (
        "Применить формулы к новому периоду",
        "Список формул и опоры зафиксированы. Новые строки не пополняют набор соседей. "
        "Для геометрии задайте `time` при обучении. Время каждой новой строки "
        "должно быть строго позже конца обучения.",
        "pandas.DataFrame",
        "Поля из `get_feature_names_out()` с индексом новых строк.",
        """events = X.assign(t=pd.date_range("2025-01-01", periods=len(X), freq="h"))
gen = ms.FeatureGenerator(time="t", feature_set="all", operations="geometry")
Z_train = gen.fit_transform(events.iloc[:1800], y)
Z_future = gen.transform(events.iloc[1800:])
assert Z_train.columns.equals(Z_future.columns)
print(Z_future.head(3))""",
    ),
    "transform_batches": (
        "Рассчитать новые признаки порциями",
        "Принимает таблицу будущих строк и ограничивает размер каждой выходной порции "
        "через `batch_size`. Для потока входных данных вызывайте метод отдельно "
        "на каждой поступающей таблице.",
        "Iterator[pandas.DataFrame]",
        "Последовательность порций в исходном порядке. Для экономии памяти "
        "обрабатывайте каждую порцию сразу.",
        """gen = ms.FeatureGenerator(operations=["gate", "log"], batch_size=128).fit(train)
for batch in gen.transform_batches(future):
    print(batch.index[0], batch.shape)""",
    ),
    "get_feature_names_out": (
        "Получить имена выходов",
        "Показывает порядок колонок с учётом `keep_original`. Для расшифровки "
        "автоматических имён соедините их с полем `feature` в `report_`.",
        "numpy.ndarray",
        "Одномерный массив имён выходных полей.",
        """gen = ms.FeatureGenerator(operations="product", keep_original=True).fit(train)
print(gen.get_feature_names_out(train.columns))
print(gen.report_[["feature", "formula"]])""",
    ),
    "get_metadata_routing": (
        "Запросить правила передачи метаданных",
        "Показывает, какие дополнительные параметры scikit-learn может направить "
        "трансформеру. Столбцы времени передаются внутри данных.",
        "MetadataRequest",
        "Правила передачи метаданных scikit-learn.",
        "print(ms.FeatureGenerator().get_metadata_routing())",
    ),
    "get_params": (
        "Получить настройки генератора",
        "Позволяет проверить параметры перед клонированием или настройкой Pipeline.",
        "dict",
        "Словарь параметров конструктора без обученных формул и опор.",
        'print(ms.FeatureGenerator(effort="light").get_params(deep=False))',
    ),
    "set_output": (
        "Настроить формат результата",
        "Управляет контейнером `fit_transform` и `transform` через scikit-learn. "
        "Метод `transform_batches` всегда выдаёт порции pandas.",
        "FeatureGenerator",
        "Тот же объект с выбранным форматом вывода.",
        """gen = ms.FeatureGenerator(operations="log").set_output(transform="pandas")
print(gen.fit_transform(train).head(3))""",
    ),
    "set_params": (
        "Изменить настройки генератора",
        "Задаёт параметры конструктора для следующего обучения.",
        "FeatureGenerator",
        "Тот же объект с обновлёнными параметрами. Обучите его заново.",
        """gen = ms.FeatureGenerator().set_params(effort="light", top_k=3)
print(gen.fit(train, y).selected_features_)""",
    ),
}

for name, (title, intro, kind, result, example) in MEMBERS.items():
    API[f"FeatureGenerator.{name}"] = (
        title,
        intro,
        kind,
        result,
        (SETUP if name not in ("get_params", "get_metadata_routing") else "") + example,
        [],
        ["FeatureGenerator", "generate_features"],
    )
