"""Исполняемые примеры для контроля данных и воспроизведения признаков."""

GROUP = "Применение модели"
API = {}
PARAMS = {}


def entry(key, title, intro, kind, output, example, links, notes=()):
    API[key] = (title, intro, kind, output, example, list(notes), links.split())


entry(
    "STREAM_METHODS",
    "Методы для потока",
    "Список имён для select_stream. Его состав отличается от каталога обычного select.",
    "tuple[str, ...]",
    "Имена оценок. Для mrmr нужны повторяемый источник и top_k. Остальным хватает одного чтения.",
    """print(ms.STREAM_METHODS)
table = ms.select_stream(df, "fraud", features=["velocity", "amount"],
                         method=["mi", "iv", "binned_ap", "binned_xi"])
print(table[["method", "feature", "score", "reason"]])""",
    "select_stream streaming METHODS binned_methods",
)

entry(
    "allocate_alerts",
    "Распределение ограниченной очереди",
    "Выбирает объекты по убыванию скора среди уже доступных строк. Совмещает ограничения на число, долю срабатываний и консервативный предел FPR. Действует самое строгое ограничение.",
    "DataFrame или Series[bool]",
    "Индекс сохраняется. `alert` означает допуск, `eligible` означает прохождение порога. `rank` начинается с 1. `tie_size` содержит размер совпадения, `limit` показывает число мест в группе. `reason` объясняет выбор. Если включён предел FPR, `min_negatives` показывает минимальное число отрицательных исходов по условию, `fpr_bound` верхнюю границу при выполнении условия. При `return_mask=True` остаётся только булева серия alert.",
    """s = pd.Series([.9, .8, .8, .5], index=list("abcd"))
r = ms.allocate_alerts(s, max_alerts=2, threshold=.6)
assert r.alert.tolist() == [True, False, False, False]
print(r)
key = [1, 3, 2, 4]
pick = ms.allocate_alerts(s, max_alerts=2, tie_breaker=key, return_mask=True)
assert s.index[pick].tolist() == ["a", "c"]
guard = ms.allocate_alerts(range(1000), max_fpr=.01, max_prevalence=.1)
assert guard.alert.sum() == 9 and guard.min_negatives.iat[0] == 900""",
    "optimize_cutoff decision_cost compare_alerts OperatingPolicy",
    [
        (
            "Равные скоры",
            "Если совпадение не помещается, весь блок получает boundary_tie. Более низкие скоры не занимают освободившиеся места. Заранее заданный независимый ключ разрешает совпадения по возрастанию.",
        ),
        (
            "Когда применять",
            "Внутри одной группы вся очередь должна быть доступна до принятия решения. Использовать оставшуюся часть дня для оценки утренней операции нельзя. Ограничение количества не гарантирует заданный FPR.",
        ),
        (
            "Консервативный предел",
            "Пусть n строк содержат не более floor(n × max_prevalence) положительных исходов. Тогда отрицательных не меньше N = n − floor(n × max_prevalence). Ложных срабатываний не больше размера очереди. При max_fpr < 1 достаточно ограничить очередь числом floor(N × max_fpr). Если доля событий в группе превысит заявленный предел, гарантия теряется.",
        ),
    ],
)
PARAMS.update(
    {
        "allocate_alerts.score": (
            "array-like",
            "Конечные действительные скоры. Чем выше, тем выше приоритет.",
        ),
        "allocate_alerts.max_alerts": (
            "int | mapping | None",
            "Число мест на каждую группу или словарь со всеми наблюдаемыми ключами. Ноль полностью отключает проверки.",
        ),
        "allocate_alerts.max_alert_rate": (
            "float | None",
            "Максимальная доля всех строк группы, включая не прошедшие порог, от 0 до 1. Число мест округляется вниз.",
        ),
        "allocate_alerts.max_fpr": (
            "float | None",
            "От 0 до 1. Требует max_prevalence. Ограничение для невзвешенных долей в каждой полной группе, без использования меток.",
        ),
        "allocate_alerts.max_prevalence": (
            "float | None",
            "Заранее обоснованная верхняя граница фактической доли событий в каждой группе, от 0 включительно до 1 исключительно. Средняя доля в прошлом сама по себе этого не гарантирует.",
        ),
        "allocate_alerts.groups": (
            "array-like | None",
            "Метки групп очереди без пропусков. Один бюджет на всю переданную таблицу при None.",
        ),
        "allocate_alerts.tie_breaker": (
            "array-like | None",
            "Дополнительный ключ без пропусков, уникальный внутри группы при равном скоре. Меньший ключ получает место первым.",
        ),
        "allocate_alerts.threshold": (
            "float",
            "Нижняя граница допуска включительно. При +inf проверки отключены.",
        ),
        "allocate_alerts.return_mask": (
            "bool",
            "Вернуть только решения. В едином пуле без вторичного ключа используется частичное упорядочивание без расчёта всех рангов.",
        ),
    }
)

LOG = """events = pd.DataFrame({
    "client": [1, 1, 1, 1],
    "at": pd.to_datetime(["2025-01-01 09:00", "2025-01-01 10:00",
                          "2025-01-01 10:00", "2025-01-01 11:00"]),
    "amount": [10., 20., 30., 7.],
})
decay = ms.DecayFeatures("client", "at", "amount", half_lives=["1h"],
                         statistics=["mass", "mean", "delta"])
"""
entry(
    "DecayFeatures",
    "История с экспоненциальным затуханием",
    "Считает статистики прошлых значений отдельно для каждого ключа. Вес события равен 2 в степени −возраст/период полураспада. Возраст измеряется по времени события.",
    "DecayFeatures",
    "Трансформер scikit-learn без таргета. После обучения в report_ видны формулы и признак использования текущего значения. Сводка state_summary_ показывает число накопленных ключей, отложенных событий и последнюю границу времени.",
    LOG
    + """out = decay.fit_transform(events)
print(out)
assert out.iloc[1, 0] == out.iloc[2, 0] == .5
assert out.iloc[1, 1] == out.iloc[2, 1] == 10""",
    "TemporalFeatures auto_select DecayFeatures.transform_batches DecayFeatures.save_checkpoint DecayFeatures.load_checkpoint",
    [
        (
            "Условие видимости",
            "Каждая строка представляет одно неизменяемое событие. История учитывает его строго после времени решения и публикации. Одновременные строки не видят друг друга. Для текущих отклонений значение самой операции может быть известно к моменту решения включительно.",
        ),
        (
            "Память",
            "Хранятся моменты для каждого ключа, значения и периода плюс очередь задержанных событий. Объём зависит от числа ключей и задержки. При распределении по частям держите полную историю ключа в одной части. Для версий событий используйте TemporalFeatures.",
        ),
        (
            "Пропуски",
            "Нечисловые значения требуют предварительной обработки. NaN и бесконечности не пополняют историю. При пустой истории масса и сумма равны нулю, остальные статистики не определены. При долгом простое масса может численно обратиться в ноль, относительные моменты сохраняются.",
        ),
    ],
)
PARAMS.update(
    {
        "DecayFeatures.entity": (
            "name | sequence",
            "Одна колонка или составной ключ, например клиент и канал. Пропуски ключа запрещены.",
        ),
        "DecayFeatures.time": ("name", "Время события. По умолчанию также время принятия решения."),
        "DecayFeatures.values": (
            "name | sequence",
            "Числовые значения. Пропуски не меняют историю этого поля.",
        ),
        "DecayFeatures.half_lives": (
            "duration | sequence",
            "Различные положительные интервалы реального времени с единицей, например ['15min', '1d'].",
        ),
        "DecayFeatures.statistics": (
            "sequence[str]",
            "mass — сумма весов, sum — взвешенная сумма, mean — среднее, std — стандартное отклонение без поправки, effective_n — квадрат суммы весов, делённый на сумму квадратов. delta, ratio и zscore сравнивают текущую величину с историей. Деление на ноль даёт NaN.",
        ),
        "DecayFeatures.decision_time": (
            "name | None",
            "Время расчёта, не раньше времени события. Все даты должны быть согласованы по наличию часового пояса.",
        ),
        "DecayFeatures.available_at": (
            "name | None",
            "Момент фактической доступности значений операции. NaT означает, что событие не станет доступно.",
        ),
        "DecayFeatures.prefix": ("str", "Непустое начало имён выходных столбцов."),
        "DecayFeatures.get_feature_names_out.input_features": (
            "array-like | None",
            "Аргумент совместимости со scikit-learn. Имена определяются параметрами трансформера.",
        ),
    }
)
for name, title, intro, kind, code in [
    (
        "save_checkpoint",
        "Сохранить историю и позицию потока",
        "Записывает активные профили и ещё не видимые события в новый локальный файл с контрольной суммой. Выберите позицию следующей необработанной записи. Сохраняйте между порциями в единственном обработчике.",
        "DecayFeatures",
        """from pathlib import Path
from tempfile import TemporaryDirectory
with TemporaryDirectory() as work:
    path = Path(work) / "history.jsonl"
    decay.fit(events[:2]).save_checkpoint(path, position=2)
    assert path.is_file()
    print(decay.state_summary_)""",
    ),
    (
        "load_checkpoint",
        "Восстановить историю с заданной позиции",
        "Заменяет историю только после проверки конфигурации, позиции, структуры записей и контрольной суммы. Применяйте к доверенному локальному снимку. Приложение само перемещает источник к следующей порции.",
        "DecayFeatures",
        """from pathlib import Path
from tempfile import TemporaryDirectory
from sklearn.base import clone
with TemporaryDirectory() as work:
    path = Path(work) / "history.jsonl"
    decay.fit(events[:2]).save_checkpoint(path, position="partition-a/2")
    resumed = clone(decay).load_checkpoint(path, position="partition-a/2")
    out = resumed.partial_fit_transform(events[2:])
    pd.testing.assert_frame_equal(out, decay.transform(events[2:]), check_exact=True)""",
    ),
    (
        "fit",
        "Зафиксировать историю",
        "Запоминает состояние на последней строке по времени. Не материализует тренировочную таблицу.",
        "DecayFeatures",
        "decay.fit(events)\nprint(decay.state_summary_)",
    ),
    (
        "fit_batches",
        "Обучить на порциях",
        "Начинает с пустой истории. Проходит по порциям в порядке времени. Один момент может встретиться на обеих сторонах границы.",
        "DecayFeatures",
        "decay.fit_batches([events[:2], events[2:]])\nprint(decay.state_summary_)",
    ),
    (
        "partial_fit",
        "Продолжить сохранённую историю",
        "Добавляет порцию в обученное состояние. При ошибке исходная история сохраняется. После изменения параметров начните с fit.",
        "DecayFeatures",
        "decay.fit(events[:2]).partial_fit(events[2:])\nprint(decay.state_summary_)",
    ),
    (
        "partial_fit_transform",
        "Рассчитать и продвинуть историю",
        "Начинает с сохранённой истории или с пустой при первом вызове. После успешного расчёта признаки и новое состояние соответствуют одной порции. Не добавляйте эту порцию повторно. Один объект должен обновлять один обработчик.",
        "DataFrame",
        "print(decay.partial_fit_transform(events[:2]))\nprint(decay.partial_fit_transform(events[2:]))",
    ),
    (
        "fit_transform",
        "Получить обучающие признаки",
        "Формирует признаки до добавления текущей операции в историю. Внутри таблицы допускается сортировка с возвратом к исходному порядку.",
        "DataFrame",
        "print(decay.fit_transform(events))",
    ),
    (
        "transform",
        "Применить к следующему отрезку",
        "Учитывает более ранние события из входной порции. Сохранённая история не меняется. Для последовательных порций передайте их в один transform_batches.",
        "DataFrame",
        "decay.fit(events[:1])\nprint(decay.transform(events[1:]))",
    ),
    (
        "transform_batches",
        "Применить к потоку",
        "Порции используют общую рабочую копию истории до конца итератора. Новый вызов снова начинается с сохранённой границы.",
        "iterator[DataFrame]",
        "decay.fit(events[:1])\nprint(pd.concat(decay.transform_batches([events[1:2],events[2:]])))",
    ),
    (
        "get_feature_names_out",
        "Имена статистик",
        "Показывает порядок столбцов после обучения.",
        "ndarray",
        "print(decay.fit(events).get_feature_names_out())",
    ),
    (
        "get_params",
        "Параметры истории",
        "Возвращает параметры конструктора без накопленных значений.",
        "dict",
        "print(decay.get_params())",
    ),
    (
        "set_params",
        "Изменить параметры истории",
        "После изменения параметров необходимо новое обучение.",
        "DecayFeatures",
        "print(decay.set_params(half_lives=['2h']).fit_transform(events))",
    ),
    (
        "get_metadata_routing",
        "Маршрутизация метаданных",
        "Показывает запросы дополнительных данных в Pipeline.",
        "MetadataRequest",
        "print(decay.get_metadata_routing())",
    ),
    (
        "set_output",
        "Формат выхода",
        "Для встраивания в Pipeline с именованными колонками используйте pandas.",
        "DecayFeatures",
        "print(decay.set_output(transform='pandas').fit_transform(events))",
    ),
]:
    key = "DecayFeatures." + name
    entry(
        key,
        title,
        intro,
        kind,
        "Результат соответствует настройкам объекта DecayFeatures.",
        LOG + code,
        "DecayFeatures",
    )
    if name in ("save_checkpoint", "load_checkpoint"):
        PARAMS[key + ".path"] = (
            "str | Path",
            "Локальный путь к новому файлу при записи или готовому снимку при чтении.",
        )
        PARAMS[key + ".position"] = (
            "str | int",
            "Непустая строка или неотрицательное целое число, обозначающее следующую позицию источника. Тип имеет значение. При восстановлении нужна точная копия.",
        )
    if name in (
        "fit",
        "fit_batches",
        "partial_fit",
        "partial_fit_transform",
        "transform",
        "transform_batches",
        "fit_transform",
    ):
        PARAMS[key + ".X"] = (
            "DataFrame | iterable[DataFrame]" if name.endswith("_batches") else "DataFrame",
            "Ключи, даты и значения с уникальными именами. Последовательность порций должна быть хронологической.",
        )
    if name in ("fit", "partial_fit", "partial_fit_transform", "fit_transform"):
        PARAMS[key + ".y"] = (
            "ignored",
            "Не используется. Расчёт зависит только от доступной истории.",
        )
REDUCE = """from sklearn.linear_model import LogisticRegression
X = df[["velocity", "amount", "noise"]].fillna(0)
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
classifier = LogisticRegression(random_state=7)
"""
TRAIN = """X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
"""
FITTED = {
    "ReductionSelector": "ms.ReductionSelector(classifier, sizes=())",
    "FeatureGenerator": 'ms.FeatureGenerator(operations=["product","log"])',
    "MIFSiftSelector": 'ms.MIFSiftSelector(method="mi", top_k=2)',
    "RuleSelector": "ms.RuleSelector(budget=96, top_k=3, min_positives=1)",
    "AutoSelector": 'ms.AutoSelector(effort="light", generation="off")',
}
REPLAY = (
    TRAIN
    + """op = ms.FeatureGenerator(operations=["product", "log"]).fit(train)
plan = op.export_plan()
"""
)
VALIDATE = {
    "X": (
        "DataFrame | array-like",
        "Новая порция без меток в том же входном формате. Для трансформеров с заданными источниками сохраните исходные ключи и время.",
    ),
    "max_missing_increase": (
        "float",
        "Допустимый абсолютный рост доли пропусков. Значение 0.1 означает десять процентных пунктов.",
    ),
    "max_psi": (
        "float",
        "Порог Population Stability Index для зафиксированных групп признака. Минимум 0. Порог зависит от приложения.",
    ),
    "max_unknown_rate": (
        "float",
        "Порог доли ранее не виденных значений среди непустых. Применяется только при полном словаре опорной выборки.",
    ),
    "sample_size": (
        "int",
        "Максимум проверяемых строк в новой порции, от 1 до 65 536. Профиль обучения хранит статистики максимум по 8192 строкам.",
    ),
    "strict": (
        "bool",
        "При True вызывает ValueError при любом предупреждении или ошибке. По умолчанию возвращает таблицу.",
    ),
}
for cls, expr in FITTED.items():
    setup = (
        REDUCE if cls == "ReductionSelector" else TRAIN
    ) + f"op = {expr}.fit(train, y.iloc[:1800])\n"
    entry(
        cls + ".validate_input",
        "Сверка входных данных",
        "Сравнивает типы, заполненность и распределения нужных входов с зафиксированным профилем. Не переобучает модель и не меняет историю.",
        "DataFrame",
        "Для каждого поля смотрите status (ok, warning или error), reasons, n_checked, psi, missing и unknown_rate. Отсутствие колонки и несовместимый тип считаются ошибками.",
        setup
        + """checks = op.validate_input(future, max_psi=.3)
print(checks[["feature", "status", "reasons", "n_checked"]])""",
        cls + " " + cls + ".input_schema_ " + cls + ".export_plan",
        [
            (
                "Границы диагностики",
                "Опора содержит агрегаты обучения. В авторежиме это строки этапа поиска, до подбора и аудита. Для чисел фиксируются децили, для массивов проверяется длина, для категорий сохраняются до 64 частых значений в виде хешей. Остальные попадают в общую группу. Хеширование не обеспечивает анонимность.",
            ),
            (
                "Как читать отчёт",
                "PSI использует сглаживание ½ на группу и отдельную группу пропусков. outside_rate измеряет долю значений вне частого словаря, unknown_rate остаётся NaN при неполном словаре. Диагностика по подвыборке может пропустить редкую ошибку. Для старого объекта без профиля потребуется новое обучение.",
            ),
        ],
    )
    entry(
        cls + ".input_schema_",
        "Входной профиль",
        "Показывает исходные поля, необходимые для применения текущего набора.",
        "DataFrame",
        "Имя, тип, вид профиля, размерность, объём опоры и доля пропусков.",
        setup + "print(op.input_schema_)",
        cls + " " + cls + ".validate_input",
    )
    entry(
        cls + ".export_plan",
        "Сохранение вычислений без модели",
        "Выделяет замороженные формулы, индикаторы правил и исходные столбцы. Если нужен исторический банк, эмбеддинги или состояние, используйте обученный трансформер.",
        "FeaturePlan",
        "План повторяет выходные имена и порядок для именованного DataFrame. Пустой и неподдерживаемый планы отклоняются.",
        setup
        + """plan = op.export_plan()
print(plan.report_)
pd.testing.assert_frame_equal(plan.transform(future), op.transform(future))""",
        cls + " FeaturePlan FeaturePlan.load",
    )
    PARAMS.update({cls + ".validate_input." + key: v for key, v in VALIDATE.items()})
    PARAMS[cls + ".export_plan.path"] = (
        "str | PathLike | None",
        "Дополнительно создать новый файл UTF-8. Существующий файл не заменяется.",
    )

entry(
    "FeaturePlan",
    "Переносимый план признаков",
    "Читает описание формул из текста JSON. Объект не обучается. Для локального файла используйте FeaturePlan.load.",
    "FeaturePlan",
    "Неизменяемый план формата mifsift-features/1. Требует MIFSift и основные зависимости для расчёта.",
    REPLAY
    + """other = ms.FeaturePlan(plan.to_json())
cols = other.required_features_
out = other.transform(future[cols])
pd.testing.assert_frame_equal(out, op.transform(future))
print(other.report_)""",
    "AutoSelector.export_plan FeatureGenerator.export_plan MIFSiftSelector.export_plan RuleSelector.export_plan",
    [
        (
            "Что хранится",
            "План содержит имена, типы, операции, пороги и значения категорий. Обработчик разрешает только известные операции и не исполняет выражения. Размер JSON ограничен 8 МиБ. Проверяйте происхождение файла и ограничивайте доступ к содержимому.",
        ),
        (
            "Что остаётся отдельно",
            "План не содержит модель классификации, калибровку, историю, обучающие строки и профиль мониторинга. Для validate_input сохраните обученный объект. Используйте тот же словарь категорий и формат пропусков при загрузке исходных данных.",
        ),
    ],
)
PARAMS.update(
    {
        "FeaturePlan.json_text": ("str", "Строка UTF-8 в формате плана. Не путь к файлу."),
        "FeaturePlan.load.path": ("str | PathLike", "Путь к локальному JSON."),
        "FeaturePlan.to_json.path": (
            "str | PathLike | None",
            "Необязательный путь к новому файлу. Существующий файл защищён от перезаписи.",
        ),
        "FeaturePlan.transform.X": (
            "DataFrame",
            "Исходные поля с уникальными именами и совместимыми типами. Дополнительные столбцы игнорируются.",
        ),
        "FeaturePlan.transform_batches.X": (
            "DataFrame | iterable[DataFrame]",
            "Одна таблица или поток порций. Каждая порция обязана содержать все входы плана.",
        ),
        "FeaturePlan.transform_batches.batch_size": (
            "int",
            "Верхняя граница числа строк выходной порции. Должна быть положительной.",
        ),
    }
)
for name, title, kind, intro, code in [
    (
        "report_",
        "Формулы плана",
        "DataFrame",
        "Для каждого результата показывает имя поля, операцию, источники и формулу для чтения человеком.",
        "print(plan.report_)",
    ),
    (
        "input_schema_",
        "Типы плана",
        "DataFrame",
        "Имена, типы и флаг числового преобразования. Статистика распределений сюда не входит.",
        "print(plan.input_schema_)",
    ),
    (
        "required_features_",
        "Зависимости плана",
        "list",
        "Минимальный список исходных полей для расчёта формул.",
        "print(plan.required_features_)",
    ),
    (
        "load",
        "Прочитать файл с планом",
        "FeaturePlan",
        "Проверяет формат, аргументы, уникальность ключей JSON, имена и зависимости перед использованием.",
        """from pathlib import Path
from tempfile import TemporaryDirectory
with TemporaryDirectory() as work:
    path = Path(work) / "features.json"
    plan.to_json(path)
    restored = ms.FeaturePlan.load(path)
    print(restored.transform(future).shape)""",
    ),
    (
        "to_json",
        "Сериализация в JSON",
        "str",
        "Возвращает текст плана. При передаче пути одновременно записывает файл.",
        "print(plan.to_json()[:120])",
    ),
    (
        "get_feature_names_out",
        "Имена на выходе",
        "ndarray",
        "Имена расположены в точном порядке столбцов, ожидаемом моделью.",
        "print(plan.get_feature_names_out())",
    ),
    (
        "transform",
        "Вычислить по плану",
        "DataFrame",
        "Применяет зафиксированные операции. Сохраняет индекс строк и порядок выходных столбцов.",
        "print(plan.transform(future).head())",
    ),
    (
        "transform_batches",
        "Вычислить по плану частями",
        "iterator[DataFrame]",
        "Даёт порции до batch_size строк. Передавайте их следующему обработчику по мере чтения.",
        "for part in plan.transform_batches(future, batch_size=256):\n    print(len(part))",
    ),
]:
    entry("FeaturePlan." + name, title, intro, kind, intro, REPLAY + code, "FeaturePlan")
PAIR = (
    "str",
    "`'auto'` сравнивает пары по повторяемому выигрышу на более поздних строках. `'ordered'` пропускает этот предварительный поиск. `'guided'` запрашивает его явно и при редком классе разрешает дополнительно подобрать хвостовые границы и отдельные категории на ранних строках. Результаты видны в pair_report_.",
)
for cls in ("AutoSelector", "auto_select", "FeatureGenerator", "generate_features"):
    PARAMS[cls + ".pair_search"] = PAIR
for cls in ("AutoSelector", "auto_select"):
    PARAMS[cls + ".search_mode"] = (
        "str",
        "`'adaptive'` позволяет быстро отсеять часть дополнительных наборов при большом поиске heavy. `'full'` сравнивает варианты в пределах бюджета без предварительного отсева. В обоих режимах окончательные оценки и аудит используют полную проверку.",
    )
    PARAMS[cls + ".positive_label"] = (
        "scalar | None",
        "Явно задаёт событие для бинарной цели на обучающем участке. По умолчанию используется второй из двух отсортированных классов. Сохраняется в positive_label_.",
    )
for key, typ, desc in [
    (
        "max_alerts",
        "int | None",
        "Верхняя граница числа срабатываний в проверяемой выборке. Считаются строки. Для наборов разного объёма удобнее max_alert_rate.",
    ),
    (
        "max_alert_rate",
        "float | None",
        "Предел доли веса срабатываний среди всех наблюдений, от 0 до 1. Для жёсткого ограничения очереди при применении используйте allocate_alerts.",
    ),
    (
        "min_monetary_recall",
        "float",
        "Минимальная доля суммы потерь по событиям, покрытая выбранными срабатываниями, от 0 до 1.",
    ),
    (
        "feature_costs",
        "mapping | None",
        "Дополнительная цена исходного поля для каждой оцениваемой строки. Если словарь задан, каждому используемому полю нужна цена, включая бесплатные поля с ценой 0. Неоценённые наборы исключаются.",
    ),
    (
        "feature_resources",
        "mapping | None",
        "Связи исходных полей с одним или несколькими общими ресурсами. Стоимость ресурса в наборе учитывается один раз.",
    ),
    (
        "resource_costs",
        "mapping | None",
        "Стоимость каждого общего ресурса на одну строку. Укажите все ресурсы из feature_resources.",
    ),
    (
        "generation_cost",
        "float",
        "Единая неотрицательная цена расчёта одной используемой производной колонки на строку. Сюда входят используемые выходы явных builders.",
    ),
    (
        "max_feature_cost",
        "float | None",
        "Жёсткий предел цены признаков на одну строку. При отсутствии доступного оценённого варианта непустого предложения обучение прерывается.",
    ),
    (
        "validation_periods",
        "int",
        "От 1 до 32. На блоке сравнения и на аудите проверяются также последовательные периоды с целыми группами совпавших времён. Без часов используется порядок строк.",
    ),
    (
        "min_pass_fraction",
        "float",
        "Требуемая доля успешных периодов в (0, 1]. Одновременно обязательна проверка на всём блоке. Период без обоих классов не проходит.",
    ),
]:
    PARAMS["OperatingPolicy." + key] = (typ, desc)
PATH_OPTIONS = {
    "estimator": (
        "estimator",
        "Клонируемый бинарный классификатор с fit, classes_ и predict_proba. Получает таблицу в исходных типах и ответы 0/1. Фиксируйте начальное состояние генераторов. Для автоматического пути нужны важности.",
    ),
    "features": (
        "sequence | None",
        "Разрешённые исходные столбцы без обязательных. По умолчанию все поля кроме цели, условных и метаданных явного временного плана. Исключите идентификаторы и недоступные атрибуты.",
    ),
    "conditional": (
        "sequence | None",
        "Обязательные столбцы, сохраняемые на каждом шаге. Они входят в размеры наборов и в выход трансформера.",
    ),
    "sizes": (
        "'auto' | sequence[int]",
        "Размеры с учётом обязательных полей. По умолчанию ширина уменьшается вдвое с округлением вверх, не более 8 шагов. Вручную можно перечислить до 16 размеров. Пустая последовательность отключает рекурсивное сокращение.",
    ),
    "proposals": (
        "mapping | None",
        "До 16 дополнительных именованных наборов, определённых без меток подбора и аудита. Обязательные поля добавляются автоматически, дубликаты наборов пропускаются.",
    ),
    "importance_getter": (
        "callable | None",
        "Функция от обученного классификатора, возвращающая одну важность на каждое входное поле в том же порядке. Используются модули. По умолчанию feature_importances_, иначе coef_. Для расширения числа столбцов внутри модели агрегируйте важности сами.",
    ),
    "positive_label": (
        "scalar | None",
        "Класс события на первом отрезке. По умолчанию последний после сортировки двух обучающих классов.",
    ),
    "max_ap_loss": (
        "float",
        "Допустимая абсолютная потеря AP в диапазоне от 0 до 1. Используется в сравнении с полным набором и при выборе по близости к лучшей допустимой AP.",
    ),
    "safety": (
        "float",
        "Неотрицательный множитель стандартной ошибки парной разности AP при удалении блоков. Ноль оставляет сравнение точечных оценок. Это эвристический запас.",
    ),
    "on_unconfirmed": (
        "str",
        "`'warn'` оставляет результат подбора с предупреждением при отказе на аудите. `'raise'` прерывает обучение, без повторного выбора.",
    ),
}
PATH_SPLIT = (
    "AsOfSplit | tuple | None",
    "Три непустые последовательные части для обучения, подбора и контроля. По умолчанию по порядку строк 60%, 20%, 20%. Передайте as_of_split для общих дат и созревания исходов или три отсортированных массива позиций.",
)
SET = REDUCE + "fs = ms.ReductionSelector(classifier, max_ap_loss=.005)\n"
for cls in ("ReductionSelector", "reduction_path"):
    PARAMS.update({cls + "." + name: v for name, v in PATH_OPTIONS.items()})
    code = (
        SET + "fs.fit(train, y.iloc[:1800])\n"
        if cls == "ReductionSelector"
        else REDUCE
        + "fs = ms.reduction_path(train, y.iloc[:1800], estimator=classifier, max_ap_loss=.005)\n"
    )
    entry(
        cls,
        "Сокращение с проверкой полной модели",
        "Строит путь рекурсивного исключения столбцов с переоценкой важностей. Проверяет меньшие наборы против всех разрешённых полей на той же модели. Поддерживает бинарные задачи.",
        "ReductionSelector",
        "После fit доступны report_ с результатами на подборе, audit_ с единственным решением, n_fits_, split_sizes_, positive_label_, selected_features_ и confirmed_features_. Модель классификации для дальнейшего применения обучите отдельно.",
        code
        + 'print(fs.report_[["source", "width", "ap", "delta", "paired_se", "eligible", "selected"]])\nprint(fs.audit_.T)',
        "ReductionSelector.fit ReductionSelector.transform ReductionSelector.get_support ReductionSelector.validate_input FeaturePlan as_of_split",
        [
            (
                "Правило выбора",
                "Оставляются варианты, для которых ΔAP + max_ap_loss ≥ safety × paired_se по сравнению с полным набором. Выбирается самый узкий в пределах max_ap_loss от лучшей допустимой AP. Сравнение парное и служит правилом устойчивости. Заключения о статистической эквивалентности из него не следуют.",
            ),
            (
                "Контроль",
                "Только победитель и полный набор переобучаются на том же первом отрезке. Требуется точное совпадение прогнозов подбора. reference оставляет полный набор. confirmed означает, что сокращение прошло контроль. При insufficient или unconfirmed подтверждённый список пуст.",
            ),
        ],
    )
PARAMS["reduction_path.split"] = PARAMS["ReductionSelector.fit.split"] = PATH_SPLIT
PARAMS["ReductionSelector.fit_transform.fit_params"] = (
    "keyword arguments",
    "Дополнительные аргументы fit. Допускается split с позициями текущей обучающей части.",
)
PARAMS["ReductionSelector.set_fit_request.split"] = (
    "bool | None | str",
    "Запрос метаданных split в scikit-learn. Внутренние индексы должны соответствовать текущему фолду.",
)
PARAMS["ReductionSelector.get_feature_names_out.input_features"] = (
    "array-like | None",
    "Исходные имена в обучающем порядке. Для NumPy можно задать имена вместо позиций.",
)
PARAMS["ReductionSelector.transform.X"] = (
    "DataFrame | array-like",
    "Для именованной таблицы достаточно выбранных полей. Массиву нужен исходный порядок и ширина.",
)
for name, title, intro, kind, code in [
    (
        "fit",
        "Построить путь сокращения",
        "Обучает модели только на ранней части. Следующие две части используются для выбора и контроля.",
        "ReductionSelector",
        "fs.fit(train, y.iloc[:1800])\nprint(fs.n_fits_, fs.split_sizes_)",
    ),
    (
        "fit_transform",
        "Получить сокращённые данные",
        "Выбирает набор и применяет маску ко всем переданным строкам. Для внешней проверки оставьте отдельный период.",
        "DataFrame | ndarray",
        "print(fs.fit_transform(train, y.iloc[:1800]).shape)",
    ),
    (
        "transform",
        "Применить сокращение",
        "Сохраняет порядок исходных полей и типы колонок DataFrame. Не требует повторного обучения.",
        "DataFrame | ndarray",
        "fs.fit(train,y.iloc[:1800])\nprint(fs.transform(future).head())",
    ),
    (
        "get_support",
        "Маска исходных столбцов",
        "Показывает маску или позиции всех сохранённых полей, включая условные.",
        "ndarray",
        "fs.fit(train,y.iloc[:1800])\nprint(fs.get_support(indices=True))",
    ),
    (
        "get_feature_names_out",
        "Имена сокращённого набора",
        "Показывает возвращаемые поля в исходном порядке.",
        "ndarray",
        "fs.fit(train,y.iloc[:1800])\nprint(fs.get_feature_names_out())",
    ),
    (
        "get_params",
        "Параметры сокращения",
        "Возвращает параметры конструктора и при deep=True вложенной модели.",
        "dict",
        "print(fs.get_params(deep=False))",
    ),
    (
        "set_params",
        "Изменить параметры",
        "Задаёт новые параметры модели или пути перед следующим fit.",
        "ReductionSelector",
        "print(fs.set_params(estimator__C=.5, sizes=[2]))",
    ),
    (
        "get_metadata_routing",
        "Запрос метаданных",
        "Описывает передачу метаданных при обучении в Pipeline.",
        "MetadataRequest",
        "print(fs.get_metadata_routing())",
    ),
    (
        "set_fit_request",
        "Передача разбиения",
        "Настраивает маршрутизацию параметра split в совместимом пайплайне.",
        "ReductionSelector",
        "from sklearn import config_context\nwith config_context(enable_metadata_routing=True):\n    fs.set_fit_request(split=True)\n    print(fs.get_metadata_routing())",
    ),
    (
        "set_output",
        "Формат выхода",
        "Включает именованные выходы pandas внутри пайплайна.",
        "ReductionSelector",
        "fs.set_output(transform='pandas')\nprint(fs.fit_transform(train, y.iloc[:1800]).shape)",
    ),
]:
    entry(
        "ReductionSelector." + name,
        title,
        intro,
        kind,
        intro,
        SET + code,
        "ReductionSelector reduction_path",
    )
entry(
    "compare_alerts",
    "Парное сравнение решений при неизвестных исходах",
    "Для двух зафиксированных очередей на одних строках определяет, насколько сильно запоздалые метки ещё могут поменять разницу качества и расходов.",
    "DataFrame",
    "По четыре строки на блок. Поле `metric` содержит total_cost, recall, fpr или monetary_recall. Колонки `baseline_lower`, `baseline_upper`, `candidate_lower`, `candidate_upper` ограничивают показатели каждой модели. `delta_lower` и `delta_upper` ограничивают парную разницу candidate минус baseline. Поля rows, known, pending, baseline_alerts, candidate_alerts, baseline_only, candidate_only, changed_pending содержат невзвешенные количества.",
    """early = ms.compare_alerts(
    [1, 0, None, None], [1, 1, 1, 1], [1, 0, 1, 0],
    fn_cost=[20, 2, 1, 9], fp_cost=1, review_cost=1,
).set_index("metric")
print(early[["status", "changed_pending", "delta_lower", "delta_upper"]])
assert early.loc["total_cost", ["delta_lower", "delta_upper"]].tolist() == [-4, 6]
assert early.loc["recall", "delta_lower"] == -0.5""",
    "allocate_alerts decision_cost audit_cutoff diagnose_drift",
    [
        (
            "Как читать status",
            "observed означает отсутствие неизвестной массы для показателя. bounded допускает неизвестные исходы. may_be_undefined ограничивает только варианты с ненулевым знаменателем. При undefined дробь не определена ни при одном варианте и границы пусты.",
        ),
        (
            "Границы применимости",
            "Для каждой метрики перебираются допустимые крайние исходы по четырём парам решений на одной группе объектов. Метка одной строки одинакова для двух очередей. Требуются фиксированные решения, цены и веса. Это диапазон на заданных строках, без доверительного уровня, оценки будущего риска или причинного эффекта.",
        ),
    ],
)
PARAMS.update(
    {
        "compare_alerts.y": (
            "array-like",
            "Общие метки 0 или 1. Пропуски остаются неизвестными, но строки участвуют в расчёте.",
        ),
        "compare_alerts.baseline": (
            "array-like",
            "Замороженные решения действующей модели, 1 означает проверку, 0 означает пропуск.",
        ),
        "compare_alerts.candidate": (
            "array-like",
            "Решения новой модели 0/1 по тем же операциям в том же порядке.",
        ),
        "compare_alerts.available_at": (
            "array-like | None",
            "Когда исход стал известен. NaT считается неизвестным. Передавайте вместе с cutoff.",
        ),
        "compare_alerts.cutoff": (
            "datetime-like | None",
            "Строгая верхняя граница появления меток. Очереди должны быть уже сформированы к этому моменту.",
        ),
        "compare_alerts.blocks": (
            "array-like | None",
            "Идентификаторы групп без пропусков. При None получается один блок. Группы выводятся в порядке первого появления.",
        ),
        "compare_alerts.fp_cost": (
            "float | array-like",
            "Дополнительная цена ложной тревоги, общая или по строкам.",
        ),
        "compare_alerts.fn_cost": (
            "float | array-like",
            "Цена пропущенного положительного события, общая или по строкам. Для денежной полноты задаёт дополнительный вес положительных случаев.",
        ),
        "compare_alerts.review_cost": (
            "float | array-like",
            "Стоимость любой проверки независимо от исхода, одна или по строкам.",
        ),
        "compare_alerts.baseline_feature_cost": (
            "float",
            "Цена расчёта признаков исходной модели на каждую строку.",
        ),
        "compare_alerts.candidate_feature_cost": (
            "float",
            "Цена расчёта признаков новой модели на каждую строку.",
        ),
        "compare_alerts.sample_weight": (
            "array-like | None",
            "Известные неотрицательные веса строк для метрик и расходов. В каждом блоке сумма положительна, по умолчанию везде единицы.",
        ),
    }
)
