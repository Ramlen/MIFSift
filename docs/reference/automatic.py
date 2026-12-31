"""Executable examples of automatic selection, including deployment and costs."""

import generation
import history

GROUP = "Авторежим"
EFFORT = (
    "str",
    "`light` сравнивает MI и ANOVA, простые окна и частоты. `medium` добавляет mRMR, Extra Trees и генерацию взаимодействий. `heavy` расширяет поиск до пар, состояний, фрагментов и двух методов оптимизации набора. Внутри запуска кандидаты сравниваются на одном периоде. На больших таблицах усилие влияет на объём выборки и число горизонтов.",
)
SCHEMA = (
    "mapping | None",
    "Роли полей. При неоднозначности задайте `entity` и `time`, `links` для связей, `events` и `values` для колонок журнала. `sequences` и `symbols` задают массивы прошлых чисел и категорий. `label_available_at` задаёт время разметки. `features` перечисляет исходные кандидаты, `ignore` исключает поля. `{'mode':'table', 'time':'at'}` задаёт таблицу с часами событий без клиентской истории.",
)
CONTEXT = (
    "DataFrame | None",
    "Предыстория в порядке времени, заканчивающаяся строго раньше первой строки X. При её отсутствии генератор для нового периода использует сохранённый конец истории без меток.",
)
FILE_INPUT = (
    "DataFrame | array-like | BatchSource",
    "Таблица, массив или источник файла. Для `BatchSource` обучайте через `fit` и применяйте через `transform_batches`. Укажите имя цели среди читаемых полей или передайте согласованный вектор.",
)
TABULAR = (
    "bool",
    "Включает очистку пустых, постоянных и совпадающих входов. Разрешает формулы и при наличии времени события расстояния до более ранних наблюдений с известной меткой в `medium` и `heavy`. False отключает эти операции. Для работы только с исходными полями с сохранением очистки используйте `generation='off'`.",
)
GENERATION = (
    "str",
    "`'auto'` выбирает семейства по доступным данным и повторяемости сигнала на ранних строках. `'always'` разрешает все подходящие для схемы и усилия семейства, как в 0.10.4. `'off'` оставляет только исходные столбцы, включая отказ от истории и правил. Два явных режима отключают дополнительный подбор компактного набора. Общие проверки времени и памяти сохраняются.",
)
ON_UNCONFIRMED = (
    "str",
    "`'warn'` оставляет неподтверждённое непустое предложение с предупреждением. `'raise'` прерывает обучение с ValueError, если нет набора или подтверждённого выигрыша над константой. В обоих случаях окончательная проверка выполняется один раз, после выбора.",
)
REVIEW = (
    "str",
    "`'auto'` сравнивает семьи признаков по блокам, предлагает сокращение и отдельно перепроверяет новый сигнал. `'report'` вычисляет диагностику без изменения исходного предложения. `'off'` отключает этот этап. В двух последних режимах сохраняется полный бюджет поиска предыдущей версии.",
)
FAMILY = (
    "str",
    "`'auto'` сравнивает наборы по семействам генераторов на общих блоках подбора. В heavy при малом числе примеров проверяется устойчивость замены к исключению блоков. `'report'` сохраняет таблицу `family_tournament_` без замены предложения. `'off'` отключает турнир, как в 0.10.7. Явные builders сравниваются и при generation='off'.",
)
POLICY = (
    "OperatingPolicy | None",
    "При None остаётся обычный отбор по AP. Для бинарной цели `OperatingPolicy` дополнительно сравнивает наборы по полноте, доле найденной суммы или стоимости с ограничениями на FPR, полноту, число проверок и бюджет расчёта. Передайте цены числами или именами служебных колонок.",
)
PARAMS = {
    "AutoSelector.policy": POLICY,
    "auto_select.policy": POLICY,
    "OperatingPolicy.max_fpr": (
        "float",
        "Верхняя граница доли ложных срабатываний среди отрицательных объектов, от 0 до 1 включительно.",
    ),
    "OperatingPolicy.min_recall": (
        "float",
        "Нижняя граница доли обнаруженных положительных событий, от 0 до 1 включительно.",
    ),
    "OperatingPolicy.objective": (
        "str",
        "`'recall'` отдаёт приоритет максимальной полноте, затем минимальным расходам. `'cost'` ставит на первое место минимальные средние расходы, затем полноту. `'monetary_recall'` максимизирует долю обнаруженной суммы, затем полноту и экономию.",
    ),
    "OperatingPolicy.fp_cost": (
        "float | str",
        "Дополнительная цена ложной тревоги. Неотрицательное конечное число или имя столбца цен.",
    ),
    "OperatingPolicy.fn_cost": (
        "float | str",
        "Потеря при пропуске события. Неотрицательное конечное число или имя столбца цен.",
    ),
    "OperatingPolicy.review_cost": (
        "float | str",
        "Цена проверки для каждого срабатывания. Неотрицательное конечное число или имя столбца цен.",
    ),
    "OperatingPolicy.protect_ap": (
        "bool",
        "Если исходный набор и замена проходят все ограничения, по умолчанию действует защита ранжирования. При отсутствии роста полноты и доли пойманной суммы замена отклоняется, если AP на сравнении упала больше чем на одну парную блочную ошибку либо упала и ошибка недоступна. Это эвристика, имеющая приоритет даже перед экономией. False оставляет чистое сравнение по цели.",
    ),
    "OperatingPolicy.max_candidates": (
        "int",
        "Лимит сравниваемых наборов до очистки избыточности, от 1 до 64. В лимит входит исходная рекомендация. После устранения повторов и проверки памяти строк в отчёте может быть меньше.",
    ),
    "AutoSelector.family_tournament": FAMILY,
    "auto_select.family_tournament": FAMILY,
    "AutoSelector.review": REVIEW,
    "auto_select.review": REVIEW,
    "AutoSelector.generation": GENERATION,
    "auto_select.generation": GENERATION,
    "AutoSelector.on_unconfirmed": ON_UNCONFIRMED,
    "auto_select.on_unconfirmed": ON_UNCONFIRMED,
    "AutoSelector.tabular": TABULAR,
    "auto_select.tabular": TABULAR,
    "AutoSelector.fit.X": FILE_INPUT,
    "auto_select.data": FILE_INPUT,
    "AutoSelector.transform_batches.X": (
        "DataFrame | array-like | BatchSource | iterator | callable",
        "Таблица, массив, источник, итератор порций или функция без аргументов, возвращающая порции. Передайте все исходные поля, необходимые для выбранных формул. Метки не нужны.",
    ),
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
OPERATING = (
    "Ограничения FPR, полноты и стоимости",
    "При заданном `policy` смотрите `operating_trials_` для сравнения наборов и `operating_audit_` для проверки победителя на последнем периоде. `tuning_feasible` показывает соблюдение заданных ограничений на подборе, `feasible` относится к аудиту. Для итогового решения проверьте также `audit_` и `confirmed_features_`. Порог `operating_threshold_` относится к внутренней модели. После обучения своей модели заново откалибруйте порог на её скорах.",
)
INFO = [
    OPERATING,
    (
        "Как ограничивается поиск",
        "`pair_report_` сравнивает пары с лучшим одиночным разбиением на более позднем участке поиска. В heavy `nonlinear_report_` показывает устойчивые немонотонные кандидаты. В режиме adaptive `previews_` отражает предварительное сравнение дополнительных вариантов. Оценки этих малых моделей не попадают в итоговый score.",
    ),
    (
        "Смена направления",
        "При review='auto' и сильном развороте бинарного ранжирования на подборе возможна замена набора одним исходным полем с повторяемой пользой. Условие, сравнение AUC и AP и решение указаны в `reversal_`. Это эвристика до аудита. При заданном policy или взвешенной выборке замена отключена.",
    ),
    (
        "Устойчивость и вклад",
        "`stability_` и `stability_blocks_` показывают частоту отбора по блокам. `shadow_report_` оценивает совпадения с шумом на каждом пороге. Выбор кандидатов адаптивен, гарантии FDR здесь нет. `family_loco_` содержит изменения AP при исключении группы, поля или пересмотре свежего сигнала. В `passport_` собраны источники, статистики и вклад финалистов. Лимиты и пропуски отражены в `review_budget_`.",
    ),
    (
        "Как принято решение",
        "`generation_plan_` показывает запуски и пропуски с причинами. `signal_report_` сравнивает одиночные поля и пары на второй части поиска, `selection_checks_` объясняет дополнительные сравнения с компактным набором. Это эвристики подбора. `validation_blocks_` содержит оценки по блокам подбора, `audit_` относится к следующему периоду. Для применения к DataFrame достаточно `required_features_`, массивы сохраняют исходную схему.",
    ),
    (
        "Три этапа очистки",
        "`funnel_` показывает размеры списков. `cleaning_` при включённом `tabular` описывает входы, `input_groups_` показывает выбор источников. В `generated_cleaning_` есть причина, представитель группы и сила связи. Статус `selected` здесь относится к предварительной проверке. Итоговый набор хранится в `selected_features_`.",
    ),
    (
        "Избыточность",
        "`trials_.winner` указывает победителя первичного турнира. После проверки вклада `family_tournament_` сопоставляет исходные поля, семейства генераторов и их сочетания. `winner` показывает рекомендацию, `selected` указывает предложение перед проверкой избыточности. До финального контроля `redundancy_` проверяет его признаки на взаимозаменяемость. `dropped` отмечает исключение, `loss` показывает потерю AP, `worst_block_loss` показывает худшую потерю по временным блокам. Ручной интерфейс — `prune_redundancy`.",
    ),
    (
        "Результат",
        "`report_` содержит ранжирование, `trials_` сравнивает наборы, `steps_` отражает работу по этапам, `generation_` хранит отчёты генераторов. `selected_features_` — замороженное предложение. При слабой проверке оно сохраняется с предупреждением, а `confirmed_features_` пуст. См. `audit_` и `conclusion_`.",
    ),
    (
        "Временной порядок",
        "Строки идут от прошлого к будущему. Массивы содержат только прошлые наблюдения в том же порядке. Опоры геометрии и их метки доступны строго до начала блока. `geometry_` объясняет пропуски проверки. Объект может хранить опоры по классам и недавние исходные события. Защищайте его так же, как входные данные.",
    ),
]
LINKS = [
    "OperatingPolicy",
    "optimize_cutoff",
    "clean_features",
    "FeatureGenerator",
    "prune_redundancy",
    "streaming",
    "quick_select",
    "recommend",
    "discover_rules",
    "discover_sequences",
    "discover_states",
    "discover_graphs",
    "DecayFeatures",
    "FeaturePlan",
    "allocate_alerts",
]
INTRO = "Автоматически определяет доступные источники и сравнивает наборы по Average Precision на более поздних строках. Аргумент `policy` добавляет отбор по ограничениям на ошибки и стоимости решений."
OUT = "Обученный трансформер с полями `schema_`, `sample_`, `generation_plan_`, `family_tournament_`, `funnel_`, `generated_cleaning_`, `report_`, `audit_`, `selected_features_` и `required_features_`."
API = {
    "OperatingPolicy": (
        "Выбор набора для заданных FPR, полноты и расходов",
        "Добавляет к автоматическому отбору сравнение исходной рекомендации, отдельных признаков и финалистов поиска по AP. Поддерживается бинарная цель. Укажите событие через `positive_label` в вызове авторежима. По умолчанию это второй из двух отсортированных классов.",
        "OperatingPolicy",
        "Неизменяемые настройки для `auto_select(..., policy=...)` и `AutoSelector(policy=...)`. Столбцы цен исключаются из исходных кандидатов. Если сумма известна на момент прогноза и нужна как признак, передайте её отдельную копию для расчёта потерь.",
        """policy = ms.OperatingPolicy(max_fpr=.10, min_recall=.20, objective="cost",
    fn_cost="loss", fp_cost=2, review_cost=.5, max_candidates=4)
data = events.assign(loss=events.amount.clip(lower=5))
result = ms.auto_select(data, "fraud", effort="light", policy=policy)
print(result.operating_trials_[["source", "calibration_limit", "fpr", "recall", "feasible", "winner"]])
print(result.operating_threshold_)
print(result.operating_audit_)
print(result.conclusion_)""",
        [
            (
                "Два блока подбора",
                "На ранней части периода подбора `optimize_cutoff` проверяет для каждого набора до трёх лимитов FPR. Сначала используется заданный лимит, затем его половина и ноль. Если есть ограничение очереди, дополнительно проверяется половинная вместимость. На следующей части `decision_cost` проверяет полученные пороги при исходных целях. Оба блока участвуют в выборе. Для окончательной проверки остаётся отдельный период аудита. При задержках разметки укажите `schema['label_available_at']` вместе со временем событий или передайте `split`.",
            ),
            (
                "Как читать турнир",
                "В `operating_trials_` одна строка на проверенный набор. `calibration_limit` показывает выбранный лимит, `calibration_fpr` и `calibration_recall` относятся к ранней части. `fpr`, `recall`, `monetary_recall` и `mean_cost` измерены на следующей части. `feasible` требует выполнения заданных ограничений на обеих частях. По умолчанию `protect_ap=True` исключает из сравнения замены с `protected=True` по правилу защиты ранжирования. `validation_ap` измерена на второй части подбора. Среди оставшихся допустимых наборов побеждает лучший по `objective`. При равенстве двух критериев выигрывают меньший FPR, затем меньший набор. Если ни один вариант не подходит, `winner` указывает первое допустимое по бюджету предложение без подтверждения. При нехватке данных для сравнения таблица пуста. В `attrs` смотрите размеры блоков, число исключённых строк `purged` и `status`.",
            ),
            (
                "Бюджет и периоды",
                "`pricing_` описывает стоимость исходных полей, общих ресурсов и производных колонок. Неоценённые варианты при явном словаре цен и варианты дороже max_feature_cost исключаются. `feature_cost_` относится ко всем оцениваемым строкам. На второй части подбора и аудите проверяются также периоды из `operating_periods_`. Поле passed относится к одному периоду. Для общего решения нужны выполнение ограничений на всей части и требуемая доля успешных периодов.",
            ),
            OPERATING,
        ],
        [
            "allocate_alerts",
            "auto_select",
            "AutoSelector",
            "optimize_cutoff",
            "decision_cost",
            "diagnose_drift",
            "as_of_split",
        ],
    ),
    "auto_select": (
        "Автоматический отбор",
        INTRO,
        "AutoSelector",
        OUT,
        """result = ms.auto_select(events, "fraud", effort="medium")
print(result.conclusion_)
print(result.generation_plan_)
print(result.family_tournament_[["families", "delta", "winner", "selected"]])
print(result.passport_[["feature","sources","frequency","status","loco"]])
print(result.family_loco_)
print(result.required_features_)
print(result.funnel_)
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
        """policy = ms.OperatingPolicy(max_fpr=.10, min_recall=.20)
fs = ms.AutoSelector(effort="light", policy=policy)
X = events.drop(columns="fraud")
fs.fit(X.iloc[:1600], events.fraud.iloc[:1600])
print(fs.operating_audit_)
print(fs.transform(X.iloc[1600:]).head())""",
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
        "Усилие, схема, режимы генерации и реакция на неподтверждённый итог.",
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


PARAMS.update(
    {
        "select_stream.top_k": (
            "int | None",
            "Положительный предел для каждого метода. Для `mrmr` обязателен, для других методов `None` снимает ограничение.",
        ),
        "select_stream.target": (
            "str | int | array-like",
            "Имя целевого столбца, его позиция в массиве или вектор меток в порядке строк. У Series индекс должен совпадать по порядку с индексами порций. Метки без пропусков, от 2 до 128 классов. Для `pearson` и `hellinger` нужны два класса.",
        ),
        "select_stream.features": (
            "Sequence[str | int] | None",
            "Кандидаты без повторов. При `None` берутся поля, кроме целевой колонки и `conditional`. Сами укажите список кандидатов, чтобы исключить служебные поля.",
        ),
        "select_stream.conditional": (
            "Sequence[str | int] | None",
            "Уже используемые поля. Для `conditional_mi` обязательны. Методы учитывают совместные группы их кодов, а mRMR оценивает попарную избыточность с каждым из них.",
        ),
        "select_stream.device": (
            "str",
            "`auto` выбирает доступные CUDA-устройства, при их отсутствии используется CPU. Для ограничения задайте `cpu` или `cuda:0,2`. Фактический план доступен в колонках `device` и `device_ids`.",
        ),
        "select_stream.data": (
            "DataFrame | ndarray | callable",
            "Таблица, массив или функция без аргументов, при каждом вызове заново выдающая порции DataFrame в одном порядке. Подходит `BatchSource`.",
        ),
        "select_stream.method": (
            "str | list[str]",
            "Выберите методы из `STREAM_METHODS`. Для жадного отбора mrmr задайте `top_k`. Варианты binned_* работают с порядком кодов или корзин.",
        ),
        "select_stream.fit_rows": (
            "int",
            "Верхняя граница размера начальной калибровочной выборки. По ней фиксируются словари, границы и медианы. Фактический размер зависит от памяти.",
        ),
        "select_stream.discrete": (
            "bool",
            "При True коды uint8 от 0 до 255 задают уровни напрямую. Для непрерывных признаков оставьте False.",
        ),
        "select_stream.max_passes": (
            "int",
            "Для `mrmr` задайте не менее `1 + len(conditional) + top_k` проходов. При `conditional=None` число условных полей равно нулю.",
        ),
        "select_stream.batch_size": (
            "int",
            "Верхняя граница размера внутренней порции. Размер исходных частей ограничьте в `BatchSource` или в функции чтения.",
        ),
        "select_stream.random_state": (
            "int",
            "Принимается для совместимости. Начальный период определяется порядком строк.",
        ),
        "BatchSource.path": (
            "str | Path",
            "Локальный путь либо `s3://bucket/key` для одного объекта. Не передавайте в URI секреты или параметры подписанных ссылок.",
        ),
        "BatchSource.columns": (
            "list[str] | None",
            "Если задаёте список загружаемых полей, включите в него все исходные кандидаты, условные поля и цель при обращении к ней по имени. Для журнала нужны также ключи и время.",
        ),
        "BatchSource.batch_size": ("int", "Верхняя граница числа строк в отдаваемом блоке."),
        "BatchSource.client": (
            "object | None",
            "Клиент S3 с методами `head_object` и `get_object`. По умолчанию создаётся `boto3.client('s3')`. Именованный профиль, регион и `endpoint_url` можно задать при создании своего клиента.",
        ),
        "BatchSource.format": (
            "str | None",
            "`csv`, `csv.gz` или `parquet`. По умолчанию формат задаётся расширением.",
        ),
        "BatchSource.csv_options": (
            "dict | None",
            "Настройки чтения CSV через pandas, например `dtype` и `parse_dates`. Для `fit` типы должны быть одинаковыми во всех порциях. Размер, сжатие и поля задаются отдельно. Для Parquet оставьте `None`.",
        ),
        "AutoSelector.transform_batches.checkpoint": (
            "str | Path | None",
            "Локальная SQLite для курсора и истории. Код фиксирует полностью обработанную группу до выдачи результата.",
        ),
        "AutoSelector.transform_batches.resume": (
            "bool",
            "Для продолжения передайте True, исходную модель и ещё не обработанные строки. Вручную указывать context при этом нельзя.",
        ),
        "AutoSelector.checkpoint_status.path": (
            "str | Path",
            "Локальная контрольная точка того же обученного объекта.",
        ),
    }
)
API.update(
    {
        "resource_info": (
            "Ресурсы процесса",
            "Оценивает доступные CPU, память и видимые ускорители PyTorch.",
            "dict",
            "`cpu_count` ограничен доступными ядрами и квотой. `memory_budget_bytes` задаёт ориентир для новых буферов. В `gpu_free_bytes` доступна оценка свободной памяти каждой видимой CUDA-карты, ноль при неудаче.",
            'print(ms.resource_info("cpu"))',
            [],
            ["device_info", "auto_select"],
        ),
        "BatchSource": (
            "Локальный файл и S3",
            "Источник для повторных проходов. Удалённое хранилище используется только для чтения.",
            "BatchSource",
            "Вызов или обход объекта возвращает новый итератор. При первом чтении фиксируются метаданные файла для проверки последующих проходов.",
            """from tempfile import TemporaryDirectory
from pathlib import Path
with TemporaryDirectory() as tmp:
    path = Path(tmp) / "events.csv"
    events.to_csv(path, index=False)
    source = ms.BatchSource(path, batch_size=512)
    print(sum(len(frame) for frame in source))""",
            [
                (
                    "Зависимости",
                    "Для S3 или Parquet установите `mifsift[io]`. При `auto_select` поля фиксированной ширины NumPy временно сохраняются на локальном диске. Строки, вложенные значения и расширенные типы pandas должны поместиться в память.",
                )
            ],
            ["select_stream", "auto_select", "AutoSelector.transform_batches"],
        ),
        "select_stream": (
            "Потоковая статистика",
            "Объединяет статистики порций, затем вычисляет оценки на всей переданной истории.",
            "DataFrame",
            "Таблица с рангом и решением на каждый метод. Сводка доступна в `attrs['mifsift']`.",
            """report = ms.select_stream(events, "fraud", features=["amount"],
                          method=["mi", "anova"], batch_size=256, fit_rows=1000)
print(report[["feature", "method", "score", "rank"]])
print(report.attrs["mifsift"])""",
            [
                (
                    "Временной порядок",
                    "Передавайте только события с уже известными на момент поиска метками. Для независимого контроля оставьте следующий период за пределами входа. Потоковый расчёт не проводит модельный аудит или статистические тесты.",
                )
            ],
            ["select", "BatchSource", "Config", "STREAM_METHODS", "binned_methods"],
        ),
        "AutoSelector.checkpoint_status": (
            "Прогресс обработки",
            "Читает состояние порционного расчёта для обученного объекта.",
            "dict",
            "`rows` и `batches` показывают готовый префикс. `completed` означает исчерпание входа. `last_time_ns` хранит последнюю границу времени, `history_rows` показывает размер сохранённой истории.",
            FIT
            + """from pathlib import Path
from tempfile import TemporaryDirectory
with TemporaryDirectory() as folder:
    db = Path(folder) / "cursor.sqlite"
    for part in fs.transform_batches(X.iloc[1600:], checkpoint=db):
        print(len(part))
    print(fs.checkpoint_status(db))""",
            [],
            ["AutoSelector.transform_batches", "AutoSelector"],
        ),
    }
)
