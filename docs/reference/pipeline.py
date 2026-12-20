"""Оболочка scikit-learn и её унаследованный интерфейс."""

SETUP = """X = df.drop(columns="fraud")
y = df["fraud"]
fs = ms.MIFSiftSelector(top_k=2)
"""

PARAMS = {
    "mode": (
        "str",
        "`select` выбирает по рейтингу. `recommend` и `quick` используют итоговый список `features_to_add` соответствующей процедуры.",
    ),
    "keep_conditional": (
        "bool",
        "Сохранить условные признаки в результате преобразования. Они не расходуют лимит `top_k` и не входят в `selected_features_`.",
    ),
    "options": (
        "Mapping | None",
        "Дополнительные именованные параметры выбранного режима, например `{'strategy': 'auto', 'on_failure': 'reject'}` для `quick`. Не повторяйте параметры конструктора и не передавайте `data`, `target`, `groups`, `baseline`, `columns`, `selected_only`, `return_report`.",
    ),
    "MIFSiftSelector.method": (
        "str | Sequence[str] | None",
        "В `select` значение `None` означает `mi`. Из нескольких методов берутся принятые кандидаты по `combined_rank` до общего лимита. В `recommend` действует набор стратегии. Для `quick` оставьте `None`.",
    ),
    "MIFSiftSelector.config": (
        "Config | None",
        "Настройки для `select` и `recommend`. Для режима `quick` оставьте `None`, его дополнительные параметры задаются в `options`.",
    ),
    "X": (
        "DataFrame | array-like",
        "Двумерная матрица признаков без цели. Для DataFrame используйте исходные имена, для плотного NumPy-массива — позиции от нуля.",
    ),
    "y": (
        "array-like",
        "Метки классификации для строк X. Обязательны при обучении, в том числе в `fit_transform`.",
    ),
    "fit_params": (
        "keyword arguments",
        "Именованные аргументы `fit`, например `groups` или `baseline`, с длиной текущей обучающей части.",
    ),
    "indices": (
        "bool",
        "`True` возвращает позиции сохранённых столбцов вместо массива логических значений.",
    ),
    "input_features": (
        "array-like | None",
        "Имена исходных столбцов в порядке обучения. При наличии `feature_names_in_` должны совпадать с ним. Для массива без имён формируются `x0`, `x1` и далее.",
    ),
    "transform": (
        "str | None",
        "`default` сохраняет стандартный вывод, `pandas` запрашивает DataFrame. `None` оставляет прежнюю настройку. Для `polars` нужна поддержка соответствующей версии scikit-learn и установленный Polars.",
    ),
    "deep": ("bool", "Включить также параметры вложенных оценщиков, если они присутствуют."),
    "params": (
        "keyword arguments",
        "Имена и новые значения параметров конструктора. Изменения учитываются при следующем обучении.",
    ),
    "MIFSiftSelector.inverse_transform.X": (
        "array-like",
        "Значения только выбранных колонок, обычно числовая матрица, полученная через `transform`.",
    ),
    "MIFSiftSelector.set_fit_request.baseline": (
        "bool | str | None",
        "Запрашивать внешний скор у внешнего оценщика. `True` запрашивает, `False` пропускает, `None` запрещает передачу, строка задаёт псевдоним. Специальный дефолт сохраняет настройку.",
    ),
    "MIFSiftSelector.set_fit_request.groups": (
        "bool | str | None",
        "Маршрутизация групп. Используются те же варианты, что для `baseline`. Параметр управляет передачей метаданных в `fit`, он не содержит сами идентификаторы.",
    ),
}

API = {
    "MIFSiftSelector": (
        "Отбор внутри Pipeline",
        "Трансформер scikit-learn обучается на каждой обучающей части отдельно. Преобразование применяет зафиксированную маску к исходным колонкам, сохраняя их порядок и значения.",
        "MIFSiftSelector",
        "Необученный оценщик. Вызовите `fit`, `fit_transform` или включите объект в Pipeline.",
        """from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier

X = df[["amount", "velocity", "noise"]]
y = df["fraud"]
pipe = make_pipeline(
    ms.MIFSiftSelector(method=["mi", "anova"], top_k=2),
    HistGradientBoostingClassifier(random_state=42),
)
pipe.fit(X.iloc[:1900], y.iloc[:1900])
print(pipe[0].get_feature_names_out())
print(pipe.predict_proba(X.iloc[1900:])[:3, 1])""",
        [
            (
                "После обучения",
                "`n_features_in_` — число входов. `feature_names_in_` — имена, если все они строки. `support_` — итоговая булева маска. `selected_features_` — новые признаки в порядке рейтинга. В результате `transform` порядок колонок исходный.",
            ),
            (
                "Диагностика",
                "`report_` хранит подробный DataFrame. В `recommendation_` находится объект `Recommendation` для двух режимов с контролем, в режиме `select` — `None`.",
            ),
            (
                "Границы ответственности",
                "Кодирование и заполнение пропусков для отбора не переносятся в следующую модель. Если модель не принимает исходные строки или пропуски, добавьте подходящий этап обработки после отбора.",
            ),
            (
                "Пустой ответ",
                "При пустой маске `transform` выдаёт предупреждение и матрицу нулевой ширины. Заранее предусмотрите базовую модель или фиксированные условные колонки.",
            ),
            (
                "Построчные данные метрики",
                "Передавайте `options={'metric': fn, 'metric_data': {'amount': 'amount'}, 'greater_is_better': False}` для модельного отбора или быстрого режима. Для контроля в `recommend` укажите `final_metric`. При внешней кросс-валидации указывайте столбцы X по имени, чтобы каждая обучающая часть содержала только свои строки. Сигнатура `fit` при этом не меняется.",
            ),
        ],
        [
            "MIFSiftSelector.fit",
            "MIFSiftSelector.transform",
            "MIFSiftSelector.get_support",
            "select",
            "recommend",
            "quick_select",
        ],
    ),
}

MEMBERS = {
    "fit": (
        "Обучение на доступной истории",
        "Выполняет отбор с заданными параметрами и сохраняет маску. Передавайте группы и скоры текущей обучающей части. Повторный запуск заменяет предыдущее решение.",
        "MIFSiftSelector",
        "Тот же объект с заполненными атрибутами.",
        "fs.fit(X, y)\nprint(fs.selected_features_, fs.report_.shape)",
    ),
    "fit_transform": (
        "Обучение и преобразование",
        "Выполняет `fit`, затем `transform` на той же матрице. Унаследовано от scikit-learn. На последующих периодах используйте только `transform`.",
        "DataFrame | ndarray",
        "Строки обучения и сохранённые исходные столбцы.",
        "out = fs.fit_transform(X, y)\nprint(out.shape)",
    ),
    "transform": (
        "Применение готовой маски",
        "Принимает тот же тип входа и число колонок. Имена и порядок DataFrame проверяются. Метки и повторная оценка кандидатов не требуются.",
        "DataFrame | ndarray",
        "Выбранные колонки в исходном порядке, в том числе защищённые при `keep_conditional=True`.",
        "fs.fit(X.iloc[:1900], y.iloc[:1900])\nprint(fs.transform(X.iloc[1900:]).head())",
    ),
    "get_support": (
        "Маска и позиции сохранённых входов",
        "Учитывает условные колонки, если они сохранены. Порядок соответствует входу.",
        "ndarray",
        "Логическая маска длины `n_features_in_` или целочисленные позиции.",
        "fs.fit(X, y)\nprint(fs.get_support(), fs.get_support(indices=True))",
    ),
    "get_feature_names_out": (
        "Имена после преобразования",
        "Унаследованный метод SelectorMixin. Применяет маску к именам входных колонок.",
        "ndarray",
        "Массив выходных имён в порядке `transform`.",
        "fs.fit(X, y)\nprint(fs.get_feature_names_out())",
    ),
    "inverse_transform": (
        "Восстановление ширины матрицы",
        "Унаследованная операция SelectorMixin для совместимых матриц. Добавляет нулевые столбцы на место отброшенных. Сами исходные значения восстановить нельзя.",
        "ndarray",
        "Матрица исходной ширины с нулями на месте отброшенных колонок.",
        "A = X[['velocity', 'noise']].to_numpy()\nfs.set_params(top_k=1)\nB = fs.fit_transform(A, y)\nprint(fs.inverse_transform(B).shape)",
    ),
    "get_params": (
        "Чтение параметров оценщика",
        "Используется механизмами клонирования и подбора параметров scikit-learn.",
        "dict",
        "Значения параметров конструктора, без обученных атрибутов.",
        "print(fs.get_params()['top_k'])",
    ),
    "set_params": (
        "Обновление параметров оценщика",
        "После изменения параметров снова вызовите `fit`, чтобы получить соответствующую маску.",
        "MIFSiftSelector",
        "Тот же оценщик с обновлёнными параметрами.",
        "fs.set_params(top_k=1, method='anova').fit(X, y)\nprint(fs.selected_features_)",
    ),
    "set_output": (
        "Формат выхода scikit-learn",
        "Унаследованный механизм упаковки результата. Задайте его до включения трансформера в конвейер.",
        "MIFSiftSelector",
        "Оценщик с выбранным форматом преобразования.",
        "fs.set_output(transform='pandas')\nprint(fs.fit_transform(X, y).columns)",
    ),
    "get_metadata_routing": (
        "Правила передачи метаданных",
        "Сообщает внешнему оценщику, какие параметры передавать на этап обучения.",
        "MetadataRequest",
        "Описание правил scikit-learn, без самих массивов групп и скоров.",
        "print(fs.get_metadata_routing())",
    ),
    "set_fit_request": (
        "Запрос метаданных для fit",
        "Доступен при включённой маршрутизации метаданных scikit-learn. Для прямого вызова `fit` достаточно указать нужные аргументы.",
        "MIFSiftSelector",
        "Объект с обновлёнными запросами.",
        "from sklearn import config_context\nwith config_context(enable_metadata_routing=True):\n    fs.set_fit_request(groups=True, baseline=False)\n    print(fs.get_metadata_routing())",
    ),
}

for name, (title, desc, kind, result, example) in MEMBERS.items():
    API["MIFSiftSelector." + name] = (
        title,
        desc,
        kind,
        result,
        SETUP + example,
        [],
        ["MIFSiftSelector", "select", "recommend"],
    )
