"""Содержательная часть API. Сигнатуры, дефолты и связи собирает build.py."""

DATA = """import numpy as np
import pandas as pd
import mifsift as ms

rng = np.random.default_rng(42)
n = 2400
amount = rng.lognormal(3, 1, n)
velocity = rng.poisson(1.3, n)
channel = rng.choice(["web", "app", "pos"], n)
logit = -4.8 + 0.65 * (np.log(amount) - 3) + 0.85 * velocity
logit += 0.8 * (channel == "web")
df = pd.DataFrame({
    "amount": amount,
    "velocity": velocity,
    "channel": channel,
    "noise": rng.normal(size=n),
    "fraud": rng.binomial(1, 1 / (1 + np.exp(-logit))),
})
df.loc[::41, "amount"] = np.nan
new = ["velocity", "channel", "noise"]"""

# Краткая аннотация, результат, пример и пояснения к объекту.
API = {
    "quick_select": (
        "Быстрый выбор набора для бинарной цели",
        "Передайте таблицу и цель в порядке поступления событий. Метод ограничивает объём истории, проверяет несколько предложений и возвращает один список. Для строгого применения включите отказ при слабом результате.",
        "list | Recommendation",
        "По умолчанию список имён. При `return_report=True` смотрите `features_to_add`, `confirmed_features` и первую строку `audit`. Пустой список допустим.",
        """result = ms.quick_select(
    df, "fraud", top_k=3, return_report=True, on_failure="reject"
)
print(result.features_to_add)
print(result.audit[["decision", "baseline", "score", "gain"]])""",
        [
            (
                "Как принять решение",
                "При отборе с нуля `on_failure='warn'` допускает предварительный набор с предупреждением. Автоматический конвейер может читать только `confirmed_features`. При указанной базе неподтверждённое добавление отклоняется независимо от политики.",
            ),
            (
                "Выборка и контроль",
                "Граница по умолчанию делит историю на 60%, 20% и 20%. Ограничение `max_rows` применяется после разбиения. Для повторного построения графиков сохраняйте исходный порядок всей таблицы.",
            ),
            (
                "Где заканчивается проверка",
                "Быстрая проверка требует положительного прироста AP и положительного запаса после вычитания 1,64 блочной стандартной ошибки. Это эвристика устойчивости. Для оценки будущего качества оставьте следующий период за пределами отбора.",
            ),
        ],
        ["recommend", "Recommendation", "UnconfirmedSelectionWarning", "audit", "time"],
    ),
    "select": (
        "Оценка и ранжирование признаков",
        "Каждый селектор оценивает кандидатов в собственной шкале. Передайте несколько методов одним списком, чтобы получить отдельные рейтинги и общий порядок с равными весами семейств.",
        "pandas.DataFrame",
        "Одна строка на пару метода и кандидата до фильтрации результата. Сортировка внутри метода идёт по убыванию оценки или по пути последовательного отбора. Сведения о выборке находятся в `attrs['mifsift']`.",
        """table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method=["mi", "chi2", "newton"], top_k=2,
    columns="compact",
)
print(table[["method", "feature", "score", "selected", "reason"]])""",
        [
            (
                "Сначала определите вопрос",
                "Для связи без модели используйте `mi`. Для прямого ранжирования по числу — `raw_ap`. Для изменения AP после обучения поправки — `ap`. Это три разных оценки, даже если на входе одни данные.",
            ),
            (
                "Как формируется selected",
                "Применимость, константы и дубли проверяются до порогов. Затем действуют строгая граница `score > min_score`, специальные проверки метода, при необходимости FDR и устойчивость. Лимит `top_k` действует отдельно для каждого метода.",
            ),
            (
                "Сравнение шкал",
                "Не усредняйте исходные баллы разных методов. Используйте `combined_rank` как ориентир или передайте методы в `recommend` для проверки набора на отдельном периоде.",
            ),
        ],
        ["METHODS", "Config", "report", "ranking", "inference", "recommend"],
    ),
    "recommend": (
        "Сравнение и контроль набора признаков",
        "Отбор для бинарной классификации с тремя непересекающимися частями данных. Сначала алгоритм строит предложения, затем выбирает одно по проверочным результатам, после чего оценивает его на контрольной выборке.",
        "Recommendation",
        "Результат включает отдельные рейтинги, предложения, историю поиска и единственную строку контрольной оценки. Окончательный список доступен через `features_to_add`.",
        """choice = ms.recommend(
    df, "fraud", features=new, conditional=["amount"],
    strategy="conditional_tournament", top_k=2,
    final_model="boost", chronological=True, on_failure="reject"
)
print(choice.audit[["winner", "decision", "gain"]])
print(choice.confirmed_features)""",
        [
            (
                "Поиск набора",
                "`strategy='search'` рассматривает предложения селекторов и последовательно изменяет короткий список. Сравнение при удалении признака относится к части подбора. Оценка `audit.gain` относится ко всему зафиксированному набору.",
            ),
            (
                "Полный турнир",
                "`strategy='tournament'` повторяет отбор на растущей истории, оценивает метод на следующем временном окне и даёт более поздним окнам больший вес. Победивший алгоритм переобучается до контроля. Состав признаков может измениться.",
            ),
            (
                "Условный турнир",
                "`strategy='conditional_tournament'` требует `conditional` или `baseline`. Сравниваются разные длины начального фрагмента рейтинга. При внешнем скоре в каждом окне ориентиром служит более сильная из исходной и уточнённой баз.",
            ),
            (
                "Контроль без повторного поиска",
                "Набор фиксируется до контроля. Провал этого набора не даёт оснований выбрать на том же контроле следующий. Для сравнения многократных экспериментов выделите ещё один независимый тест.",
            ),
        ],
        ["strategies", "Recommendation", "time", "baseline", "audit", "search", "overview"],
    ),
    "visualize": (
        "Подготовка графиков и карточек признаков",
        "Строит компактные агрегаты из результата отбора. Для общего рейтинга достаточно отчёта. Для карточек передайте также исходную таблицу и цель.",
        "FeatureReport",
        "Объект с таблицами и агрегатами. Отрисовка вызывается отдельно. Исходные строки не переносятся в файл HTML.",
        """r = ms.select(df, "fraud", method=["mi", "raw_ap"])
view = ms.visualize(r, df, "fraud", top_n=4, binning="quantile")
print(view.profiles["amount"].distribution)""",
        [
            (
                "Область профилей",
                "Для обычного `select` используется входная таблица. У `Recommendation` берутся сохранённые позиции отбора. В поиске и бюджетном турнире это первый этап, в полном турнире — история до контроля. Условную пользу оценивайте по контролю, а не по высоте столбцов профиля.",
            ),
            (
                "Выбор строк",
                "Передавайте ровно те же строки в исходном порядке. Проверки длины и доли событий не выявляют всех перестановок. Если отчёт создан с пользовательским `columns`, нужны `method`, `feature`, `rank`, `score`, `selected`, `metric`, а для общего рейтинга таблицы — ещё и `combined_rank`, `combined_score`.",
            ),
            (
                "Конфиденциальность",
                "Названия категорий отображаются по умолчанию. Маскирование заменяет их кодами, но оставляет названия колонок, размеры групп и частоты. Проверьте содержимое отчёта перед передачей.",
            ),
        ],
        ["FeatureReport", "FeatureReport.plot", "FeatureReport.to_html", "profile", "report"],
    ),
    "device_info": (
        "Проверка доступных вычислительных устройств",
        "Показывает планы установленных вычислительных библиотек без обучения модели.",
        "dict",
        "Ключи `sklearn`, `torch`, `catboost`. Отсутствующий необязательный пакет даёт `None`. Для доступного пакета указаны `device`, строка `device_ids` и число `gpu_count`.",
        """plans = ms.device_info()
print(plans["sklearn"], plans["torch"], plans["catboost"])""",
        [
            (
                "План и фактический запуск",
                "Разные этапы могут работать на разных устройствах. Проверьте фактический столбец `device` в отчёте. Недоступное устройство, заданное явно, может вызвать исключение при разрешении плана.",
            ),
        ],
        ["compute", "select", "Config"],
    ),
    "Config": (
        "Параметры вычислений и моделей",
        "Неизменяемый dataclass. Создайте экземпляр и передайте его через `config` в `select` или `recommend`. Значения проверяются при создании. Встроенный быстрый режим использует собственную конфигурацию.",
        "Config",
        "Общие настройки. На конкретный метод влияют только параметры активных этапов. Для варианта настроек используйте `dataclasses.replace`.",
        """from dataclasses import replace

cfg = ms.Config(bins=12, cat_encoding="auto", cat_order="time")
strict = replace(cfg, fdr="by")
report = ms.select(df, "fraud", method="mi", config=strict)
print(report[["feature", "mi", "score"]])""",
        [
            (
                "Временной порядок",
                "Свойство `temporal` истинно, когда `cat_order='time'` и в общих либо индивидуальных настройках есть `auto`, `ordered` или `frequency`. Наличие категорий и режим отбора тоже влияют на выбор разбиений.",
            ),
            (
                "Область действия",
                "Например, `bins` задаёт дискретизацию при отборе, а одноимённый аргумент `visualize` меняет только карточки. Граница `alert_fraction` задаёт бюджет операций для метрики, в отличие от количества отбираемых колонок `top_k`.",
            ),
        ],
        ["Config.temporal", "data", "compute", "inference", "mi", "minerva"],
    ),
    "Recommendation": (
        "Результат проверки набора",
        "Контейнер для `recommend` и `quick_select(return_report=True)`. Обычно его получают из этих вызовов. Параметры конструктора соответствуют хранимым атрибутам.",
        "Recommendation",
        "Читайте `confirmed_features` для строгого списка и `features_to_add` для ответа с учётом политики отказа. Оба свойства возвращают новый список.",
        """r = ms.quick_select(df, "fraud", return_report=True)
print(r.selected_features, r.features_to_add, r.confirmed_features)
print(r.audit[["decision", "confirmed", "fallback", "gain"]])""",
        [
            (
                "Три списка",
                "`selected_features` — предложение до контроля. `confirmed_features` — оно же после успешной проверки, иначе пустой список. `features_to_add` может включать предварительное предложение при `fallback=True`.",
            ),
            (
                "Что сохранять",
                "Для воспроизведения запишите параметры, границы разбиений, версию библиотеки, `audit` и имена колонок. Контейнер не заменяет обученную производственную модель.",
            ),
        ],
        [
            "Recommendation.features_to_add",
            "Recommendation.confirmed_features",
            "audit",
            "report",
            "ranking",
            "overview",
            "search",
        ],
    ),
    "FeatureReport": (
        "Графики и экспорт",
        "Контейнер визуального отчёта. Получайте его через `visualize`. Для отрисовки установите дополнительный пакет `mifsift[viz]`.",
        "FeatureReport",
        "Методы создают объект Matplotlib, файл PNG или SVG либо самодостаточный HTML.",
        """r = ms.select(df, "fraud", method=["mi", "anova"])
view = ms.visualize(r, df, "fraud")
figure = view.plot("agreement")
print(view.profiles.keys())""",
        [
            (
                "Тип цели",
                "Карточки событий требуют двух классов. Для многоклассовой цели вызовите `visualize(result)` без таблицы и цели, чтобы получить обзор.",
            )
        ],
        [
            "FeatureReport.plot",
            "FeatureReport.save",
            "FeatureReport.to_html",
            "profile",
            "visualize",
        ],
    ),
    "UnconfirmedSelectionWarning": (
        "Предупреждение о предварительном наборе",
        "Подкласс `UserWarning`. Означает, что отбор с нуля вернул предварительный набор без подтверждённого улучшения. Это не сигнал об ошибке расчёта.",
        "UnconfirmedSelectionWarning",
        "Предупреждение можно перехватить через `warnings`. Для машинного разбора используйте также `audit.decision` и `audit.decision_reason`.",
        """import warnings

with warnings.catch_warnings(record=True) as events:
    warnings.simplefilter("always", ms.UnconfirmedSelectionWarning)
    r = ms.quick_select(df, "fraud", return_report=True)
print(r.audit.iloc[0].decision)
print([str(w.message) for w in events])""",
        [
            (
                "Строгий режим",
                "Передайте `on_failure='reject'`, чтобы при провале проверки получить пустой список. При условном отборе неподтверждённая добавка отклоняется и без этой настройки.",
            )
        ],
        ["Recommendation", "audit", "quick_select", "recommend"],
    ),
}

VIEW_SETUP = """r = ms.select(df, "fraud", method=["mi", "anova"])
view = ms.visualize(r, df, "fraud", top_n=4)
"""
API.update(
    {
        "FeatureReport.plot": (
            "Отдельный график для Jupyter или Python",
            "Выберите график и при необходимости один признак или метод.",
            "matplotlib.figure.Figure",
            "Возвращённую фигуру можно передать в `display` или доработать средствами Matplotlib.",
            VIEW_SETUP + 'fig = view.plot("profile", feature="amount")\nfig',
            [
                (
                    "Обзор",
                    "`ranking` — итоговый порядок. `agreement` — матрица мест в методах. `scores` — значения одной метрики и интервалы, если они рассчитаны.",
                ),
                (
                    "Проверка набора",
                    "`methods` показывает результаты на этапе выбора предложения. `audit` показывает базу, итоговую метрику и прирост на контроле. Оба требуют `Recommendation`.",
                ),
                (
                    "Карточки",
                    "`profile` — размеры групп и частоты событий. `curves` — ROC и PR в двух направлениях для непостоянного упорядоченного признака. Карточка требует передачи данных в `visualize`.",
                ),
            ],
            ["visualize", "profile", "FeatureReport.save", "audit"],
        ),
        "FeatureReport.save": (
            "Экспорт фигуры в PNG или SVG",
            "Формат определяется расширением пути. Родительский каталог должен существовать.",
            "pathlib.Path",
            "Путь записанного файла. Повторный вызов для того же пути перезаписывает его.",
            VIEW_SETUP
            + 'view.save("ranking.svg")\nview.save("amount.png", "profile", feature="amount", dpi=180)',
            [
                (
                    "Передача параметров",
                    "Выбор вида, признака и метода совпадает с `plot`. Для печати и редактирования в векторном редакторе используйте SVG.",
                )
            ],
            ["FeatureReport.plot", "FeatureReport.to_html"],
        ),
        "FeatureReport.to_html": (
            "Автономный HTML с переключателями",
            "Встраивает таблицы и графики в один документ. Сеть и Python для просмотра не требуются.",
            "str | pathlib.Path",
            "Без аргумента возвращает строку HTML. С путём записывает файл в UTF-8 и возвращает путь.",
            VIEW_SETUP + 'page = view.to_html()\nview.to_html("selection.html")',
            [
                (
                    "Перед экспортом",
                    "При работе с чувствительными категориями задайте `mask_categories=True` на этапе `visualize`. Изменение режима требует заново построить карточки.",
                )
            ],
            ["FeatureReport.plot", "visualize", "profile"],
        ),
    }
)

for owner, prop, title, typ, text, example in [
    (
        "Recommendation",
        "features_to_add",
        "Ответ с учётом политики отказа",
        "list",
        "При `audit.fallback=True` возвращает копию предложения. Иначе результат совпадает с `confirmed_features`.",
        "r = ms.quick_select(df, 'fraud', return_report=True)\nprint(r.features_to_add)",
    ),
    (
        "Recommendation",
        "confirmed_features",
        "Только подтверждённые признаки",
        "list",
        "Возвращает копию зафиксированного списка при `audit.confirmed=True` и пустой список в остальных случаях. Это строгий вариант даже при разрешённом предварительном ответе.",
        "r = ms.quick_select(df, 'fraud', return_report=True)\nprint(r.confirmed_features)",
    ),
    (
        "Config",
        "temporal",
        "Признак временного кодирования",
        "bool",
        "Истинно при временном порядке и наличии схемы `auto`, `ordered` или `frequency` в настройках. Это свойство конфигурации, а не фактическая проверка сортировки данных.",
        "print(ms.Config(cat_encoding='ordered').temporal)",
    ),
]:
    API[owner + "." + prop] = (
        title,
        text,
        typ,
        "Свойство читается без круглых скобок.",
        example,
        [],
        [owner],
    )
