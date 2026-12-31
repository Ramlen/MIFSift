# MIFSift

MIFSift помогает выбрать признаки для классификации и проверить, улучшают ли они уже работающую модель. Библиотека принимает готовую таблицу, журнал событий или массивы истории. Для редких событий она по умолчанию сравнивает наборы по Average Precision (AP) на более поздних данных.

**[Документация](https://ramlen.github.io/MIFSift/) · [Справочник API](https://ramlen.github.io/MIFSift/api/) · [Методы](https://ramlen.github.io/MIFSift/methods/) · [Примеры](https://ramlen.github.io/MIFSift/examples/) · [PyPI](https://pypi.org/project/mifsift/) · [История изменений](CHANGELOG.md) · [Проверки](docs/VALIDATION.md)**

## Что добавилось в 0.10.10

- [Отбор с ограничениями](docs/DECISIONS.md). Параметр `policy=OperatingPolicy(max_fpr=0.01, min_recall=0.5)` в `auto_select` и `AutoSelector` включает сравнение финалистов по полноте при заданном FPR. По умолчанию сохраняется отбор по AP.
- [Стоимость решений](docs/COSTS.md). `optimize_cutoff` подбирает порог, `decision_cost` проверяет его на новых данных. Укажите цену ложной тревоги, пропуска и обработки срабатывания, одинаковую для всех строк или индивидуальную.
- [Мониторинг](docs/MONITOR.md). `diagnose_drift` помогает отличить смещение порога от устойчивой потери качества ранжирования. Доступны [сравнение с 0.10.9 и разбор ошибок](docs/BENCHMARK_01010.md).

## Обновление порога и стабильность

- [Обновление порога](docs/ADAPTIVE.md) по заранее заданному расписанию через `adaptive_cutoff`. Калибровка использует известные на тот момент отрицательные примеры. Исторический отчёт показывает FPR, полноту, число срабатываний и охват разметкой для каждого периода. Для применения на одной дате достаточно `cutoffs=[now]`.
- [Турнир семейств](docs/FAMILIES.md) повторно использует прогнозы и оценки по временным блокам. В `heavy` при дефиците примеров дополнительно проверяется, устойчиво ли преимущество замены уже прошедшего проверку набора.
- [Парный бенчмарк 0.10.9 и 0.10.8](docs/BENCHMARK_0109.md) и [проверка дрейфа](docs/ADAPTIVE.md). Порог модели остаётся самостоятельным решением, переобучение в авторежиме может изменить набор полей.

## Выбор генераторов и аудит

- [Турнир семейств](docs/FAMILIES.md) сравнивает обычные поля, генераторы и их сочетания на одних временных блоках. В `family_tournament_` видны состав и AP каждого варианта, прирост, порог и причина выбора. По умолчанию `family_tournament="auto"` применяет решение. Режим `"report"` только показывает результат, `"off"` сохраняет схему отбора 0.10.7.
- [Потеря информации](docs/CERTIFICATE.md) при удалении признаков оценивается по прогнозу одной модели. При независимом аудите `information_loss` теперь использует логарифмическую границу. Для воспроизведения прежних расчётов укажите `bound="hoeffding"`.
- [Контроль ложных срабатываний](docs/FPR.md) позволяет задать уровень надёжности при калибровке порога. `audit_cutoff` проверяет тот же порог по периодам и учитывает задержки разметки. При дрейфе распределения калибровочная гарантия может нарушиться.

[Пример с двумя генераторами](examples/families.py) · [Сравнение с 0.10.7](docs/BENCHMARK_0108.md) · [Проверка дрейфа](docs/FPR.md)

## Время, эмбеддинги и аналитика

- [Время и геометрия](docs/ADVANCED.md) — один план `as_of_split` для отбора и контроля, `TemporalFeatures` для интервалов между уже видимыми событиями, `EmbeddingFeatures` для типизированных векторов и `HistoricalNeighbors` для личных и внешних опор. Первые два генератора подключаются через `AutoSelector(builders=...)`.
- [Статистический аудит](docs/EVIDENCE.md) — целевые доли классов в `prior_information`, совместная проверка нескольких статистик на уровне событий в `event_tests`, оценка потери информации по одной модели в `information_loss` и отдельная проверка замороженного порога для малого FPR.
- [Интерактивная карточка признака](docs/REVIEW.md) — распределения по классам, WoE, IV, динамика MI/AP/PSI, переход к связанным полям и опциональный внешний аудит вклада. Для нового HTML из локального CSV используйте `python -m mifsift inputs.csv --target fraud --output selection.html`.

[Пример с задержками и эмбеддингами](examples/time_audit.py) · [Что показали испытания](docs/BENCHMARK_0107.md) · [Все параметры](docs/reference/API.md)

## Установка

Python 3.10 или новее. Для больших таблиц доступны [блочная выборка](docs/LARGE.md) и [потоковый расчёт](docs/STREAMING.md).

```bash
python -m pip install -U mifsift
```

Для первых трёх примеров достаточно базового пакета. Дополнения можно устанавливать отдельно через `mifsift[torch]`, `mifsift[catboost]`, `mifsift[io]` или `mifsift[viz]`. Все вместе устанавливаются командой `python -m pip install -U "mifsift[all]"`.

**Большие данные** · [Потоковая обработка](docs/STREAMING.md) · [Подключение и авторизация в S3](docs/S3.md) · [CSV и Parquet](docs/SOURCES.md) · [Продолжение после остановки](docs/CHECKPOINTS.md)

## Первый запуск

В этом примере риск зависит от `speed`. Столбец `noise` сгенерирован независимо. Пример можно запустить сразу после установки.

```python
import numpy as np
import pandas as pd
from mifsift import quick_select

rng = np.random.default_rng(42)
speed = rng.normal(size=6000)
data = pd.DataFrame({
    "speed": speed,
    "noise": rng.normal(size=len(speed)),
    "fraud": rng.binomial(1, np.where(speed > 1.5, 0.30, 0.005)),
})

result = quick_select(data, "fraud", top_k=1, return_report=True)
print(result.features_to_add)
print(result.audit[["baseline", "score", "gain", "decision"]])
```

В контрольном запуске выбран `speed`. Строка `audit` показывает AP исходного прогноза, AP модели с выбранным набором, разность и решение. `decision="confirmed"` означает, что набор прошёл внутреннюю проверку. Для окончательной оценки оставьте ещё один период вне отбора. Если нужна только рекомендация без отчёта, вызовите `quick_select(data, "fraud")`.

## Автоматический отбор и генерация

Используйте ту же таблицу. Авторежим распознает доступную историю, сравнит подходящие методы и проверит один выбранный набор на более поздних данных.

```python
import mifsift as ms

train, future = data.iloc[:4800], data.iloc[4800:]
fs = ms.auto_select(train, "fraud", effort="medium")
print(fs.selected_features_, fs.conclusion_)
print(fs.generation_plan_)
print(fs.passport_[["feature", "selected", "frequency", "status", "nearest", "loco"]])
print(fs.required_features_)
print(fs.funnel_)
print(fs.generated_cleaning_[["feature", "reason", "representative"]].head())
print(fs.redundancy_[["feature", "selected", "reason", "loss"]])
print(fs.audit_[["baseline", "score", "gain", "decision"]])
X_future = fs.transform(future.drop(columns="fraud"))
html = fs.to_html()  # или fs.to_html("selection.html")
```

С 0.10.5 авторежим оценивает сигнал полей и пар на ранних данных. Он может пропустить формулы и правила, когда достаточно одного поля или сигнал не повторяется. Историю и связи проверяет отдельно. `generation_plan_` объясняет запуски и пропуски, `selection_checks_` показывает сравнения с компактным набором. Выберите `generation="always"` для полного поиска в рамках усилия, `generation="off"` для исходных полей или оставьте `"auto"`.

С 0.10.6 `review="auto"` проверяет, как меняется связь с целью по периодам, и сравнивает модели с семейством признаков и без него. В `passport_` видны происхождение, распределение и вклад финалистов. Для диагностики без пересмотра решения задайте `review="report"`, для пропуска проверки — `"off"`. [Как читать паспорт](docs/REVIEW.md) · [Проверка при дрейфе](docs/DRIFT_0106.md)

Сохраняются три этапа очистки. Убираются пустые, постоянные и совпадающие входы. Новые кандидаты сравниваются с исходными полями и предыдущими предложениями. Затем модель проверяет, можно ли убрать близкий признак из итогового предложения без потери качества по периодам. В `funnel_` видны размеры списков, в `generated_cleaning_` — причины решений и представители групп.

- `light` начинает с MI и ANOVA, простых формул, окон и частот.
- `medium` добавляет mRMR, Extra Trees, правила, интервалы, временные пути и при наличии времени события расстояния до более ранних примеров каждого класса.
- `heavy` проверяет пары, смешанные агрегаты, характерные фрагменты и состояния. Для поиска набора дополнительно используются стохастический и эволюционный алгоритмы.

Каждый уровень сохраняет более дешёвые предложения в сравнении. Выигрыш зависит от распределения и целевой модели. Если контроль не подтвердил набор, `transform` использует предложенные признаки, выдаётся предупреждение, а `confirmed_features_` остаётся пустым. При неоднозначной структуре данных задайте роли в `schema`. В `Pipeline` используйте `ms.AutoSelector(effort="medium")`. На выходе сохраняются индекс, типы и пропуски исходных полей.

Чтобы остановить обучение при неудачной проверке, задайте `on_unconfirmed="raise"`. Контроль проверяет набор целиком относительно константы. Даже подтверждённый набор может содержать шум. Оценивайте весь пайплайн на следующих периодах.

[Как читать отчёт и задавать схему](docs/AUTO.md) · [Пример с журналом и Pipeline](examples/automatic.py) · [Сравнение качества, времени, памяти и числа полей](docs/BENCHMARK_0108.md) · [Контроль шума](docs/NOISE_0106.md)

## Как создать признаки из обычных полей

```python
clean, reasons = ms.clean_features(train, features=["speed", "noise"], return_report=True)
print(reasons[["feature", "reason", "duplicate_of"]])
gen = ms.FeatureGenerator(features=["speed", "noise"], effort="medium", top_k=5)
Z_train = gen.fit_transform(clean, "fraud")
Z_future = gen.transform(future.drop(columns="fraud"))
print(gen.report_.sort_values("rank")[["formula", "description", "score", "selected"]])
```

[Очистка](docs/CLEANING.md) убирает пустые поля, константы и полные копии. [Табличный генератор](docs/TABULAR.md) выполняет её сам. Он строит произведения, отношения, знаковые логарифмы и сочетания с категориями. Для одного вызова используйте `ms.generate_features(..., return_report=True)`. В авторежиме `tabular=False` отключает расширенную очистку входов, табличные формулы и геометрию. Сравнение предложений остальных генераторов и финальная проверка сохраняются.

Если разметка запаздывает, укажите `schema={"time": "timestamp", "label_available_at": "known_at"}`. Соседи и их метки должны быть доступны строго до начала блока. Без времени события авторежим пропускает геометрию. Обученный объект может содержать опорные точки по классам.

В [примере с геометрией](examples/tabular.py) `feature_set="all"` добавляет расстояния до соседей разных классов, локальных центров и сравнение с ближайшим конкурирующим классом. Для обучения используйте `fit_transform`. Опоры берутся только из более ранних блоков, а при заданном `label_available_at` метка тоже должна быть известна до начала блока. Для применения к новым строкам укажите `time` уже при обучении. По умолчанию `feature_set="interpretable"` оставляет построчные формулы.

## Как исключить дубли и сохранить полезные различия

`select(method="pearson")` измеряет связь каждого признака с целью. Для поиска связей **между признаками** передайте таблицу без цели в `dependence_report`. Для принятия решения вызовите `prune_redundancy` с метками. Он проверит потерю качества на последующем периоде, переобучая модель без каждого кандидата на исключение.

```python
sample = train.assign(speed_copy=train.speed)
pairs = ms.dependence_report(sample, ["speed", "speed_copy", "noise"])
print(pairs, pairs.attrs["vif"])
check = ms.prune_redundancy(sample, "fraud", conditional=["speed"])
print(check[["feature", "representative", "selected", "loss", "reason"]])
```

Здесь `speed` защищён, а его копию можно исключить. При выборе представителя доступны информативность, устойчивость во времени, стоимость, вклад в модель и центральность в группе. Все три уровня `auto_select` проверяют победителя турнира до финального контроля. См. [девять мер зависимости и пять стратегий](docs/REDUNDANCY.md) и [пример, где разность почти одинаковых признаков предсказывает цель](examples/redundancy.py).

Чтобы измерить связь после линейной поправки на известные поля, вызовите `ms.select(train, "fraud", features=["noise"], conditional=["speed"], method="partial_pearson")`. Частная корреляция сопоставляет остатки признака и цели после регрессии на `speed`. `partial_spearman` сначала переводит числа в ранги. Оба метода доступны также для пар столбцов в `dependence_report` и при проверке избыточности в `prune_redundancy`.

## Потоковая обработка

Для рейтинга по всей обучающей таблице используйте `select_stream`. В примере сохраним `train` из предыдущего раздела во временный CSV. Для готового файла передайте его путь прямо в `BatchSource`.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import mifsift as ms

with TemporaryDirectory() as folder:
    path = Path(folder) / "train.csv"
    train.to_csv(path, index=False)
    source = ms.BatchSource(path, batch_size=1_000)
    scores = ms.select_stream(
        source, "fraud", method=["mi", "anova"], top_k=1, fit_rows=2_000
    )

print(scores[["method", "feature", "rank", "score", "selected"]])
print(scores.attrs["mifsift"])
```

MI и ANOVA используют один проход по всем 4 800 строкам. Первые 2 000 строк участвуют в калибровке и входят в итоговую оценку. Для каждого метода строится свой рейтинг. При потоковом mRMR потребуются повторные чтения.

| Что нужно | Как запустить | Что учесть |
|---|---|---|
| Сравнить готовые поля по статистикам | `ms.select_stream(source, "fraud")` | Хранятся порции и накопленные статистики. |
| Подобрать и проверить набор на модели | `fs = ms.auto_select(source, "fraud")` | На время обучения нужны локальный диск для полей фиксированной ширины и память для строковых и составных полей. |
| Применить формулы к новым строкам | `for part in fs.transform_batches(next_source): ...` | Обрабатывайте результат по частям. Для продолжения доступна локальная контрольная точка. |

[Пошаговый пример с условной MI, mRMR и продолжением](docs/STREAMING.md) · [Чтение нескольких файлов](docs/SOURCES.md#несколько-файлов) · [Измерения до 300 млн строк × 384 столбца](docs/SCALE_0106.md)

## Подключение и авторизация в S3

Установите `python -m pip install "mifsift[io]"`. Если в окружении уже настроена роль или профиль AWS, передайте в `BatchSource` путь к одному объекту. Подставьте свой URI и имена полей. При чтении boto3 использует настроенные учётные данные.

```python
import mifsift as ms

source = ms.BatchSource(
    "s3://example-bucket/fraud/train.parquet",
    columns=["amount", "channel", "fraud"],
    batch_size=65_536,
)
scores = ms.select_stream(source, "fraud", method="mi", categorical=["channel"])
```

Для именованного профиля или собственного адреса передайте настроенный клиент через `client=...`. MIFSift читает объекты без записи и перечисления бакета. Перед большим запуском [проверьте одну порцию](docs/S3.md#проверка-чтения).

[Профили и SSO](docs/S3.md#профиль-и-sso) · [Временные ключи](docs/S3.md#временные-ключи) · [Свой адрес хранилища](docs/S3.md#свой-адрес-хранилища) · [Минимальные права](docs/S3.md#минимальные-права) · [Ошибки доступа](docs/S3.md#ограничения-и-диагностика)

## Какой интерфейс выбрать

| Задача | С чего начать | Что получится |
|---|---|---|
| Оценить поля по всем строкам из порций | [`select_stream`](docs/STREAMING.md) | Отдельный рейтинг для каждого метода |
| Читать CSV, CSV.gz или Parquet с диска или из S3 | [`BatchSource`](docs/SOURCES.md) и [авторизация в S3](docs/S3.md) | Повторно открываемый источник DataFrame |
| Продолжить применение после остановки | [`transform_batches` и `checkpoint_status`](docs/CHECKPOINTS.md) | Готовый префикс и состояние истории |
| Автоматически выбрать методы и построить признаки | [`auto_select` и `AutoSelector`](docs/AUTO.md) | Отчёт, решение и обученный трансформер |
| Контролировать FDR при известном гауссовском распределении входов и независимых строках | [`gaussian_knockoffs`](docs/REVIEW.md) | Статистики и общий порог knockoff+ для бинарной цели |
| Найти избыточные поля и проверить их исключение | [`dependence_report` и `prune_redundancy`](docs/REDUNDANCY.md) | Сильные связи, VIF и потери качества |
| Учесть стоимость, лимит и общие вычисления | [`recommend`](docs/COST_SEARCH.md) | Допустимые наборы и их качество |
| Оценить переходы, скрытые состояния и фрагменты рядов | [`discover_states`](docs/STATES.md) | Признаки Маркова, HMM и shapelets |
| Исследовать связи объектов во времени | [`discover_graphs`](docs/GRAPHS.md) | Степени, пути, повторные контакты и доступный риск |
| Быстро выбрать столбцы для бинарной цели | [`quick_select`](docs/QUICK.md) | Список признаков или подробное решение |
| Убрать пустые, постоянные и совпадающие колонки | [`clean_features`](docs/CLEANING.md) | Таблица и причины исключения |
| Создать взаимодействия и расстояния до классов | [`generate_features` и `FeatureGenerator`](docs/TABULAR.md) | Новые колонки, источники, формулы и рейтинг |
| Сравнить 39 табличных методов, в том числе MI, ANOVA и mRMR | [`select`](docs/METHODS.md) | Ранги и метрики каждого метода, общий ранг для нескольких методов |
| Проверить добавку к прогнозу модели | [`recommend`](docs/RECOMMEND.md) | Предложения, выбранный набор и результат проверки на отдельной выборке |
| Найти правила и выгрузить их в SQL | [`discover_rules`](docs/RULES.md) | Фиксированные индикаторы и рейтинг сочетаний |
| Найти цепочки событий и подобрать обе границы интервала | [`discover_sequences`](docs/PATTERNS.md) | Генератор признаков для нового журнала |
| Подобрать агрегаты и окна по журналу или массивам | [`select_sequences`](docs/SEQUENCES.md) | Рейтинг комбинаций поля, статистики и окна |
| Проверить сумму в канале или историю сочетания полей | [`segments` и `same_as_current`](docs/SEGMENTS.md) | Смешанные агрегаты в том же рейтинге |
| Повторять отбор внутри фолдов или применять выбранные правила к новым данным | [`MIFSiftSelector`](docs/PIPELINE.md) и [`SequenceSelector`](docs/reference/API.md#SequenceSelector) | Трансформеры с `fit` и `transform` |

Для многоклассовой цели начните с `select(..., method="mi")` или `select_sequences(..., method="mi")`. Если метки поступают с задержкой, заранее определите, какие из них уже доступны в каждом [временном периоде](docs/TEMPORAL.md).

## Поиск новых признаков вручную

В бинарной задаче можно искать сочетания условий, цепочки событий и интервалы со смещением. Например, риск может вырасти при оплате с нового устройства через конкретный канал. В истории может быть важен порядок двух действий или средняя сумма за операции с шестой по десятую в прошлом.

В этом примере `train` содержит события с уже известной разметкой, `later` — последующий журнал в хронологическом порядке. Поле `risk` содержит вероятность, полученную без использования метки текущей строки. [Полный пример](examples/discovery.py) создаёт обе таблицы и выводит формулы SQL.

```python
import mifsift as ms
from examples.discovery import transactions  # из репозитория

events = transactions()
train, later = events.iloc[:8000], events.iloc[8000:]
base = dict(baseline="risk", baseline_kind="probability")
rules = ms.discover_rules(
    train, "fraud", features=["amount", "channel", "new_device"],
    search="hybrid", method="bias_scan", budget=256, top_k=4, **base
)
history = ms.discover_sequences(
    train, "fraud", entity="client", time="at", events="channel",
    values="amount", windows=[2, 5, 10], top_k=4
)
print(rules.report_[["description", "observed", "expected", "score"]].head())
print(history.report_[["description", "support", "score"]].head())

result = ms.recommend(
    later, "fraud", discovery=[rules, history], context=train,
    method=["mi", "anova"], final_model="boost", on_failure="reject", **base
)
print(result.confirmed_features)
print(result.audit)
```

Без прогноза уберите `**base` и используйте `method="mi"` или `"mdl"` в `discover_rules`. Bias Scan ищет недооценку риска. Стратегия `hybrid` объединяет Random Intersection Trees и MCTS. Для сравнения отдельно доступны `beam`, `rit` и `mcts`. В `discover_sequences` передайте `method="patterns"` для цепочек, `"intervals"` для подбора границ или оставьте `"auto"` для обоих вариантов.

Генератор хранит определения в обученном объекте. Применяйте `rules.transform(future)` и `history.transform(future, context=past)`. В `select`, `quick_select` и `recommend` параметр `discovery` добавляет выходы обученных генераторов и только явно перечисленные `features`. Обучайте генераторы отдельно до проверки. Рейтинг `report_` вычислен на обучающей части. Если все списки `selected_features_` пусты, добавлять нечего.

`ms.visualize(rules).to_html("rules.html")` сохранит автономный отчёт. Для маскирования категорий укажите `mask_categories=True`. Для проверки готовых столбцов доступны `p_value=True` и отдельно `filter_by_q=True` в `select` на независимых данных.

В [сравнении](docs/BENCHMARK_0100.md) новые методы помогли на искусственных задачах с цепочкой и сдвинутым окном. На реальных данных лучшими оказались прежние методы или их результат совпал с новым. В ручном режиме поиск новых признаков включается явно.

[Правила](docs/RULES.md) · [Цепочки и интервалы](docs/PATTERNS.md) · [Сравнение с 0.9.1](docs/BENCHMARK_0100.md) · [Обзор серии 0.10](docs/ROADMAP.md)

## История операций и смешанные агрегаты

Можно искать полезные окна по числу событий и по времени, сравнивать текущую операцию с прошлым и проверять сочетания нескольких полей. Например, для каждого клиента проверим гипотезу, что риск связан с суммой платежей через приложение среди последних 20 операций. В тестовых данных эта зависимость задана явно.

```python
import numpy as np
import pandas as pd
from mifsift import select_sequences

rng = np.random.default_rng(91)
n = 8000
df = pd.DataFrame({
    "client": np.arange(n) % 40,
    "at": pd.date_range("2025-01-01", periods=n, freq="min"),
    "amount": rng.exponential(100, n),
    "fee": rng.uniform(0, 3, n),
    "channel": rng.choice(["app", "pos", "atm"], n),
    "currency": rng.choice(["USD", "EUR"], n),
})
app = df.amount.where(df.channel == "app", 0.0)
past = app.groupby(df.client).transform(
    lambda x: x.shift().rolling(20, min_periods=1).sum()
)
df["fraud"] = rng.binomial(1, np.where(past > 1150, 0.28, 0.006))

report = select_sequences(
    df, "fraud", sequences=["amount", "fee"], entity="client", time="at",
    aggregations={"amount": ["sum", "max"], "fee": ["mean"]},
    segments={"channel": ["app", "atm"]},
    same_as_current=["channel", ("channel", "currency")],
    segment_aggregations={"amount": ["sum", "count", "sum_share"]},
    windows=[5, 20, "1d"], segment_window="both", method="mi",
)
print(report[["feature", "match_rate", "coverage", "score"]].head(3))
```

В этом примере первым по MI оказался `amount__sum__20__by_channel=app__global`. Поле `match_rate` показывает, в какой доле строк в окне встретился хотя бы один платёж через приложение. Поле `coverage` показывает долю конечных значений агрегата. У суммы она может быть равна единице даже при редких совпадениях, поскольку сумма без совпадений равна нулю.

Для автоматической проверки набора на следующих периодах замените `method="mi"` на `method="auto"`. Список для добавления находится в `report.attrs["features_to_add"]`. Проверку всего набора показывает `report.attrs["audit"]`. Предыдущие исходы по умолчанию в признаки не входят.

- `segment_window="global"` по умолчанию ищет нужный канал среди последних N операций клиента. `"segment"` берёт последние N операций именно в этом канале. `"both"` сравнивает оба варианта. Длительности проверяются один раз.
- `segments=["channel", ("channel", "currency")]` автоматически выбирает частые каналы и сочетания без использования таргета. `max_segments=5` ограничивает число значений на ключ. В режиме `auto` частоты определяются на первом периоде. `SequenceSelector.transform` применяет сохранённые правила к следующим операциям.
- `same_as_current` использует категорию текущей операции. Для историй в массивах укажите соответствие `same_as_current={"past_channels": "channel"}`. Сама операция в историю не входит.
- Если оставить `segments` и `same_as_current` равными `None`, сохраняется обычный отбор. Для оценки только смешанных признаков можно передать `aggregations=[]`.

[Руководство и примеры расчёта](docs/SEGMENTS.md) · [Запускаемый пример](examples/segments.py) · [Сравнение с 0.9.0 на двух синтетических задачах](docs/BENCHMARK_091.md).

## Массивы истории, окна и доступность меток

Какие прошлые операции помогают предсказать текущую? `select_sequences` проверяет пары «статистика, окно». Поддерживаются массивы чисел в ячейках и журнал отдельных событий. По умолчанию в массиве последняя операция самая свежая. Текущую сумму передавайте отдельно.

```python
from mifsift import select_sequences

# past_amounts содержит только прошлые суммы клиента, от старых к новым.
report = select_sequences(
    df, "fraud", sequences="past_amounts", current="amount",
    conditional=["old_score"], time="at", top_k=4,
)
print(report.attrs["features_to_add"])
print(report.attrs["audit"])
print(report.loc[report.selected, ["feature", "coverage", "score", "audit_gain"]])
```

Для журнала используйте `sequences="amount", entity="client", time="at", current=True`. События с одинаковым временем друг друга не видят. Окна можно подбирать автоматически или задать сетку `windows=[3, 5, 20, "6h", "7d"]` при наличии времени событий. `SequenceSelector` сохраняет выбранные правила и применяет их к новым операциям через `transform(future, context=history)`.

- `method="auto"` сначала оценивает MI, затем сравнивает наборы по Average Precision и проверяет итог на следующем периоде. `score` относится к первичной MI, `audit_gain` — ко всему набору. Для быстрого ранжирования есть `method="mi"`.
- По умолчанию проверяются интерпретируемые агрегаты. `feature_set="all"` добавляет свёртки для поиска локальных пиков и изменений. `aggregations="all"` расширяет перечень обычных статистик.
- Прошлые исходы по умолчанию не участвуют. Для оценки энтропии переноса задайте `method="transfer_entropy"` и момент получения метки `label_available_at="known_at"` или задержку `label_delay="1d"`. Учитываются только исходы, известные строго до прогноза.

[Руководство и разбор отчёта](docs/SEQUENCES.md) · [Запускаемый пример](examples/sequences.py) · [54 запуска на Electricity и двух синтетических задачах](docs/BENCHMARK_090.md).

## Вклад в широком векторе

Когда строки почти не повторяются, для сравнения полного вектора и вектора без одного признака можно перейти от подсчёта частот к проверке на отложенных данных. Оба метода включаются явно.

- `loco` переобучает модель без каждого кандидата. По умолчанию ранжирует по снижению logloss в натах. Поддерживает `metric="ap"` и бизнес-метрики. Входит в базовый пакет.
- `masked_mine` обучает одного критика PyTorch на фолд с разными масками входа. На проверке измеряет, как меняется его оценка при скрытии одного кандидата. Для установки используйте `python -m pip install "mifsift[torch]"`.

```python
from mifsift import Config, select

# df содержит event, old_score и колонки из candidates.
report = select(
    df, "event", features=candidates, conditional=["old_score"],
    method=["permutation", "loco", "masked_mine"], cv=3, top_k=10,
    config=Config(loco_model="boost", mask_batch_size=8),
)
print(report.loc[report.selected, [
    "method", "feature", "rank", "score", "metric", "positive_folds",
]])
```

Сравнивайте `score` внутри метода. Для `loco` общий выигрыш пачки показывает `batch_delta_logloss`, для `masked_mine` — `masked_joint_nats`. Отрицательный общий результат требует отдельной проверки. Эти модельные оценки могут отличаться от истинной условной MI. [Формулы и интерпретация](docs/WIDE_MI.md) · [Запускаемый пример](examples/wide_mi.py).

[На четырёх открытых задачах](docs/BENCHMARK_083.md) с 57–1 558 колонками и лимитом до десяти признаков лучший средний AP показал `permutation`. LOCO лидировал на Spambase. На Madelon нейросетевой критик на всех 500 входах вернул пустой набор, а после предварительного отбора 32 кандидатов дал AP 0,9301. [Опыты с известным сигналом](docs/INTERACTIONS_083.md) показывают, когда лучше сохранить дискретную оценку.

## Взаимная информация всего вектора

Для короткой пачки кандидатов `unique_mi` измеряет потерю информации при удалении одной колонки, а `shapley_mi` распределяет общий сигнал по среднему вкладу в разных порядках. В обоих методах `joint_mi` показывает информацию всей пачки относительно `conditional`. Считаются частоты наблюдаемых дискретных состояний на CPU.

```python
import numpy as np
import pandas as pd
from mifsift import Config, select

a, b, c = np.tile(np.indices((2, 2, 2)).reshape(3, -1), 200)
signals = pd.DataFrame(dict(a=a, b=b, c=c, event=a ^ b ^ c))
table = select(
    signals, "event", method=["mi", "pair_mi", "unique_mi", "shapley_mi"],
    config=Config(bins=2, mi_normalization="target", mi_report_all=True),
)
print(table[["method", "feature", "score", "score_feature", "score_none", "joint_mi"]])
```

Здесь сигнал появляется только при сочетании трёх флагов. При отключении любого из них теряется вся информация. Шепли делит сигнал поровну. При точных дублях удаление одной копии может ничего не менять, поэтому сначала объедините дубли или используйте `shapley_mi`. По умолчанию до восьми кандидатов учитываются все подмножества, дальше используются 128 случайных порядков.

В `mi`, `stats`, `pair_mi`, `unique_mi` и `shapley_mi` можно выбрать `target`, `feature`, `geometric`, `arithmetic`, `min`, `max` или `none`. По умолчанию остаётся энтропия таргета. `mi_report_all=True` добавляет все семь оценок в отчёт, а `bias_correction=False` отдельно отключает поправку на случайный сигнал.

[Формулы и ограничения](docs/MULTIVARIATE_MI.md) · [Пример с условным отбором](examples/vector_mi.py) · [Сравнение с 0.8.1](docs/BENCHMARK_082.md). На пяти открытых задачах среди фильтров с бюджетом до трёх из шести кандидатов лучший средний AP показал mRMR. На тройном XOR, включая редкий вариант, `unique_mi` и `shapley_mi` нашли все три входа во всех 20 опытах. При большом числе уникальных векторов проверьте `singleton_fraction` и качество на независимой выборке.

## Своя метрика качества

Модель можно оценивать по рублям, числу пойманных событий или стоимости проверки. Передайте Python-функцию через `metric` в `select` и `quick_select`, через `metric` в автоматическом режиме `select_sequences` или через `final_metric` в `recommend`. Функция получает правильные метки, прогнозы для тех же строк и именованные массивы из `metric_data`. Встроенные метрики продолжают работать как раньше. [Справочник](docs/reference/API.md#custom_metrics) · [Примеры с лимитом проверок](examples/business_metrics.py).

В примере считаем, какую долю суммы мошеннических операций удалось обнаружить при пороге 10%. Порог выбирают заранее. Для фиксированного бюджета проверок в [руководстве](docs/BUSINESS_METRICS.md) показано, как обрабатывать равные скоры на границе.

```python
from examples.business_metrics import transactions
from mifsift import quick_select

def ruble_recall(y_true, y_score, *, amount):
    fraud = amount * y_true
    total = fraud.sum()
    return fraud[y_score >= 0.10].sum() / total if total else 0.0

result = quick_select(
    transactions(), "fraud", metric=ruble_recall,
    metric_data={"amount": "amount_rub"},
    return_report=True, top_k=2, on_failure="reject",
)
print(result.features_to_add)
print(result.audit[["metric_name", "baseline", "score", "gain", "decision"]])
```

По умолчанию выигрывает большее значение. Для минимизации потерь укажите `greater_is_better=False`. Положительный `gain` всегда означает улучшение. По умолчанию служебная колонка `amount_rub` не участвует в отборе. Чтобы проверить её как признак, включите её в `features` явно.

## Другие возможности

[Кодирование и критерии](docs/CATEGORIES.md) · [Графики](docs/VISUALIZATION.md) · [Интерактивный отчёт](examples/gallery/overview.html) · [Пример отчёта](examples/report.html) · [Статистические проверки](docs/INFERENCE.md) · [Сравнение на открытых данных](docs/BENCHMARK_083.md) · [Пример антифрода](examples/antifraud.py) · [Пример XOR](examples/xor.py)

- [Справочник](docs/reference/API.md) описывает все 39 методов, их параметры, выходные поля, статистические проверки и ограничения. [Автономная версия с поиском](docs/reference/index.html) работает без сети. Откройте `docs/reference/index.html` из архива исходников в браузере. [Как собрать справочник](docs/reference/README.md).
- [`quick_select`](docs/QUICK.md) в режиме `strategy="auto"` сравнивает до семи наборов. В их числе ANOVA, Extra Trees и MI scikit-learn. На временных данных для смены прежнего победителя требуется устойчивость на нескольких окнах. Для алгоритма 0.7.0 укажите `strategy="tournament"`, для 0.6.0 — `strategy="search"`.
- [`recommend`](docs/RECOMMEND.md) в обычном поиске также использует все три классических метода. `Config(classic_max_rows=8192)` ограничивает объём двух самых дорогих из них. В быстром режиме это значение уже установлено.
- [`pair_mi`](docs/INTERACTIONS.md) ищет пары со слабым индивидуальным сигналом. [`ks` и `permutation`](docs/SCREENING.md) измеряют различие распределений и падение качества при перемешивании столбца в общей модели соответственно.
- [`MIFSiftSelector`](docs/PIPELINE.md) встраивает отбор в `Pipeline`, `cross_validate` и `GridSearchCV`. Он выбирает исходные столбцы заново в каждом обучающем фолде.

**Как выбрать режим.** В [эксперименте на десяти задачах](docs/BENCHMARK_080.md) средний AP быстрого режима составил 0,7296, предыдущего — 0,7330, Extra Trees — 0,7285. Расширенный поиск с подбором по CatBoost получил 0,7395. Медианное время отбора выросло с 0,23 до 0,47 с у быстрого режима. Разница зависит от задачи. На транзакциях среди этих селекторов лучше сработал `sklearn_mi`. Прежде чем ограничивать число признаков, оцените и модель со всеми доступными столбцами. [Интерактивная таблица](docs/comparison_080.html) показывает разницу с выбранным методом и состав каждого набора.

**Контроль результата.** При отборе с нуля `quick_select` и `recommend` по умолчанию возвращают лучший допустимый непустой набор с `UnconfirmedSelectionWarning`, если контроль не прошёл. В автоматических пайплайнах задайте `on_failure="reject"` или используйте `confirmed_features`. При наличии `baseline` или `conditional` для рекомендации по-прежнему требуется подтверждение.

## Какие признаки брать

Для бинарной цели вызов `quick_select(df, "fraud")` возвращает список из **0–5 признаков**. На вход подайте строки в порядке от прошлого к будущему и только те столбцы, которые доступны при прогнозировании. Внешние идентификаторы и столбцы с результатами расследований заранее исключите. Положительный класс по умолчанию — большая из двух меток. Иной класс задайте через `positive_label`.

Пример из корня проекта использует [синтетические данные](examples/antifraud.py). В своём проекте достаточно импорта из `mifsift` и вызова на своей таблице.

```python
from examples.antifraud import transactions
from mifsift import quick_select

df = transactions()
features = quick_select(df, "fraud")
print(features)
```

В этом примере получены `['velocity', 'old_logit', 'region', 'noise']`. В выигравший набор попала шумовая колонка `noise`. Контроль проверяет прирост набора целиком и не доказывает полезность каждого столбца. Если модель уже есть, укажите её скор. Подробный результат позволяет увидеть и проверявшийся набор, и окончательный ответ.

```python
q = quick_select(
    df, "fraud", conditional=["old_logit"], baseline="old_logit",
    categorical=["random_vendor"], return_report=True, device="cpu",
)
print(q.features_to_add)
print(q.overview[["method", "features", "gain", "winner"]])
print(q.audit[["baseline", "score", "gain", "quick_reason", "quick_margin"]])
```

На этом запуске выбраны `velocity` и `region`. AP на контроле выросла с 0,01965 до 0,12885 относительно модели на одном скоре. AP самого исходного скора равна 0,02488. В `baseline` по умолчанию ожидаются логиты. Для вероятностей задайте `baseline_kind="probability"`.

Проверьте `q.audit.decision` и `q.audit.quick_reason`, даже если список непустой. Набор мог не пройти проверку по выбранной метрике или по устойчивости прироста. `q.selected_features` хранит предложение до контроля, `q.features_to_add` совпадает с коротким ответом. При независимых строках доступен `chronological=False`. По умолчанию отбор и проверка вместе используют до 200 000 строк с сохранением порядка и близкой доли событий в каждом из трёх периодов. Параметр `max_rows=None` снимает ограничение.

[Открыть отчёт быстрого запуска](examples/gallery/quick.html) · [Как устроено решение и когда нужен полный отбор](docs/QUICK.md) · [Сравнение на повторных выборках](docs/VALIDATION.md)

## Полный отчёт по методам

```python
import numpy as np
import pandas as pd
from scipy.special import expit
from mifsift import Config, select

rng = np.random.default_rng(42)
n = 40_000
logit = -5.8 + rng.normal(size=n)
speed = rng.normal(size=n)
df = pd.DataFrame({
    "base": logit,
    "speed": speed,
    "country": rng.choice(["RU", "KZ", None], size=n),
    "noise": rng.normal(size=n),
    "fraud": rng.binomial(1, expit(logit + 1.4 * speed - 1)),
})

report = select(
    df, target="fraud",
    features=["speed", "country", "noise"],
    conditional=["base"], baseline="base", baseline_kind="logit",
    method=["mi", "cmim", "newton", "ap"],
    cv=3, min_positive_folds=2, top_k=1, device="cpu",
)
print(report[["method", "rank", "feature", "score", "metric", "selected", "reason"]])
```

Для одного метода достаточно `method="mi"`. Параметр `selected_only=True` возвращает отмеченные строки с их исходными рангами. Итоговый список одного метода можно получить через `report.query("method == 'ap' and selected").feature.tolist()`. При пакетном запуске ранги считаются внутри каждого метода. Усреднять разнородные оценки напрямую нельзя.

## Несколько методов и итоговый набор

При передаче списка в `select` к каждой строке добавляются `combined_rank` и `combined_score`. Они показывают общий приоритет для проверки. Метод `recommend` делает следующий шаг и обучает модели на разных наборах. Он возвращает объект `Recommendation`. Обе функции используют одинаковые аргументы данных и скрининга.

```python
from mifsift import recommend

result = recommend(
    df, "fraud", features=["speed", "country", "noise"],
    conditional=["base"], baseline="base",
    method=["mi", "cmim", "raw_ap", "ap", "newton"],
    final_model="auto", final_metric="ap", device="auto",
    shortlist_size=12, top_k=2, min_gain=0.0, stability=0.0,
    p_value=False, filter_by_q=False, random_state=42,
)
print(result.selected_features)
print(result.ranking)
print(result.overview[["method", "features", "baseline", "score", "gain"]])
print(result.audit)
```

| Результат | Что смотреть |
|---|---|
| `selected_features` | Набор, зафиксированный до контроля. Пустой список допустим |
| `features_to_add` | Результат с учётом `on_failure`. При `audit.fallback=True` это предварительное предложение |
| `confirmed_features` | Только набор, прошедший контроль. При отказе возвращается `[]` |
| `ranking` | Все кандидаты. `combined_rank` показывает место по совокупности методов. В `rank` сначала идут рекомендованные по убыванию `loss_if_removed`, потом остальные в порядке общего рейтинга. `decision` объясняет решение |
| `report` | Первичные оценки каждого метода на выборке отбора. `support` — сколько методов выбрали признак, `family_support` — сколько семейств поддержали, `available_families` — сколько могли оценить |
| `overview` | Сравнение предложений по окнам подбора. `combined` — верх общего рейтинга, `final` — результат поиска. `gain` всегда положителен при улучшении. `n_selected` учитывает весь список метода до ограничения набора, `size` — фактически проверенное число признаков |
| `search` | Предложения, шаги добавления и удаления, изменение метрики, причина удаления. Повторные запросы одного набора используют кэш оценок |
| `audit` | Контрольное сравнение зафиксированного набора с базой на третьей выборке. Проверьте `decision`, `decision_reason`, `gain`, `positives` и при наличии `ci_low`, `ci_high`. Статус `improved` указывает только на знак разности. При `no_gain` результат не подтвердился |

По умолчанию для бинарной задачи выделяются три непересекающиеся части примерно 60/20/20. Без групп при стандартных параметрах они идут по порядку строк, в том числе для числовых данных. Для независимых наблюдений можно выбрать `chronological=False` при отключённом временном кодировании. На первой работают селекторы, на второй выбирается набор, на третьей измеряется его качество после переобучения на первых двух частях. С `groups` разделение сохраняет группы целиком. Временные границы задавайте через `split=(screen, tune, audit)`, при необходимости оставляя зазоры. Внутренние индексы `cv` относятся **только к первой части**. Передавайте прогнозы, полученные без доступа к меткам проверяемых строк. Пример с временными окнами есть в [examples/compare.py](examples/compare.py).

**Турнир селекторов.** [Пример отчёта](examples/gallery/tournament.html) и [код запуска](examples/tournament.py). Для сравнения методов на растущей истории задайте `strategy="tournament"`. На каждом окне отбор повторяется по доступным данным. Метод выбирается по взвешенному приросту AP до контроля. Набор определяется заново на всей доступной истории перед контролем. В этом режиме `ranking` следует порядку победителя, а индивидуальное удаление не проводится.

```python
cup = recommend(
    df, "fraud", features=["speed", "country", "noise"],
    conditional=["base"], baseline="base", strategy="tournament",
    time_windows=3, top_k=2, final_model="boost", device="cpu",
)
print(cup.overview[["method", "window_gains", "winner", "features"]])
print(cup.audit[["winner", "time_windows", "gain", "decision"]])
print(cup.confirmed_features)
```

По умолчанию `time_windows=3` даёт окнам веса 1/6, 2/6 и 3/6. При нехватке событий окон будет меньше. `time_windows=1` оставляет одну общую оценку. Все способы отбора и [правила чтения отчёта](docs/TEMPORAL.md) используют отдельную контрольную часть.

**Отсев и условный турнир.** Для отсева задайте `elimination=True`. Выбывшие методы остаются в `overview` и `search`. Они не проходят повторный отбор. Когда нужна добавка к работающей модели, можно одновременно сравнить состав и длину добавки.

```python
addition = recommend(
    df, "fraud", features=["speed", "country", "noise"],
    baseline="base", strategy="conditional_tournament",
    top_k=3, elimination=True, final_model="boost", device="cpu",
)
print(addition.confirmed_features)
print(addition.overview[["method", "prefix", "time_windows", "eliminated_after", "winner"]])
print(addition.audit[["gain", "gain_vs_frozen", "decision"]])
```

Для обучаемой базы вместо `baseline="base"` укажите `conditional=["base"]`. Вероятности требуют `baseline_kind="probability"`. В примере `base` содержит логиты. [Порядок отбора](docs/TOURNAMENT.md) · [Пример с готовым скором](examples/conditional.py) · [HTML-отчёт](examples/gallery/conditional.html).

**Как устроен поиск.** Каждый метод ранжирует кандидатов в своей шкале. Ранги нормируются, затем усредняются внутри семейств и между семействами. Три прямые метрики вместе имеют вес одного семейства. Проверка, неприменимая к номинальной категории, пропускается. На одной модели сравниваются предложения методов, общий список, последовательное добавление и пустой набор. Из лучшего предложения удаляются лишние признаки с повторным обучением. Это ограниченный поиск, глобальный оптимум не гарантирован.

- `final_metric="ap"` задаёт Average Precision для сравнения наборов. Ещё доступны `roc_auc`, `pr_auc`, `logloss`, `precision_at_k` и `recall_at_fpr`. Аргумент `metric` управляет первичными модельными проверками. Оба параметра принимают [свою функцию](docs/BUSINESS_METRICS.md).
- `final_model="auto"` выбирает CatBoost, если он установлен, иначе HistGradientBoosting из sklearn. При внешнем скоре CatBoost достраивает деревья к фиксированному логиту. В `boost` базовая модель калибруется на скоре. Для обоих вариантов в `audit` есть сравнение с исходным прогнозом `gain_vs_frozen`. Для воспроизводимости укажите `"catboost"` или `"boost"` явно.
- `shortlist_size=12` ограничивает число отобранных каждым методом и размер пула для последовательного поиска. `top_k=5` ограничивает каждое предложение и итоговый набор. `min_gain` — штраф за один признак в единицах целевой метрики. Например, `0.001` для AP означает 0,1 процентного пункта.
- `stability=0.0` отключает проверку вариативности при удалении. С `stability=1.0` вклад должен дополнительно перекрыть оценку разброса по частям проверочной выборки. Это более строгая эвристика, способная потерять полезный признак. В [эксперименте](docs/VALIDATION.md) сравниваются оба режима.
- `p_value=True` включает статистику скрининга и парную проверку единственного зафиксированного набора в `audit`. `filter_by_q=True` отдельно фильтрует кандидатов при скрининге. `selected_only=True` сокращает `report` и `ranking`, `columns` задаёт столбцы `report`. Параметры отображения не влияют на поиск.

**Пример из [сценария сравнения](examples/compare.py).** На синтетических данных при `--model catboost --device cpu` с `stability=1.0` и `min_gain=0.0005` получен такой фрагмент `ranking`.

| rank | feature | combined_rank | combined_score | loss_if_removed | decision |
|---:|---|---:|---:|---:|---|
| 1 | velocity | 1 | 1,0000 | 0,07945 | recommended |
| 2 | region | 2 | 0,8000 | 0,05689 | recommended |
| 3 | random_vendor | 3 | 0,4667 | — | unstable |
| 4 | noise | 4 | 0,2750 | — | not_retained |
| 5 | repeat_score | 5 | 0,0000 | — | no_support |

На втором периоде без `region` итоговый набор потерял 0,05689 AP. Признак `random_vendor` немного улучшал AP на этой части, но его вклад оказался нестабилен. На контрольных 20 000 строках со 113 событиями AP базового прогноза составила 0,02488, с двумя новыми признаками — 0,15459. С флагом `--infer` для прироста 0,12971 получен 95%-й парный бутстреп-интервал [0,05609, 0,18787]. Эти числа иллюстрируют чтение отчёта. Параметры, выбранные с оглядкой на контрольный результат, требуют нового независимого периода.

[Формулы общего рейтинга и условия проверки](docs/RECOMMEND.md) · [Подготовка выпуска](docs/RELEASE.md)

## Категории и визуальный отчёт

[Открыть автономный HTML](examples/gallery/overview.html) · [Пример на 40 000 строках](examples/visual.py) · [Карточка категории в PNG](examples/gallery/channel.png) · [Матрица согласия](examples/gallery/agreement.png)

В примере ниже используется `df` из первого запуска. Для упорядоченных статистик расположите строки в хронологическом порядке **до** запуска. Реальные идентификаторы, хранящиеся как числа, явно перечисляйте в `categorical`.

```python
from mifsift import Config, recommend, visualize

cfg = Config(cat_encoding="auto", cat_order="time", cat_metric="ap")
choice = recommend(
    df, "fraud", conditional=["base"], baseline="base",
    categorical=["country"],
    method=["mi", "chi2", "g_test", "hellinger", "raw_ap", "tree", "boost"],
    final_model="boost", final_metric="ap", config=cfg, device="auto",
    top_k=2, cv=3, p_value=False,
)
print(choice.report.loc[choice.report.encoder.notna(),
                        ["feature", "method", "encoder", "encoder_by_fold"]])

view = visualize(choice, df, "fraud", mask_categories=False)
view.to_html("features.html")
view.save("country.png", "profile", feature="country")
view.save("agreement.svg", "agreement")
fig = view.plot("curves", feature="speed")
```

`cat_encoding="auto"` сравнивает варианты внутри обучения на каждом окне для `tree`, `boost`, `permutation`, `loco` и итоговой модели `final_model="boost"`. Временной режим использует только более ранние метки в статистиках обучающих строк. Для внешней проверки словарь фиксируется на обучающем окне. Целочисленный `cv` при таком режиме и категориальных входах строит последовательные расширяющиеся окна, а `recommend` по умолчанию делит строки на последовательные 60/20/20. При задержке разметки заранее подготовьте доступную на момент события историю. Разрыв между окнами задаётся явно и сам по себе не учитывает задержку внутри обучающего окна. По умолчанию `Config()` сохраняет прежнюю обработку `native`.

`encoder="mixed"` означает, что разные окна выбрали разные представления. В `encoder_by_fold` приведены победители, а в `encoder_validation` — метрики их внутреннего сравнения. Через `cat_overrides={"country": "onehot"}` можно зафиксировать отдельный столбец. Для независимых наблюдений доступен `cat_order="random"`. Подробности и ограничения собраны в [руководстве по категориям](docs/CATEGORIES.md).

В `chi2` смотрите на исправленную V Крамера в `score` и исходную статистику в `chi2`. Для `g_test` основной балл равен доле объяснённой энтропии без поправки MI. `hellinger` сравнивает распределения признака по двум классам. Все три метода поддерживают `conditional`, `p_value=True`, интервалы и отдельный `filter_by_q=True`.

`visualize` принимает и результат `select`. Без исходной таблицы доступен сводный обзор. Если передать таблицу и таргет, появятся карточки. В `recommend` они строятся по первой части данных. Имена категорий видны по умолчанию, скрываются через `mask_categories=True`. [Все виды графиков и их интерпретация](docs/VISUALIZATION.md).

## Как читать отчёт

[Открыть готовый пример с переключателями](examples/report.html) · [Воспроизвести расчёт](examples/report.py) · [Как получены p-value и интервалы](docs/INFERENCE.md)

В примере 6 000 синтетических транзакций, 91 положительная метка (1,52%) и четыре кандидата. `known` уже используется, `baseline` содержит сохранённые логиты, `known_copy` полностью повторяет `known`. Пример можно запустить из корня установленного проекта.

```python
from examples.report import dataset
from mifsift import Config, select

transactions = dataset()
args = dict(
    data=transactions,
    target="fraud",
    features=["velocity", "age_days", "noise", "known_copy"],
    conditional=["known"],
    baseline="baseline",
    method=["raw_roc_auc", "raw_ap", "raw_pr_auc", "mi", "newton"],
    cv=3, device="cpu", config=Config(bins=8), random_state=42,
)
report = select(
    **args, p_value=True, n_bootstrap=499, confidence_level=0.95,
    filter_by_q=True, alpha=0.05, columns="compact",
)
print(report.to_string(index=False))
```

Перед расчётом библиотека один раз выводит сообщение «MIFSift — включён расчёт p-value. Проверки и оценка неопределённости займут больше времени».

### Прямой ROC-AUC одного признака

Ниже приведены реальные строки примера с округлением. Для компактности две границы интервала показаны вместе. В DataFrame это `ci_low` и `ci_high`.

| Ранг | Признак | По x | По −x | Score | 95% ДИ | p-value | q-value | Решение |
|---:|---|---:|---:|---:|---|---:|---:|---|
| 1 | age_days | 0,259 | 0,741 | 0,741 | 0,695–0,787 | 2,85·10⁻¹⁵ | 1,14·10⁻¹⁴ | selected |
| 2 | velocity | 0,738 | 0,262 | 0,738 | 0,691–0,785 | 5,88·10⁻¹⁵ | 1,18·10⁻¹⁴ | selected |
| 3 | known_copy | 0,604 | 0,396 | 0,604 | 0,554–0,653 | 2,78·10⁻⁸ | 3,70·10⁻⁸ | redundant |
| 4 | noise | 0,534 | 0,466 | 0,534 | 0,500–0,594 | 0,261 | 0,261 | fdr |

**Что следует из таблицы**

1. У `age_days` меньшие значения связаны с большим риском. При ранжировании по `−age_days` примерно 74,1% случайных пар «событие и обычная транзакция» упорядочены верно с половинным зачётом совпадений. Это не вероятность мошенничества.
2. У `velocity` направление противоположное. Близкие ROC-AUC сами по себе не доказывают, что один признак сильнее другого. Для их сравнения потребовался бы отдельный парный тест.
3. `known_copy` связан с таргетом, но дублирует имеющийся вход. В `mi` после учёта `known` у него 0, а в `newton` доверительный интервал прироста содержит 0. Малого p-value в прямом тесте недостаточно для включения в модель.
4. У `noise` при выборе лучшего направления score немного выше 0,5. Убедительных свидетельств связи нет. Если установить `filter_by_q=False`, эта строка пройдёт стандартные пороги прямого ROC-AUC, хотя её q-value останется равным 0,261.

### Сопоставление методов

| Признак | Прямой AP | Условная MI с поправкой | Снижение log-loss | 95% ДИ снижения |
|---|---:|---:|---:|---|
| age_days | 0,06344 | 0,07515 | 0,00317 | [0,00177, 0,00456] |
| velocity | 0,04780 | 0,05773 | 0,00323 | [0,00186, 0,00460] |
| known_copy | 0,02259 | 0 | 0,00010 | [−0,00030, 0,00049] |
| noise | 0,01705 | −0,00475 | −0,00073 | [−0,00126, −0,00021] |

**Практический вывод.** Стоит проверить `age_days` и `velocity` вместе в целевой модели на следующем периоде. В отдельности оба улучшают прогноз относительно бейзлайна. Условная оценка для `age_days` соответствует примерно 7,5% оставшейся энтропии таргета после поправки на случайность. Это не прирост AP на 7,5 п. п. и не гарантия совместного выигрыша.

**Особенность PR-AUC.** В этом же запуске у двоичного `known_copy` прямой трапецеидальный PR-AUC достигает 0,333, а AP равен 0,0226. Интерполяция между немногими порогами даёт большую площадь даже при случайном ранжировании. Под нулевой гипотезой для этого PR-AUC получено p = 1. Для колонок с большим числом совпадений проверяйте также AP и `null_score`.

### Как изменить состав и правила отчёта

```python
# Только оценки. Статистические проверки по умолчанию выключены.
quick = select(**args, columns="compact")

# Добавить p, q и интервалы, сохранив прежние решения.
tested = select(**args, p_value=True, n_bootstrap=499)

# Потребовать прохождения FDR и вернуть только выбранные колонки.
short = select(
    **args, p_value=True, n_bootstrap=499, filter_by_q=True, alpha=0.05,
    selected_only=True, columns=["method", "rank", "feature", "score", "q_value"],
)

# Повторно считать ничего не нужно, если достаточно изменить вид готового отчёта.
shown = tested.loc[tested["passes_fdr"] & tested["selected"],
                   ["method", "feature", "score", "ci_low", "ci_high", "q_value"]]
```

`columns="all"` возвращает полный DataFrame. `"compact"` оставляет главное, список имён задаёт точный состав и порядок. Если запросить отключённое поле, например `q_value` без проверки, библиотека сообщит об ошибке. `selected_only=True` сохраняет исходные ранги. При `top_k` предварительная фильтрация готовой таблицы и новый запуск с `filter_by_q=True` могут дать разные списки, поскольку в обычном ранжировании освободившиеся места можно заполнить следующими кандидатами.

| Поле | Интерпретация |
|---|---|
| `method`, `feature`, `rank` | Метод, кандидат, место внутри метода. В жадных методах это шаг выбора |
| `metric`, `score` | Название и значение критерия. Чем больше, тем выше приоритет. Значения из разных методов имеют разные единицы |
| `score_up`, `score_down`, `direction` | Прямые оценки по $x$ и $-x$. `higher` означает больший риск при большем $x$, `lower` при меньшем, `tie` при равенстве |
| `null_score` | Ожидаемая метрика при случайной расстановке меток для выбранного фиксированного направления с учётом совпадений. p-value дополнительно учитывает поиск направления |
| `mi`, `nmi`, `null_mi`, `target_entropy` | Информация в натах, её доля до поправки, ожидаемая информация при независимости и энтропия цели. В жадном отборе `mi` маргинальна |
| `base_*`, `delta_*` | Исходная метрика и выигрыш. Для log-loss положительное число означает уменьшение потери. У `catboost_batch` сравнение производится с перемешанной колонкой, `batch_delta_*` относится ко всей добавке |
| `ci_low`, `ci_high`, `confidence_level` | Двусторонний интервал для `score` и его номинальный уровень. Для связи со знаком см. также `signed_ci_low` и `signed_ci_high` |
| `p_value`, `p_method` | Вероятность получить столь же или более экстремальную статистику при нулевой гипотезе и название теста. Это не вероятность бесполезности признака |
| `q_value`, `passes_fdr` | Скорректированный p-value внутри метода и результат сравнения с `alpha`. Для включения критерия в решение задайте `filter_by_q=True` |
| `ci_method`, `resamples`, `std_error` | Способ расчёта интервала, число пригодных повторов бутстрепа или стандартная ошибка, где они применимы |
| `conditioning`, `n_scored`, `device` | Способ учёта старой информации, число оценённых наблюдений и основной вычислитель |
| `folds`, `positive_folds`, `fold_std` | Число проверочных окон, количество улучшений и разброс по окнам. Разброс не заменяет доверительный интервал |
| `kind`, `missing_rate`, `constant`, `duplicate_of_conditional` | Тип колонки, доля пропусков, константность, точное совпадение с одним из защищённых входов |
| `selected`, `reason` | Решение и первая причина отказа. `NaN` в общей таблице может означать, что метод не рассчитывает поле |

Коды отказа — `constant` (константа), `redundant` (копия или полностью объяснимый вход), `below_threshold` (недостаточный score), `no_lift` (прямой результат не выше случайного ориентира), `unstable` (мало положительных окон), `fdr` (q выше порога), `no_test` (недостаточно данных для запрошенной проверки), `outside_top_k` (вне лимита), `calibration_only` (достаточно поправить свободный член), `batch_no_gain` (вся пачка не улучшает метрику), `unordered_category` (нет порядка для прямого ранжирования) и `diagnostic_only` (энтропия).

В [HTML-примере](examples/report.html) можно переключать два заранее рассчитанных режима отбора, скрывать статистику и оставлять только выбранные строки. Для новой выборки запускайте `select`. HTML служит демонстрацией, стандартный результат — pandas DataFrame.

## Как выбрать метод

| Задача | Значения `method` | Что означает высокий ранг |
|---|---|---|
| Быстро найти информативные признаки | `mi`, `stats` | Велика доля оставшейся энтропии таргета, объяснённая признаком |
| Сравнить с [классическими методами](docs/CLASSICAL.md) | `sklearn_mi`, `anova`, `extra_trees` | Нормированная оценка MI, доля объяснённой дисперсии или вклад в уменьшение неоднородности в ансамбле |
| Проверить связь категорий и таргета | `chi2`, `g_test`, `hellinger` | Большая скорректированная V Крамера, доля энтропии или различие распределений между классами |
| Различить распределения классов | [`ks`](docs/SCREENING.md) | Максимальный разрыв двух эмпирических функций распределения |
| Найти совместный сигнал у слабых по отдельности входов | [`pair_mi`](docs/INTERACTIONS.md) | Положительная добавка от совместной информации сверх суммы индивидуальных оценок. Смотрите `pair_partner` |
| Измерить вклад вектора | [`unique_mi`](docs/MULTIVARIATE_MI.md) | Удаление признака уменьшает совместную MI при остальных известных |
| Распределить общий сигнал | [`shapley_mi`](docs/MULTIVARIATE_MI.md) | Признак в среднем добавляет много информации при разных порядках входов |
| Оценить вклад после переобучения | [`loco`](docs/WIDE_MI.md) | Без колонки у заново обученной модели падает качество |
| Проверить широкий вектор одной сетью | [`masked_mine`](docs/WIDE_MI.md) | Скрытие колонки снижает оценку на проверке |
| Измерить важность в общей модели | [`permutation`](docs/SCREENING.md) | Качество на отложенных данных падает при перемешивании всего блока исходной колонки |
| Проверить избыточность и взаимодействия | `mrmr`, `jmi`, `cmim` | Хороший следующий шаг жадного отбора с учётом уже взятых колонок |
| Посмотреть статистики | `pearson`, `spearman`, `kendall`, `entropy` | Сильная связь или высокая энтропия. Энтропия сама по себе служит только диагностикой |
| Быстро проверить добавку к логитам | `newton` | Снижение log-loss на валидации после одной регуляризованной поправки |
| Ранжировать по значениям одного признака | `raw_roc_auc`, `raw_ap`, `raw_pr_auc` | Большая из двух оценок по прямой и обратной шкалам. Обучение и бейзлайн для расчёта не используются |
| Сравнить ранжирование событий | `roc_auc`, `ap`, `pr_auc`, `precision_at_k`, `recall_at_fpr` | Прирост соответствующей метрики с той же поправкой |
| Проверить нелинейную добавку | `tree`, `boost` | Улучшение неглубокого дерева или гистограммного бустинга при добавлении кандидата |
| Достроить деревья над скором | `catboost`, `catboost_batch` | Прирост от одного кандидата или падение качества при его перемешивании в общей добавке |
| Проверить нейросетевые критерии | `mine`, `minerva` | Высокая оценка вариационного критерия или его падение при отключении входа |

Список доступен как `mifsift.METHODS`. Названия `apr` и `average_precision` принимаются как синонимы `ap`. Столбец `ap` содержит Average Precision, а `pr_auc` — трапецеидальную площадь под PR-кривой. В качестве самостоятельных методов `raw_roc_auc`, `raw_ap` (также `raw_apr`, `raw_average_precision`) и `raw_pr_auc` оценивают обе шкалы и возвращают их максимум. Они принимают общие аргументы, но оценивают маргинальную связь. Внутри `stats` одноимённые столбцы по-прежнему показывают только исходное направление. У `stats` p-value и интервал относятся к показателю MI в `score`. Для проверки отдельных метрик перечислите их в `method`.

### Ограничение весов MINERVA

`Config(gate_regularizer="interval")` добавляет поэлементный штраф за выход из интервала. Внутри интервала величина постоянна. Для дополнительного подавления малых весов есть `"interval_l1"`. Если нужны строгие границы, включите `project_gates=True`. Кроме того, доступен векторный штраф `"segment_l2"`. Он тяготеет к равным весам. По умолчанию сохраняется `"ratio"`. [Формулы и эксперименты](docs/NEURAL.md).

## Три способа задать бейзлайн

```python
from sklearn.model_selection import TimeSeriesSplit

# Данные упорядочены по времени. gap задан в строках.
kwargs = dict(
    data=df, target="fraud", features=["speed", "country", "noise"],
    method=["catboost", "catboost_batch"], metric="ap",
    cv=TimeSeriesSplit(n_splits=3, gap=200),
    min_positive_folds=2, device="cpu",
    config=Config(depth=3, iterations=24, repeats=3),
)

# 1. Сохранённые скоры. Вместо имени столбца можно передать массив или Series.
by_logit = select(**kwargs, baseline="base")
by_proba = select(**kwargs, baseline=expit(df["base"]), baseline_kind="probability")

# 2. Заранее обученная модель. В conditional укажите её входы в порядке обучения.
# by_model = select(**kwargs, conditional=old_columns, baseline=fitted_catboost)

# 3. Обучение базовой модели заново внутри каждого фолда.
by_fold = select(**kwargs, conditional=["base"])
```

В первом режиме значения должны быть доступными на момент решения. Подойдут сохранённые прогнозы исторической модели либо прогнозы, полученные с корректным исключением проверяемых наблюдений. Библиотека не может установить происхождение скоров. Для готовой модели передавайте новые данные и воспроизводите исходную обработку категорий. Поддерживаются бинарный CatBoostClassifier и классификаторы с `classes_` и `predict_proba`.

В CatBoost новые деревья обучаются только на кандидатах с `Pool(baseline=...)`. Фиксированный логит и добавка суммируются один раз. Внешняя модель остаётся неизменной. В режиме `catboost_batch` сравнивайте `delta_ap` конкретного признака с `batch_delta_ap` всей пачки. Слабый одиночный признак может быть важен во взаимодействии. При сильной корреляции важность перемешивания иногда делится между заменяемыми колонками.

## Входы и контроль отбора

Таблица описывает аргументы `select`. Для журнала событий и массивов есть [отдельное описание параметров](docs/reference/API.md#select_sequences).

| Аргумент | Назначение |
|---|---|
| `data`, `target` | DataFrame, двумерный массив или объект с `to_pandas()`. Таргет задаётся именем, номером колонки массива либо одномерным вектором. Для Series порядок индекса обязан совпадать |
| `features`, `conditional` | Кандидаты и защищённые признаки. При `features=None` берутся все оставшиеся колонки. Исключайте идентификаторы, время и недоступные на момент прогноза поля явно |
| `categorical` | Принудительно номинальные столбцы, например целочисленные коды. Строки, bool и pandas category распознаются автоматически |
| `positive_label` | Положительная метка. По умолчанию последняя в отсортированном наборе из двух классов |
| `baseline`, `baseline_kind` | Вектор, имя колонки или готовая модель. Тип сохранённых скоров задаётся явно как `logit` (по умолчанию) или `probability` |
| `cv`, `groups` | Число стратифицированных фолдов, sklearn-сплиттер или последовательность пар индексов. Группы задаются вектором или именем столбца. При целочисленном `cv` вне временного режима с группами используется StratifiedGroupKFold |
| `metric` | Для малых моделей, Newton и CatBoost по умолчанию `logloss`. Также доступны пять метрик ранжирования из таблицы и Python-функция |
| `metric_data` | Словарь из именованных векторов или названий столбцов, которые передаются в функцию на соответствующих строках |
| `greater_is_better` | `True` для максимизации функции, `False` для минимизации. Направление встроенных строковых критериев фиксировано |
| `min_score`, `top_k` | Строгий нижний порог, по умолчанию 0, и верхнее ограничение числа выбранных колонок **по каждому методу**. У разных критериев разные единицы |
| `min_positive_folds` | Сколько проверочных окон должны показать положительный прирост. Для методов с валидацией по умолчанию 1 |
| `p_value=False` | Единый выключатель расчёта p-value, q-value и интервалов для всех методов. При включении выводится одно предупреждение о времени |
| `confidence_level=0.95`, `n_bootstrap=999` | Номинальный уровень двустороннего интервала и число повторов там, где используется бутстреп. Эти параметры сами не включают расчёт |
| `filter_by_q=False`, `alpha=0.05` | Отдельный фильтр по q-value. Выберите `Config(fdr="bh")` или `Config(fdr="by")`. Порог FDR и уровень интервала независимы |
| `n_permutations=0` | Явный запрос перестановочного теста только для `mi` и `stats`. Сохранён режим версии 0.1, где положительное число перестановок включает p и q даже без `p_value=True`. Для интервалов нужен общий флаг. Начиная с 0.2 фильтр по q всегда включается отдельно |
| `columns="all"`, `selected_only=False` | Вид результата и ограничение вывода выбранными строками |
| `device`, `random_state`, `config` | Устройство, начальное значение генератора и расширенные настройки. Все умолчания приведены в [Config](src/mifsift/data.py) |

`selected` означает прохождение заданных правил. Положительное значение фильтра само по себе не даёт контроля ложных открытий. `reason` объясняет решение. Константы и точные копии защищённых колонок исключаются. Для логарифмической потери Newton и CatBoost проверяется также прирост против бейзлайна, которому разрешили заново подобрать свободный член. Если достаточно этой калибровки, причина отказа — `calibration_only`. Для перемешивания требуется положительный прирост всей пачки.

**Валидация.** Модели и нейросети используют `cv`. При передаче одного разбиения используйте `cv=[(train_idx, valid_idx)]`. В каждом окне нужны все классы. Не допускается пересечение строк или заданных групп между обучением и валидацией. Метрики усредняются по окнам с равным весом. `n_scored` учитывает повторные попадания в проверочные окна. В антифроде задавайте временные границы с учётом задержки разметки. Для итоговой оценки оставляйте ещё один период за пределами всего отбора.

**Фильтры.** Обычная MI и жадные критерии используют весь переданный им набор. Для них передавайте только данные отбора. При большом числе совместных состояний `mi` и `stats` в режиме `auto` предупреждают о переходе к группировке по риску. Без внешнего скора для этого берётся первое разбиение `cv`. Вариант `Config(conditioning="joint")` запрещает автоматическое упрощение. Детали и интерпретация поля `conditioning` приведены в [описании методов](docs/METHODS.md).

**Мультикласс.** Для 2–128 дискретных классов доступны `mi`, `sklearn_mi`, `anova`, `extra_trees`, `chi2`, `g_test`, `entropy`, `pair_mi`, `mrmr`, `jmi`, `cmim`, `unique_mi`, `shapley_mi`, `mine`, `minerva`, `masked_mine`, а также `tree`, `boost`, `permutation` и `loco` с logloss или функцией. Внешние логиты, группировка по риску и метрики редкого события в этой версии бинарные. Регрессия не реализована.

## Категории, пропуски и масштаб

Строки, pandas `category` и булевы признаки распознаются как категориальные. Целочисленные коды категорий указывайте через `categorical=[...]`. Для столбцов типа `object` с числовым содержимым проверяется фактический тип значений. В `recommend` и `quick_select` он фиксируется на первичной выборке отбора. Более поздние значения, которые не приводятся к числу, обрабатываются как пропуски с предупреждением. Числовые `+inf` и `-inf` трактуются как пропуски. Единого преобразования масштаба для всех методов нет.

| Метод | Категории | Числовые значения и пропуски |
|---|---|---|
| `sklearn_mi` и `anova` | Все уровни, включая пропуск. Для ANOVA берётся лучший индикатор категории | Медиана по доступной выборке. Для MI используется оценка по ближайшим соседям |
| `extra_trees` | Индикаторы с объединением редких значений и суммированием важностей по признаку | Медиана по доступной выборке |
| MI, pair_mi, unique_mi, shapley_mi, mRMR, JMI, CMIM, Newton, χ², G и Хеллингер | По умолчанию 63 самых частых значения, общий код для остальных и неизвестных, отдельный код для пропусков | До 16 квантильных интервалов, пропуск в отдельной группе. Для границ используется до 200 000 строк. Параметры `bins`, `bin_sample`, `max_categories` задаются в `Config` |
| Корреляции и `stats` | Для категорий вычисляется корреляционное отношение η по кодам. Для порядковых категорий корреляционный фильтр также использует η | Медиана оцениваемых значений, при полном отсутствии значений — 0. Для Spearman берутся ранги |
| `ks` | Упорядоченные категории и флаги, номинальные пропускаются | Пропуски и бесконечности образуют общий нижний уровень |
| Прямые `raw_*` | Булевы и упорядоченные pandas-категории имеют порядок. Для номинальных категорий возвращается `unordered_category` | Исходный порядок после заполнения медианой. При полностью пустом столбце используется 0 |
| `tree`, `boost`, `permutation` и `loco` | По умолчанию one-hot у дерева и категориальные разбиения у бустинга. В `cat_encoding="auto"` представление выбирается на обучающей части для каждой колонки | Дерево использует обучающую медиану и индикатор при наличии пропусков в обучении. Бустинг обрабатывает NaN сам |
| Обучаемый CatBoost | Строковые значения с префиксом `v:`, отдельный маркер `m:` для пропуска, без ограничения на 63 уровня | NaN передаётся CatBoost, стандартизации нет |
| MINE, MINERVA и `masked_mine` | Обучаемые двумерные представления по ограниченному словарю | Среднее и стандартное отклонение по максимум 100 000 обучающих строк, ограничение от −8 до 8. Пропуск заменяется нулём после стандартизации и сопровождается индикатором |

Перед приведением к float32 у `tree`, `boost`, `permutation` и `loco` столбцы с большим общим смещением, очень малым разбросом или экстремальными величинами линейно масштабируются по границам обучения. Это уменьшает риск потери различий между близкими значениями.

Для внешней модели требуется её исходное представление входов. В готовом CatBoost отсутствующие значения категорий заменяются строкой `__NA__`. Если модель обучалась с другой конвенцией, воспроизведите её заблаговременно. Для замороженных вероятностей задавайте `baseline_kind="probability"`, они ограничиваются диапазоном от `1e-12` до `1 - 1e-12` и переводятся в логиты. Пропуски в таргете, группах и внешних скорах недопустимы.

## Большие таблицы и GPU

Для данных в файлах начните с [потоковой обработки](docs/STREAMING.md) и [настроек источника](docs/SOURCES.md). С помощью `ms.resource_info()` можно посмотреть доступные ресурсы. Пример ниже относится к обычному `select` на готовой таблице.

```python
fast = Config(
    bins=16, max_categories=64, bin_sample=200_000,
    feature_batch_size=8, row_batch_size=131_072,
    extra_metrics=False,
)
r = select(df, "fraud", baseline="base", method=["mi", "newton"],
           device="auto", config=fast, top_k=20)
```

```python
from mifsift import device_info

print(device_info())
print(r[["method", "device", "device_ids", "gpu_count"]].drop_duplicates())
```

- `device="auto"` используется по умолчанию. PyTorch выбирает все видимые CUDA-устройства, затем доступный MPS, затем CPU. CatBoost сам определяет видимые ему CUDA-устройства и работает независимо от установки PyTorch. Если библиотека не установлена, её поле в `device_info()` равно `None`. Явно запрошенные нейросети и CatBoost требуют соответствующих дополнений.
- `device="cuda"` выбирает все видимые устройства. `"cuda:1"` и `"cuda:0,2"` позволяют ограничить их набор. Используются логические номера текущего процесса. Настройки видимости не изменяются. Недоступный CUDA при явном запросе к поддерживающему его методу приводит к ошибке. `"cpu"` принудительно отключает ускорение. `"mps"` использует Apple MPS в поддерживаемых операциях.
- В `device`, `device_ids` и `gpu_count` записан план вычислений метода. Это не измерение фактической загрузки. Ускорение зависит от объёма данных, числа различных значений, времени копирования и размера пакета. Для контроля сравните несколько запусков [бенчмарка](benchmarks/large_mi.py) с разными `--device`.
- При обычном `select` входные данные остаются в RAM. Колонки для дискретных оценок кодируются одним байтом на ячейку. MI обрабатывает пакеты колонок. Жадный проход хранит коды всех кандидатов для повторного использования. Укажите небольшой `top_k`, чтобы ограничить число проходов.

| Этап | Распределение работы |
|---|---|
| Кодирование чисел, гистограммы MI и Newton | На CUDA строки делятся на непересекающиеся части. Устройства обрабатывают блоки параллельно, затем частоты складываются. MPS поддерживает гистограммы, а границы для float64 применяются на CPU |
| `raw_roc_auc`, `raw_ap`, `raw_pr_auc` | CUDA сортирует диапазоны значений в float64 с сохранением совпадений. Каждый диапазон со служебными массивами должен помещаться на устройстве. При сильных перекосах нагрузка может быть неравномерной. На остальных платформах используется NumPy |
| MINE, MINERVA и `masked_mine` | При нескольких CUDA-устройствах мини-батч делится по строкам. Для DV логарифм вычисляется после объединения выходов всех частей, градиенты учитывают весь мини-батч |
| CatBoost | Список устройств передаётся штатному механизму обучения CatBoost. На Apple используется CPU |
| Последовательности | Сортировка событий, выбор позиций внутри окна и расчёт агрегатов выполняются на CPU. Для самого отбора доступны ускорители в зависимости от метода |
| Остальные этапы | Деревья sklearn, обработка категорий, вычисление энтропии по малым таблицам, корреляции, статистические проверки и построение отчёта выполняются на CPU |

- При запросе только log-loss `extra_metrics=False` избавляет от сортировки для ROC и PR. Выбор нескольких метрик Newton переиспользует одни и те же предсказания. Для самого широкого набора начните с `mi` и `newton`. Дорогие модели запускайте на сокращённом списке. Держите отдельную проверку взаимодействий, иначе маргинальный фильтр может потерять оба входа XOR.
- Биннинг, передача данных, размер словарей и сортировки влияют на выигрыш от GPU. В локальных тестах проверены CPU и MPS. Результаты бенчмарка и ограничения переносимости собраны [здесь](docs/VALIDATION.md).

## Установка из исходников

Для установки из корня репозитория или распакованного исходного архива используйте следующие команды.

```bash
python -m pip install .
# Для графиков и автономного HTML
python -m pip install ".[viz]"
# Все дополнения, включая PyTorch, CatBoost и графики
python -m pip install ".[all]"
# Для разработки и запуска тестов
python -m pip install -e ".[all,dev]"
python -m pytest -q
```

Базовые зависимости — NumPy, pandas, SciPy, scikit-learn и threadpoolctl. Дополнения `.[torch]` и `.[catboost]` можно ставить независимо.

## Запуск примеров

```bash
python examples/segments.py
python examples/sequences.py
python examples/report.py
python examples/visual.py
python examples/tournament.py
python examples/conditional.py
python examples/encoders.py
python examples/compare.py --device cpu
python examples/compare.py --model catboost --device cpu
python examples/render_report.py
python examples/antifraud.py
python examples/antifraud.py --catboost --seed 201
python examples/xor.py
python benchmarks/large_mi.py --rows 20000000 --noise 6 --device cpu --repeat 3
```
