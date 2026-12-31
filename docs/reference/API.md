# MIFSift 0.10.11 · Справочник API

<a id="contents"></a>

[Начало работы](#start) · [Потоковая обработка](#streaming) · [Авторизация в S3](#s3) · [Готовые признаки](#select) · [История событий](#select_sequences) · [Сегменты](#segments) · [Каталог методов](#METHODS)

**Начало работы**

[С чего начать](#start)

**Потоковая обработка и S3**

[Ранжирование в потоке](#binned_methods) · [Потоковая обработка](#streaming) · [S3 · подключение и авторизация](#s3) · [resource_info](#resource_info) · [BatchSource](#BatchSource) · [select_stream](#select_stream) · [STREAM_METHODS](#STREAM_METHODS)

**Функции**

[quick_select](#quick_select) · [select](#select) · [recommend](#recommend) · [visualize](#visualize) · [device_info](#device_info) · [gaussian_knockoffs](#gaussian_knockoffs) · [dependence_report](#dependence_report) · [prune_redundancy](#prune_redundancy) · [as_of_split](#as_of_split) · [nearest_positive_tail](#nearest_positive_tail) · [prior_information](#prior_information) · [event_tests](#event_tests) · [information_loss](#information_loss) · [decision_cost](#decision_cost) · [optimize_cutoff](#optimize_cutoff) · [diagnose_drift](#diagnose_drift) · [adaptive_cutoff](#adaptive_cutoff) · [calibrate_cutoff](#calibrate_cutoff) · [low_fpr](#low_fpr) · [audit_cutoff](#audit_cutoff) · [audit_contributions](#audit_contributions) · [transform_cost](#transform_cost)

**Табличные признаки**

[clean_features](#clean_features) · [generate_features](#generate_features) · [FeatureGenerator](#FeatureGenerator) · [FeatureGenerator.fit](#FeatureGenerator.fit) · [FeatureGenerator.fit_transform](#FeatureGenerator.fit_transform) · [FeatureGenerator.transform](#FeatureGenerator.transform) · [FeatureGenerator.transform_batches](#FeatureGenerator.transform_batches) · [FeatureGenerator.get_feature_names_out](#FeatureGenerator.get_feature_names_out) · [FeatureGenerator.get_metadata_routing](#FeatureGenerator.get_metadata_routing) · [FeatureGenerator.get_params](#FeatureGenerator.get_params) · [FeatureGenerator.set_output](#FeatureGenerator.set_output) · [FeatureGenerator.set_params](#FeatureGenerator.set_params)

**Авторежим**

[OperatingPolicy](#OperatingPolicy) · [auto_select](#auto_select) · [AutoSelector](#AutoSelector) · [AutoSelector.fit](#AutoSelector.fit) · [AutoSelector.fit_transform](#AutoSelector.fit_transform) · [AutoSelector.transform](#AutoSelector.transform) · [AutoSelector.transform_batches](#AutoSelector.transform_batches) · [AutoSelector.to_html](#AutoSelector.to_html) · [AutoSelector.set_params](#AutoSelector.set_params) · [AutoSelector.get_params](#AutoSelector.get_params) · [AutoSelector.get_feature_names_out](#AutoSelector.get_feature_names_out) · [AutoSelector.get_metadata_routing](#AutoSelector.get_metadata_routing) · [AutoSelector.set_transform_request](#AutoSelector.set_transform_request) · [AutoSelector.set_output](#AutoSelector.set_output) · [AutoSelector.checkpoint_status](#AutoSelector.checkpoint_status)

**Применение модели**

[allocate_alerts](#allocate_alerts) · [DecayFeatures](#DecayFeatures) · [DecayFeatures.save_checkpoint](#DecayFeatures.save_checkpoint) · [DecayFeatures.load_checkpoint](#DecayFeatures.load_checkpoint) · [DecayFeatures.fit](#DecayFeatures.fit) · [DecayFeatures.fit_batches](#DecayFeatures.fit_batches) · [DecayFeatures.partial_fit](#DecayFeatures.partial_fit) · [DecayFeatures.partial_fit_transform](#DecayFeatures.partial_fit_transform) · [DecayFeatures.fit_transform](#DecayFeatures.fit_transform) · [DecayFeatures.transform](#DecayFeatures.transform) · [DecayFeatures.transform_batches](#DecayFeatures.transform_batches) · [DecayFeatures.get_feature_names_out](#DecayFeatures.get_feature_names_out) · [DecayFeatures.get_params](#DecayFeatures.get_params) · [DecayFeatures.set_params](#DecayFeatures.set_params) · [DecayFeatures.get_metadata_routing](#DecayFeatures.get_metadata_routing) · [DecayFeatures.set_output](#DecayFeatures.set_output) · [ReductionSelector.validate_input](#ReductionSelector.validate_input) · [ReductionSelector.input_schema_](#ReductionSelector.input_schema_) · [ReductionSelector.export_plan](#ReductionSelector.export_plan) · [FeatureGenerator.validate_input](#FeatureGenerator.validate_input) · [FeatureGenerator.input_schema_](#FeatureGenerator.input_schema_) · [FeatureGenerator.export_plan](#FeatureGenerator.export_plan) · [MIFSiftSelector.validate_input](#MIFSiftSelector.validate_input) · [MIFSiftSelector.input_schema_](#MIFSiftSelector.input_schema_) · [MIFSiftSelector.export_plan](#MIFSiftSelector.export_plan) · [RuleSelector.validate_input](#RuleSelector.validate_input) · [RuleSelector.input_schema_](#RuleSelector.input_schema_) · [RuleSelector.export_plan](#RuleSelector.export_plan) · [AutoSelector.validate_input](#AutoSelector.validate_input) · [AutoSelector.input_schema_](#AutoSelector.input_schema_) · [AutoSelector.export_plan](#AutoSelector.export_plan) · [FeaturePlan](#FeaturePlan) · [FeaturePlan.report_](#FeaturePlan.report_) · [FeaturePlan.input_schema_](#FeaturePlan.input_schema_) · [FeaturePlan.required_features_](#FeaturePlan.required_features_) · [FeaturePlan.load](#FeaturePlan.load) · [FeaturePlan.to_json](#FeaturePlan.to_json) · [FeaturePlan.get_feature_names_out](#FeaturePlan.get_feature_names_out) · [FeaturePlan.transform](#FeaturePlan.transform) · [FeaturePlan.transform_batches](#FeaturePlan.transform_batches) · [ReductionSelector](#ReductionSelector) · [reduction_path](#reduction_path) · [ReductionSelector.fit](#ReductionSelector.fit) · [ReductionSelector.fit_transform](#ReductionSelector.fit_transform) · [ReductionSelector.transform](#ReductionSelector.transform) · [ReductionSelector.get_support](#ReductionSelector.get_support) · [ReductionSelector.get_feature_names_out](#ReductionSelector.get_feature_names_out) · [ReductionSelector.get_params](#ReductionSelector.get_params) · [ReductionSelector.set_params](#ReductionSelector.set_params) · [ReductionSelector.get_metadata_routing](#ReductionSelector.get_metadata_routing) · [ReductionSelector.set_fit_request](#ReductionSelector.set_fit_request) · [ReductionSelector.set_output](#ReductionSelector.set_output) · [compare_alerts](#compare_alerts)

**История событий**

[Два формата истории](#sequence_data) · [Окна и агрегаты истории](#sequence_features) · [Сегменты истории по категориям](#segments) · [Совпадение с текущей операцией](#same_as_current) · [Последние события или совпадения](#segment_window) · [Передача информации между рядами](#transfer_entropy) · [Результат отбора по истории](#sequence_report) · [Контроль на будущем периоде](#sequence_validation) · [select_sequences](#select_sequences) · [SequenceSelector](#SequenceSelector) · [SequenceSelector.fit](#SequenceSelector.fit) · [SequenceSelector.fit_transform](#SequenceSelector.fit_transform) · [SequenceSelector.transform](#SequenceSelector.transform) · [SequenceSelector.get_feature_names_out](#SequenceSelector.get_feature_names_out) · [SequenceSelector.get_params](#SequenceSelector.get_params) · [SequenceSelector.set_params](#SequenceSelector.set_params) · [SequenceSelector.set_output](#SequenceSelector.set_output) · [SequenceSelector.get_metadata_routing](#SequenceSelector.get_metadata_routing) · [SequenceSelector.set_fit_request](#SequenceSelector.set_fit_request) · [SequenceSelector.set_transform_request](#SequenceSelector.set_transform_request)

**Поиск новых признаков**

[discover_rules](#discover_rules) · [RuleSelector](#RuleSelector) · [RuleSelector.fit](#RuleSelector.fit) · [RuleSelector.fit_transform](#RuleSelector.fit_transform) · [RuleSelector.transform](#RuleSelector.transform) · [RuleSelector.get_params](#RuleSelector.get_params) · [RuleSelector.set_params](#RuleSelector.set_params) · [RuleSelector.set_fit_request](#RuleSelector.set_fit_request) · [RuleSelector.get_feature_names_out](#RuleSelector.get_feature_names_out) · [RuleSelector.set_output](#RuleSelector.set_output) · [RuleSelector.get_metadata_routing](#RuleSelector.get_metadata_routing) · [RuleSelector.to_sql](#RuleSelector.to_sql) · [discover_sequences](#discover_sequences) · [PatternSelector](#PatternSelector) · [PatternSelector.fit](#PatternSelector.fit) · [PatternSelector.fit_transform](#PatternSelector.fit_transform) · [PatternSelector.transform](#PatternSelector.transform) · [PatternSelector.get_params](#PatternSelector.get_params) · [PatternSelector.set_params](#PatternSelector.set_params) · [PatternSelector.set_fit_request](#PatternSelector.set_fit_request) · [PatternSelector.get_feature_names_out](#PatternSelector.get_feature_names_out) · [PatternSelector.set_output](#PatternSelector.set_output) · [PatternSelector.get_metadata_routing](#PatternSelector.get_metadata_routing) · [PatternSelector.set_transform_request](#PatternSelector.set_transform_request)

**Графы и состояния**

[discover_graphs](#discover_graphs) · [GraphSelector](#GraphSelector) · [GraphSelector.fit](#GraphSelector.fit) · [GraphSelector.fit_transform](#GraphSelector.fit_transform) · [GraphSelector.transform](#GraphSelector.transform) · [GraphSelector.set_fit_request](#GraphSelector.set_fit_request) · [GraphSelector.set_params](#GraphSelector.set_params) · [GraphSelector.get_feature_names_out](#GraphSelector.get_feature_names_out) · [GraphSelector.get_metadata_routing](#GraphSelector.get_metadata_routing) · [GraphSelector.get_params](#GraphSelector.get_params) · [GraphSelector.set_output](#GraphSelector.set_output) · [GraphSelector.set_transform_request](#GraphSelector.set_transform_request) · [discover_states](#discover_states) · [StateSelector](#StateSelector) · [StateSelector.fit](#StateSelector.fit) · [StateSelector.fit_transform](#StateSelector.fit_transform) · [StateSelector.transform](#StateSelector.transform) · [StateSelector.set_fit_request](#StateSelector.set_fit_request) · [StateSelector.set_params](#StateSelector.set_params) · [StateSelector.get_feature_names_out](#StateSelector.get_feature_names_out) · [StateSelector.get_metadata_routing](#StateSelector.get_metadata_routing) · [StateSelector.get_params](#StateSelector.get_params) · [StateSelector.set_output](#StateSelector.set_output) · [StateSelector.set_transform_request](#StateSelector.set_transform_request)

**Каталог методов**

[METHODS](#METHODS)

**Информация и взаимодействия**

[mi](#mi) · [stats](#stats) · [entropy](#entropy) · [sklearn_mi](#sklearn_mi) · [pair_mi](#pair_mi) · [mrmr](#mrmr) · [jmi](#jmi) · [cmim](#cmim) · [unique_mi](#unique_mi) · [shapley_mi](#shapley_mi)

**Распределения и связи**

[pearson](#pearson) · [spearman](#spearman) · [kendall](#kendall) · [chi2](#chi2) · [g_test](#g_test) · [hellinger](#hellinger) · [iv](#iv) · [balanced_js](#balanced_js) · [anova](#anova) · [ks](#ks) · [cvm](#cvm) · [xi](#xi) · [partial_pearson](#partial_pearson) · [partial_spearman](#partial_spearman)

**Метрики прироста**

[roc_auc](#roc_auc) · [ap](#ap) · [pr_auc](#pr_auc) · [precision_at_k](#precision_at_k) · [recall_at_fpr](#recall_at_fpr) · [oof_bins](#oof_bins)

**Прямое ранжирование**

[raw_roc_auc](#raw_roc_auc) · [raw_ap](#raw_ap) · [raw_pr_auc](#raw_pr_auc)

**Деревья и бустинг**

[extra_trees](#extra_trees) · [tree](#tree) · [boost](#boost) · [newton](#newton) · [catboost](#catboost) · [catboost_batch](#catboost_batch) · [permutation](#permutation) · [loco](#loco)

**Нейронные критерии**

[mine](#mine) · [minerva](#minerva) · [masked_mine](#masked_mine)

**Объекты и параметры**

[Config](#Config) · [Recommendation](#Recommendation) · [FeatureReport](#FeatureReport) · [UnconfirmedSelectionWarning](#UnconfirmedSelectionWarning) · [FeatureReport.plot](#FeatureReport.plot) · [FeatureReport.save](#FeatureReport.save) · [FeatureReport.to_html](#FeatureReport.to_html) · [Recommendation.features_to_add](#Recommendation.features_to_add) · [Recommendation.confirmed_features](#Recommendation.confirmed_features) · [Config.temporal](#Config.temporal) · [TemporalFeatures](#TemporalFeatures) · [VectorSpec](#VectorSpec) · [EmbeddingFeatures](#EmbeddingFeatures) · [HistoricalNeighbors](#HistoricalNeighbors)

**scikit-learn**

[MIFSiftSelector](#MIFSiftSelector) · [MIFSiftSelector.fit](#MIFSiftSelector.fit) · [MIFSiftSelector.fit_transform](#MIFSiftSelector.fit_transform) · [MIFSiftSelector.transform](#MIFSiftSelector.transform) · [MIFSiftSelector.get_support](#MIFSiftSelector.get_support) · [MIFSiftSelector.get_feature_names_out](#MIFSiftSelector.get_feature_names_out) · [MIFSiftSelector.inverse_transform](#MIFSiftSelector.inverse_transform) · [MIFSiftSelector.get_params](#MIFSiftSelector.get_params) · [MIFSiftSelector.set_params](#MIFSiftSelector.set_params) · [MIFSiftSelector.set_output](#MIFSiftSelector.set_output) · [MIFSiftSelector.get_metadata_routing](#MIFSiftSelector.get_metadata_routing) · [MIFSiftSelector.set_fit_request](#MIFSiftSelector.set_fit_request)

**Как читать результат**

[report](#report) · [ranking](#ranking) · [overview](#overview) · [search](#search) · [audit](#audit) · [Карточка признака](#profile)

**Руководства**

[Как нормировать MI](#normalization) · [Информация набора и вклад каждого входа](#vector_mi) · [Вклад признаков в широкой таблице](#wide_mi) · [Пользовательские метрики](#custom_metrics) · [Таблица и цель](#data) · [Порядок и разбиения](#time) · [Условный отбор](#baseline) · [Стратегии выбора набора](#strategies) · [Значимость и интервалы](#inference) · [Устройства и ограничения](#compute)

<a id="start"></a>

## Справочник MIFSift

[К оглавлению](#contents)

Очищайте входные столбцы через `clean_features`, создавайте новые через `generate_features` и оценивайте готовые признаки через `select`. Для истории операций используйте `select_sequences`.

**[generate_features](#generate_features)**. Получить формулы и расстояния до более ранних примеров разных классов.

**[prune_redundancy](#prune_redundancy)**. Найти связанные поля и проверить, как их исключение влияет на модель.

**[auto_select](#auto_select)**. Распознать данные, выбрать набор и получить отчёт по одному уровню усилий.

**[AutoSelector](#AutoSelector)**. Обучить отбор внутри Pipeline и применять формулы на новых строках.

**[OperatingPolicy](#OperatingPolicy)**. Сравнить наборы по полноте и расходам на двух блоках подбора.

**[optimize_cutoff](#optimize_cutoff)**. Сопоставить расходы за проверки и ошибки и оценить экономию на новом периоде.

**[diagnose_drift](#diagnose_drift)**. Оценить, хватит ли обновления порога или потребуется проверить модель.

**[streaming](#streaming)**. Оценить колонки на всех строках или применить обученный отбор порциями.

**[s3](#s3)**. Прочитать объект через роль, профиль AWS или клиент boto3 со своим адресом.

**[discover_states](#discover_states)**. Сравнить марковские переходы, состояния и числовые фрагменты.

**[discover_graphs](#discover_graphs)**. Выбрать временные пути и проверить распространение риска.

**[select](#select)**. Получить рейтинг готовых колонок, интервалы и причины отказа.

**[select_sequences](#select_sequences)**. Построить признаки из журнала операций или массивов в ячейках.

**[discover_rules](#discover_rules)**. Найти сочетания условий и проверить, где модель недооценивает риск.

**[discover_sequences](#discover_sequences)**. Найти порядок событий или подобрать обе границы окна.

**[quick_select](#quick_select)**. Получить решение по AP или своей метрике и проверить его статус.

**[segments](#segments)**. Сравнить каналы, валюты и их сочетания в истории клиента.

**[recommend](#recommend)**. Сравнить наборы поверх базы на независимой части данных.

**[SequenceSelector](#SequenceSelector)**. Восстановить выбранные признаки по истории без повторного отбора.

**[MIFSiftSelector](#MIFSiftSelector)**. Повторять отбор внутри каждой обучающей части.

**[visualize](#visualize)**. Создать карточки признаков, HTML или фигуру для ноутбука.

### Установка

Для Python 3.10+ выполните `python -m pip install mifsift`. Для чтения из S3 и Parquet установите `python -m pip install 'mifsift[io]'`, для всех дополнений — `python -m pip install 'mifsift[all]'`.

### Пример

Используется [таблица из примера](#data).

```python
r = ms.quick_select(df, "fraud", return_report=True)
print(r.confirmed_features)
print(r.audit[["decision", "baseline", "score", "gain"]])
```

### См. также

[Таблица и цель](#data) · [clean_features](#clean_features) · [generate_features](#generate_features) · [METHODS](#METHODS) · [Два формата истории](#sequence_data) · [Сегменты истории по категориям](#segments) · [Как нормировать MI](#normalization) · [Информация набора и вклад каждого входа](#vector_mi) · [Вклад признаков в широкой таблице](#wide_mi) · [Пользовательские метрики](#custom_metrics) · [Стратегии выбора набора](#strategies) · [FeaturePlan](#FeaturePlan) · [DecayFeatures](#DecayFeatures) · [allocate_alerts](#allocate_alerts) · [compare_alerts](#compare_alerts) · [Значимость и интервалы](#inference) · [Устройства и ограничения](#compute)

<a id="binned_methods"></a>

## Ранжирование в потоке

[К оглавлению](#contents)

Для чисел и упорядоченных кодов доступны binned_roc_auc, binned_ap, binned_pr_auc, binned_ks, binned_cvm и binned_xi. Достаточно таблиц частот по уровням и классам.

### Точный порядок

Если источник уже хранит упорядоченные коды uint8, задайте discrete=True. Все значения от 0 до 255 считаются наблюдениями. Коды номинальных категорий пометьте в categorical, чтобы избежать произвольного ранжирования.

### Порядок интервалов

Для обычных чисел границы фиксируются по префиксу fit_rows. Все пропуски предшествуют числам. Таблица оценивает порядок полученных групп и может потерять сигнал внутри группы. Сверяйте с raw_ap на подходящей выборке с исходной точностью.

### Условие и направления

ROC-AUC, AP и PR-AUC измеряют прямую маргинальную связь каждый в двух направлениях. KS, CvM и ξ учитывают смешанные страты при наличии conditional. Проверяйте representation и n_scored.

### Пример

```python
import mifsift as ms
import pandas as pd

x = pd.DataFrame({"score": [2, 1, 0, 2, 1, 0], "y": [1, 0, 0, 1, 1, 0]}, dtype="uint8")
stream = lambda: iter([x[:2], x[2:]])
r = ms.select_stream(stream, "y", method=["binned_ap", "binned_cvm"],
                     discrete=True, batch_size=2)
print(r[["method", "representation", "score", "n_scored"]])
assert r.attrs["mifsift"]["passes"] == 1
```

### См. также

[Потоковая обработка](../STREAMING.md) · [Подключение и авторизация в S3](../S3.md) · [Файлы](../SOURCES.md) · [Контрольные точки](../CHECKPOINTS.md)

[Потоковая обработка](#streaming) · [STREAM_METHODS](#STREAM_METHODS) · [raw_ap](#raw_ap) · [ks](#ks) · [xi](#xi)

<a id="streaming"></a>

## Потоковая обработка

[К оглавлению](#contents)

Для рейтинга готовых колонок используйте `select_stream`. Для выбора и генерации признаков обучите `AutoSelector`. Чтобы применять уже выбранные формулы порциями, вызовите `transform_batches`.

### Оценить все строки

Укажите обучающий период с доступными метками. `select_stream` объединяет частоты и моменты по порциям, а затем рассчитывает общие оценки. Сравнивайте `rank` внутри метода. Поле `selected` учитывает порог и `top_k`. Качество модели на следующем периоде проверяется отдельно.

### Разделить чтение и вычисления

В `BatchSource` параметр `batch_size` ограничивает число строк в порции файла. В `select_stream` он ограничивает размер внутренней части. Параметр `fit_rows` задаёт, сколько первых строк можно взять для границ числовых групп, медиан и словарей категорий. Эти строки тоже участвуют в оценке. Для готовых уровней `uint8` задайте `discrete=True`.

### Спланировать повторные проходы

Несколько обычных статистик делят один проход по признакам. Для `mrmr` укажите `top_k` и оставьте `max_passes` не меньше `1 + число условных полей + top_k`. Каждый проход заново открывает источник. Передавайте сам `BatchSource` или функцию без аргументов, которая каждый раз возвращает порции в том же порядке. В `report.attrs['mifsift']` смотрите `n_rows`, `fit_rows` и `passes`.

### Обучить и применить

При `fit` из `BatchSource` столбцы фиксированной ширины NumPy временно хранятся на локальном диске. Строковые, составные и расширенные типы pandas должны помещаться в память. Число записанных байтов доступно в `sample_['staged_bytes']`. Для журнала передавайте события от старых к новым. Применяйте обученную модель ко всему следующему периоду одним вызовом `transform_batches`, чтобы сохранить историю между порциями.

### Продолжить после остановки

В `transform_batches` укажите путь к локальной базе SQLite через `checkpoint`. После прерывания прочитайте `model.checkpoint_status(path)`. Поле `rows` показывает обработанное начало, `completed` — исчерпан ли вход. Передайте той же модели остаток данных, тот же путь и `resume=True`. Контрольная точка обновляется перед выдачей порции. Отдельно проверяйте, что последняя порция записана получателем.

### Повторить пример локально

В примере первые 1 600 строк содержат разметку, последние 400 используются только для применения. Рейтинг и авторежим показаны как два самостоятельных сценария на одном источнике. Подставьте свои пути вместо временных CSV. Для рабочей обработки передавайте каждую выходную порцию модели или сохраняйте её отдельно.

### Пример

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import mifsift as ms
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
amount = rng.lognormal(3, 1, 2_000)
data = pd.DataFrame({
    "amount": amount,
    "channel": rng.choice(["app", "web"], len(amount)),
    "fraud": rng.binomial(1, 0.02 + 0.65 * (amount > 60)),
})

with TemporaryDirectory() as tmp:
    train_path = Path(tmp) / "train.csv"
    future_path = Path(tmp) / "future.csv"
    data.iloc[:1600].to_csv(train_path, index=False)
    data.iloc[1600:].drop(columns="fraud").to_csv(future_path, index=False)
    train = ms.BatchSource(train_path, batch_size=256)
    future = ms.BatchSource(future_path, batch_size=128)

    report = ms.select_stream(
        train, "fraud", method=["mi", "anova"],
        fit_rows=512, batch_size=128, top_k=1, device="cpu",
    )
    print(report[["method", "feature", "rank", "score", "selected"]])
    print(report.attrs["mifsift"])
    assert report.attrs["mifsift"]["n_rows"] == 1_600

    model = ms.AutoSelector(effort="light").fit(train, "fraud")
    print(model.selected_features_, model.sample_["staged_bytes"])
    count = 0
    for part in model.transform_batches(future, batch_size=64):
        count += len(part)
    assert count == 400
```

### См. также

[Потоковая обработка](../STREAMING.md) · [Подключение и авторизация в S3](../S3.md) · [Файлы](../SOURCES.md) · [Контрольные точки](../CHECKPOINTS.md)

[select_stream](#select_stream) · [BatchSource](#BatchSource) · [auto_select](#auto_select) · [AutoSelector.transform_batches](#AutoSelector.transform_batches) · [AutoSelector.checkpoint_status](#AutoSelector.checkpoint_status) · [resource_info](#resource_info) · [S3 · подключение и авторизация](#s3)

<a id="s3"></a>

## S3 · подключение и авторизация

[К оглавлению](#contents)

Установите `python -m pip install 'mifsift[io]'`. Укажите путь к одному объекту вида `s3://bucket/key`. `BatchSource` читает CSV, CSV.gz и Parquet. Подключение происходит при первом чтении. Библиотека не записывает данные в S3.

### Роль среды выполнения

Если процессу уже назначена роль с правами чтения, передайте путь в `ms.BatchSource(uri)`. При чтении MIFSift создаст `boto3.client('s3')`. Клиент использует стандартную цепочку поставщиков учётных данных AWS. Проверьте, что её не переопределяют устаревшие переменные окружения. Храните секреты вне кода и URI.

### Именованный профиль и SSO

Для AWS IAM Identity Center один раз настройте профиль командой `aws configure sso --profile analytics` в AWS CLI v2. Перед работой войдите через `aws sso login --profile analytics`. Подставьте имя своего профиля вместо `analytics`. В Python передайте клиент `boto3.Session(profile_name='analytics').client('s3')` через `client=`. Для стандартного клиента можно установить `AWS_PROFILE` до запуска Python.

### Временные ключи

Чтобы использовать переменные окружения, передайте процессу `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` и `AWS_SESSION_TOKEN` из одного временного сеанса. Для региона бакета используйте `AWS_DEFAULT_REGION`. Ключи, переданные статически, сами не продлеваются. Для длительных многопроходных расчётов удобен профиль с настроенным AssumeRole.

### Свой адрес хранилища

Для S3-совместимого сервиса создайте клиент с `endpoint_url` и регионом, который указывает провайдер. В `BatchSource` передайте клиент и путь `s3://…` раздельно. Для собственного центра сертификации задайте `AWS_CA_BUNDLE`. Для чтения Parquet клиенту нужны диапазонные запросы `Range` с корректным `ContentRange`.

### Права и повторное чтение

Для обычного бакета Amazon S3 проверьте `s3:GetObject` на нужный объект. Клиент вызывает `head_object` и `get_object` без перечисления ключей. При ошибке 403 проверьте также точность пути. Метаданные первого чтения фиксируют ETag, размер и VersionId при наличии. Если объект изменился, возможна ошибка 412 при `IfMatch` или отказ при новом проходе. Для нового снимка создайте новый источник и повторите расчёт целиком.

### Проверить доступ до отбора

Откройте одну порцию через `with closing(iter(train)) as parts:` из `contextlib` и проверьте `next(parts).dtypes`. При `NoCredentialsError` проверьте профиль и окружение. При `ExpiredToken` обновите сеанс. Если отсутствует `ETag`, уточните совместимость хранилища с условным чтением. Для следующего прохода передавайте сам источник `train`.

### Запустить на своём файле

Пример рассчитан на колонки `amount`, `channel` и `fraud`. Определение функции работает без сети. Чтобы прочитать свой объект, замените демонстрационный путь и раскомментируйте один из вызовов.

### Пример

```python
import boto3
import mifsift as ms

def rank_object(uri, *, profile=None, endpoint_url=None, region=None):
    client = None
    if profile or endpoint_url or region:
        session = boto3.Session(profile_name=profile)
        client = session.client("s3", endpoint_url=endpoint_url, region_name=region)
    train = ms.BatchSource(
        uri, client=client, batch_size=65_536,
        columns=["amount", "channel", "fraud"],
    )
    return ms.select_stream(train, "fraud", method=["mi", "anova"])

uri = "s3://example-bucket/data/train.parquet"
# report = rank_object(uri)                         # Роль среды
# report = rank_object(uri, profile="analytics")    # Настроенный профиль
# report = rank_object(uri, profile="storage",
#                      endpoint_url="https://s3.example.org", region="us-east-1")
# print(report[["method", "feature", "rank", "score"]])
```

### См. также

[Потоковая обработка](../STREAMING.md) · [Подключение и авторизация в S3](../S3.md) · [Файлы](../SOURCES.md) · [Контрольные точки](../CHECKPOINTS.md)

[Учётные данные boto3](https://docs.aws.amazon.com/boto3/latest/guide/credentials.html) · [AWS CLI и SSO](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sso.html) · [HeadObject](https://docs.aws.amazon.com/boto3/latest/reference/services/s3/client/head_object.html) · [GetObject](https://docs.aws.amazon.com/boto3/latest/reference/services/s3/client/get_object.html)

[BatchSource](#BatchSource) · [Потоковая обработка](#streaming) · [select_stream](#select_stream) · [AutoSelector.transform_batches](#AutoSelector.transform_batches)

<a id="resource_info"></a>

## resource_info

[К оглавлению](#contents)

**Ресурсы процесса**

Оценивает доступные CPU, память и видимые ускорители PyTorch.

```python
mifsift.resource_info(device='auto')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `device` | `str` | `'auto'` | `auto` выбирает доступное устройство поддерживаемой операции. Явно доступны `cpu`, `cuda`, `cuda:0`, список вида `cuda:0,2` и `mps` для совместимых путей PyTorch. |

### Результат

`dict` — `cpu_count` ограничен доступными ядрами и квотой. `memory_budget_bytes` задаёт ориентир для новых буферов. В `gpu_free_bytes` доступна оценка свободной памяти каждой видимой CUDA-карты, ноль при неудаче.

### Пример

Используется [таблица из примера](#sequence_data).

```python
print(ms.resource_info("cpu"))
```

### См. также

[Потоковая обработка](../STREAMING.md) · [Подключение и авторизация в S3](../S3.md) · [Файлы](../SOURCES.md) · [Контрольные точки](../CHECKPOINTS.md)

[device_info](#device_info) · [auto_select](#auto_select)

<a id="BatchSource"></a>

## BatchSource

[К оглавлению](#contents)

**Локальный файл и S3**

Источник для повторных проходов. Удалённое хранилище используется только для чтения.

[Подключение и авторизация в S3](#s3) · [Потоковая обработка](#streaming)

```python
mifsift.BatchSource(path, *, columns=None, batch_size=131072, client=None,
    format=None, csv_options=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `path` | `str \| Path` | обязательный | Локальный путь либо `s3://bucket/key` для одного объекта. Не передавайте в URI секреты или параметры подписанных ссылок. |
| `columns` | `list[str] \| None` | `None` | Если задаёте список загружаемых полей, включите в него все исходные кандидаты, условные поля и цель при обращении к ней по имени. Для журнала нужны также ключи и время. |
| `batch_size` | `int` | `131072` | Верхняя граница числа строк в отдаваемом блоке. |
| `client` | `object \| None` | `None` | Клиент S3 с методами `head_object` и `get_object`. По умолчанию создаётся `boto3.client('s3')`. Именованный профиль, регион и `endpoint_url` можно задать при создании своего клиента. |
| `format` | `str \| None` | `None` | `csv`, `csv.gz` или `parquet`. По умолчанию формат задаётся расширением. |
| `csv_options` | `dict \| None` | `None` | Настройки чтения CSV через pandas, например `dtype` и `parse_dates`. Для `fit` типы должны быть одинаковыми во всех порциях. Размер, сжатие и поля задаются отдельно. Для Parquet оставьте `None`. |

### Результат

`BatchSource` — Вызов или обход объекта возвращает новый итератор. При первом чтении фиксируются метаданные файла для проверки последующих проходов.

### Зависимости

Для S3 или Parquet установите `mifsift[io]`. При `auto_select` поля фиксированной ширины NumPy временно сохраняются на локальном диске. Строки, вложенные значения и расширенные типы pandas должны поместиться в память.

### Пример

Используется [таблица из примера](#sequence_data).

```python
from tempfile import TemporaryDirectory
from pathlib import Path
with TemporaryDirectory() as tmp:
    path = Path(tmp) / "events.csv"
    events.to_csv(path, index=False)
    source = ms.BatchSource(path, batch_size=512)
    print(sum(len(frame) for frame in source))
```

### См. также

[Потоковая обработка](../STREAMING.md) · [Подключение и авторизация в S3](../S3.md) · [Файлы](../SOURCES.md) · [Контрольные точки](../CHECKPOINTS.md)

[select_stream](#select_stream) · [auto_select](#auto_select) · [AutoSelector.transform_batches](#AutoSelector.transform_batches)

<a id="select_stream"></a>

## select_stream

[К оглавлению](#contents)

**Потоковая статистика**

Объединяет статистики порций, затем вычисляет оценки на всей переданной истории.

[Обработка по частям](#streaming) · [Источник данных](#BatchSource) · [Настройка S3](#s3)

```python
mifsift.select_stream(data, target, *, features=None, conditional=None,
    method='mi', top_k=None, categorical=None, positive_label=None,
    device='auto', config=None, random_state=42, batch_size=131072,
    fit_rows=200000, discrete=False, min_score=0.0, selected_only=False,
    max_passes=10)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `data` | `DataFrame \| ndarray \| callable` | обязательный | Таблица, массив или функция без аргументов, при каждом вызове заново выдающая порции DataFrame в одном порядке. Подходит `BatchSource`. |
| `target` | `str \| int \| array-like` | обязательный | Имя целевого столбца, его позиция в массиве или вектор меток в порядке строк. У Series индекс должен совпадать по порядку с индексами порций. Метки без пропусков, от 2 до 128 классов. Для `pearson` и `hellinger` нужны два класса. |
| `features` | `Sequence[str \| int] \| None` | `None` | Кандидаты без повторов. При `None` берутся поля, кроме целевой колонки и `conditional`. Сами укажите список кандидатов, чтобы исключить служебные поля. |
| `conditional` | `Sequence[str \| int] \| None` | `None` | Уже используемые поля. Для `conditional_mi` обязательны. Методы учитывают совместные группы их кодов, а mRMR оценивает попарную избыточность с каждым из них. |
| `method` | `str \| list[str]` | `'mi'` | Выберите методы из `STREAM_METHODS`. Для жадного отбора mrmr задайте `top_k`. Варианты binned_* работают с порядком кодов или корзин. |
| `top_k` | `int \| None` | `None` | Положительный предел для каждого метода. Для `mrmr` обязателен, для других методов `None` снимает ограничение. |
| `categorical` | `Sequence[Hashable] \| None` | `None` | Дополнительно объявляет номинальные признаки, например целочисленные коды. Строки, pandas category и логические значения распознаются автоматически. |
| `positive_label` | `Hashable \| None` | `None` | Метка события при двух классах. По умолчанию второй класс в порядке кодирования. Указывайте явно, если событие обозначено нулём или строкой. |
| `device` | `str` | `'auto'` | `auto` выбирает доступные CUDA-устройства, при их отсутствии используется CPU. Для ограничения задайте `cpu` или `cuda:0,2`. Фактический план доступен в колонках `device` и `device_ids`. |
| `config` | `Config \| None` | `None` | Общие настройки дискретизации, категорий, вычислений и моделей. `None` создаёт `Config()`. |
| `random_state` | `int` | `42` | Принимается для совместимости. Начальный период определяется порядком строк. |
| `batch_size` | `int` | `131072` | Верхняя граница размера внутренней порции. Размер исходных частей ограничьте в `BatchSource` или в функции чтения. |
| `fit_rows` | `int` | `200000` | Верхняя граница размера начальной калибровочной выборки. По ней фиксируются словари, границы и медианы. Фактический размер зависит от памяти. |
| `discrete` | `bool` | `False` | При True коды uint8 от 0 до 255 задают уровни напрямую. Для непрерывных признаков оставьте False. |
| `min_score` | `float` | `0.0` | Конечный неотрицательный порог. Оценка должна строго его превосходить. У разных метрик разные единицы. |
| `selected_only` | `bool` | `False` | Оставить в выводимой таблице только строки, одобренные отдельными селекторами. В `recommend` это меняет `report`, решение о наборе по-прежнему читается отдельно. |
| `max_passes` | `int` | `10` | Для `mrmr` задайте не менее `1 + len(conditional) + top_k` проходов. При `conditional=None` число условных полей равно нулю. |

### Результат

`DataFrame` — Таблица с рангом и решением на каждый метод. Сводка доступна в `attrs['mifsift']`.

### Временной порядок

Передавайте только события с уже известными на момент поиска метками. Для независимого контроля оставьте следующий период за пределами входа. Потоковый расчёт не проводит модельный аудит или статистические тесты.

### Пример

Используется [таблица из примера](#sequence_data).

```python
report = ms.select_stream(events, "fraud", features=["amount"],
                          method=["mi", "anova"], batch_size=256, fit_rows=1000)
print(report[["feature", "method", "score", "rank"]])
print(report.attrs["mifsift"])
```

### См. также

[Потоковая обработка](../STREAMING.md) · [Подключение и авторизация в S3](../S3.md) · [Файлы](../SOURCES.md) · [Контрольные точки](../CHECKPOINTS.md)

[select](#select) · [BatchSource](#BatchSource) · [Config](#Config) · [STREAM_METHODS](#STREAM_METHODS) · [Ранжирование в потоке](#binned_methods)

<a id="STREAM_METHODS"></a>

## STREAM_METHODS

[К оглавлению](#contents)

**Методы для потока**

Список имён для select_stream. Его состав отличается от каталога обычного select.

```python
STREAM_METHODS
```

### Результат

`tuple[str, ...]` — Имена оценок. Для mrmr нужны повторяемый источник и top_k. Остальным хватает одного чтения.

### Пример

Используется [таблица из примера](#sequence_data).

```python
print(ms.STREAM_METHODS)
table = ms.select_stream(df, "fraud", features=["velocity", "amount"],
                         method=["mi", "iv", "binned_ap", "binned_xi"])
print(table[["method", "feature", "score", "reason"]])
```

### См. также

[Потоковая обработка](../STREAMING.md) · [Подключение и авторизация в S3](../S3.md) · [Файлы](../SOURCES.md) · [Контрольные точки](../CHECKPOINTS.md)

[select_stream](#select_stream) · [Потоковая обработка](#streaming) · [METHODS](#METHODS) · [Ранжирование в потоке](#binned_methods)

<a id="quick_select"></a>

## quick_select

[К оглавлению](#contents)

**Быстрый выбор набора для бинарной цели**

Передайте таблицу и цель в порядке поступления событий. Метод ограничивает объём истории, проверяет несколько предложений и возвращает один список. Для строгого применения включите отказ при слабом результате.

```python
mifsift.quick_select(data, target, features=None, conditional=None, *,
    categorical=None, positive_label=None, baseline=None, baseline_kind='logit',
    top_k=5, metric='ap', metric_data=None, greater_is_better=True,
    strategy='auto', budget=None, classic_max_rows=8192, return_report=False,
    chronological=True, time_windows=3, on_failure='warn', max_rows=200000,
    groups=None, split=None, device='auto', random_state=42, p_value=False,
    n_bootstrap=999, filter_by_q=False, alpha=0.05, confidence_level=0.95,
    discovery=None, context=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `data` | `DataFrame \| array-like` | обязательный | Непустая двумерная таблица с уникальными именами столбцов, массив или объект с `to_pandas()`. Для массива используйте целочисленные позиции от нуля. |
| `target` | `Hashable \| array-like` | обязательный | Имя столбца или одномерный вектор меток без пропусков. Индекс Series должен совпадать с индексом таблицы в том же порядке. |
| `features` | `Sequence[Hashable] \| None` | `None` | Кандидаты без повторов и пересечения с `conditional`. При `None` берутся все допустимые признаки, за исключением цели и служебных колонок, переданных по имени. |
| `conditional` | `Sequence[Hashable] \| None` | `None` | Зафиксированные входы уже используемой модели. Их не добавляют в ответ как новые. Способ учёта зависит от метода. |
| `categorical` | `Sequence[Hashable] \| None` | `None` | Дополнительно объявляет номинальные признаки, например целочисленные коды. Строки, pandas category и логические значения распознаются автоматически. |
| `positive_label` | `Hashable \| None` | `None` | Метка события при двух классах. По умолчанию второй класс в порядке кодирования. Указывайте явно, если событие обозначено нулём или строкой. |
| `baseline` | `array-like \| model \| None` | `None` | Вектор внешних скоров в порядке строк или готовая модель на условных входах. При `None` база формируется внутри метода. Сохранённые прогнозы должны быть получены без доступа к меткам оцениваемых строк. |
| `baseline_kind` | `str` | `'logit'` | Шкала переданного вектора. `logit` означает необработанный логарифм шансов, `probability` — вероятность от 0 до 1 с ограничением краёв перед логитом. |
| `top_k` | `int` | `5` | Положительный верхний предел количества новых колонок в ответе. Отобранных признаков может оказаться меньше, вплоть до нуля. |
| `metric` | `str \| Callable` | `'ap'` | Критерий сравнения предложений и проверки итогового набора. По умолчанию Average Precision. Своя функция принимает бинарные метки, вероятности события и именованные данные из `metric_data`. Допустимы `logloss`, `ap`, `pr_auc`, `roc_auc`, `precision_at_k` и `recall_at_fpr`. |
| `metric_data` | `Mapping[str, str \| int \| array-like] \| None` | `None` | Именованные аргументы функции метрики. Например, `{'amount': 'transaction_sum'}` передаёт значения столбца как `amount=...`. Можно указать имя столбца, целочисленную позицию в NumPy, одномерный вектор или Series с тем же индексом. При `features=None` служебные столбцы исключаются из кандидатов. Чтобы также оценить их как признаки, включите их явно. |
| `greater_is_better` | `bool` | `True` | Направление пользовательских метрик в этом запуске, включая `Config.cat_metric`. `True` означает максимизацию, `False` — минимизацию. Для встроенных имён направление фиксировано. Прирост всегда положителен при улучшении. |
| `strategy` | `str` | `'auto'` | `auto` использует новый бюджетный турнир. `tournament` воспроизводит состав турнира 0.7. `search` включает вариант поиска 0.6. Подробный состав приведён на странице стратегий. |
| `budget` | `int \| None` | `None` | Число первых методов из выбранного пула. В `auto` доступны 1–7, при `None` берутся все семь. В `tournament` доступны 1–6, при `None` берутся пять. В `search` число методов фиксировано. |
| `classic_max_rows` | `int \| None` | `8192` | Лимит строк только для `sklearn_mi` и `extra_trees`. Подвыборка сохраняет классы. `None` отключает ограничение. На остальные селекторы лимит не распространяется. |
| `return_report` | `bool` | `False` | Вернуть `Recommendation` вместе с диагностикой вместо одного списка `features_to_add`. |
| `chronological` | `bool` | `True` | Считать порядок строк временем. Значение `False` предназначено для независимых наблюдений. Для точных границ времени передайте `split`. |
| `time_windows` | `int` | `3` | Запрошенное число внутренних временных окон от 1 до 32. При редких событиях проверяйте фактическое число в диагностике. На обычный поиск не влияет. |
| `on_failure` | `str` | `'warn'` | `warn` допускает предварительный набор с предупреждением при отборе с нуля. `reject` возвращает пустой ответ при неподтверждённом улучшении. При наличии базы используется строгий отказ. |
| `max_rows` | `int \| None` | `200000` | Общий бюджет строк для быстрой проверки, не менее 10. Каждая часть уменьшается отдельно после назначения границ с сохранением представительства классов. `None` использует всю доступную историю. |
| `groups` | `Hashable \| array-like \| None` | `None` | Идентификаторы групп без пропусков. Строки одной группы должны оставаться по одну сторону каждой границы. Для временных и групповых данных задайте совместимые разбиения. |
| `split` | `AsOfSplit \| tuple[array-like, array-like, array-like] \| None` | `None` | Результат as_of_split для временного отбора или три непересекающиеся последовательности позиций либо булевы маски для отбора, настройки и контроля. Можно оставлять зазоры. Во всех трёх частях нужны оба класса. |
| `device` | `str` | `'auto'` | `auto` выбирает доступное устройство поддерживаемой операции. Явно доступны `cpu`, `cuda`, `cuda:0`, список вида `cuda:0,2` и `mps` для совместимых путей PyTorch. |
| `random_state` | `int` | `42` | Начальное состояние генераторов для подвыборок, разбиений и стохастических методов. Один и тот же seed не гарантирует идентичности между устройствами. |
| `p_value` | `bool` | `False` | Вычислить p-value, q-value и интервалы. Печатается уведомление о дополнительных затратах. Эта опция сама по себе не включает отбор по значимости. |
| `n_bootstrap` | `int` | `999` | Не менее двух повторов в имитационных ветках. При больших семействах гипотез проверьте, достаточно ли разрешения порядка `1 / (B + 1)`. |
| `filter_by_q` | `bool` | `False` | Отклонять строки без подходящего q-value. Требует `p_value=True` либо явных перестановок в поддерживаемом MI-режиме. Коррекция выполняется отдельно в каждом методе. |
| `alpha` | `float` | `0.05` | Порог для `passes_fdr` и фильтра по q-value, например `0.05`. Не меняет уровень отдельного интервала. |
| `confidence_level` | `float` | `0.95` | Уровень двустороннего доверительного интервала строго между 0 и 1. Не задаёт порог FDR и не меняет интервал доли событий в профиле. |
| `discovery` | `RuleSelector \| PatternSelector \| StateSelector \| GraphSelector \| list \| None` | `None` | Генератор или список, заранее обученный на отдельном периоде. В сравнение входят его выходы и явно указанные `features`. Служебные поля автоматически не добавляются. Колонки должны иметь разные имена. |
| `context` | `DataFrame \| None` | `None` | Прошлые события до первого момента анализируемой выборки. Для обученных генераторов по журналу. Метки не нужны. |

### Результат

`list | Recommendation` — По умолчанию список имён. При `return_report=True` смотрите `features_to_add`, `confirmed_features` и первую строку `audit`. Пустой список допустим.

### Как принять решение

При отборе с нуля `on_failure='warn'` допускает предварительный набор с предупреждением. Автоматический конвейер может читать только `confirmed_features`. При указанной базе неподтверждённое добавление отклоняется независимо от политики.

### Выборка и контроль

Граница по умолчанию делит историю на 60%, 20% и 20%. Ограничение `max_rows` применяется после разбиения. Для повторного построения графиков сохраняйте исходный порядок всей таблицы.

### Где заканчивается проверка

Быстрая проверка требует положительного прироста выбранной метрики и положительного запаса после вычитания 1,64 блочной стандартной ошибки. По умолчанию используется AP. Это эвристика устойчивости. Для оценки будущего качества оставьте следующий период за пределами отбора.

### Своя функция

Для стоимости ошибок передайте `metric=fn` и `greater_is_better=False`. Связанные со строками величины укажите через `metric_data`. Порядок преобразования значений в выигрыш общий для подбора и контроля.

### Пример

Используется [таблица из примера](#data).

```python
result = ms.quick_select(
    df, "fraud", top_k=3, return_report=True, on_failure="reject"
)
print(result.features_to_add)
print(result.audit[["decision", "baseline", "score", "gain"]])
```

### См. также

[Пользовательские метрики](#custom_metrics) · [recommend](#recommend) · [Recommendation](#Recommendation) · [UnconfirmedSelectionWarning](#UnconfirmedSelectionWarning) · [audit](#audit) · [Порядок и разбиения](#time) · [clean_features](#clean_features) · [generate_features](#generate_features) · [select_sequences](#select_sequences) · [discover_rules](#discover_rules) · [discover_sequences](#discover_sequences)

<a id="select"></a>

## select

[К оглавлению](#contents)

**Оценка и ранжирование признаков**

Каждый селектор оценивает кандидатов в собственной шкале. Передайте несколько методов одним списком, чтобы получить отдельные рейтинги и общий порядок с равными весами семейств.

[Все методы](#METHODS) · [Поля отчёта](#report) · [Перейти к истории событий](#select_sequences)

```python
mifsift.select(data, target, features=None, conditional=None, *, method='mi',
    categorical=None, positive_label=None, baseline=None, baseline_kind='logit',
    cv=3, groups=None, device='auto', top_k=None, min_score=0.0,
    min_positive_folds=1, selected_only=False, metric='logloss',
    metric_data=None, greater_is_better=True, p_value=False, n_bootstrap=999,
    confidence_level=0.95, filter_by_q=False, n_permutations=0, alpha=0.05,
    columns='all', random_state=42, config=None, discovery=None, context=None,
    split=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `data` | `DataFrame \| array-like` | обязательный | Непустая двумерная таблица с уникальными именами столбцов, массив или объект с `to_pandas()`. Для массива используйте целочисленные позиции от нуля. |
| `target` | `Hashable \| array-like` | обязательный | Имя столбца или одномерный вектор меток без пропусков. Индекс Series должен совпадать с индексом таблицы в том же порядке. |
| `features` | `Sequence[Hashable] \| None` | `None` | Кандидаты без повторов и пересечения с `conditional`. При `None` берутся все допустимые признаки, за исключением цели и служебных колонок, переданных по имени. |
| `conditional` | `str \| int \| Sequence[Hashable] \| None` | `None` | Уже используемые признаки, исключённые из кандидатов. В `partial_pearson` и `partial_spearman` по ним строятся линейные прогнозы каждого числового кандидата и бинарной метки. Корреляция измеряется между остатками. В `pearson`, `spearman` и `kendall` используются группы наблюдений. |
| `method` | `str \| Sequence[str]` | `'mi'` | Имя из `METHODS` или непустая последовательность разных методов. Псевдонимы приводятся к основному имени до проверки повторов. |
| `categorical` | `Sequence[Hashable] \| None` | `None` | Дополнительно объявляет номинальные признаки, например целочисленные коды. Строки, pandas category и логические значения распознаются автоматически. |
| `positive_label` | `Hashable \| None` | `None` | Метка события при двух классах. По умолчанию второй класс в порядке кодирования. Указывайте явно, если событие обозначено нулём или строкой. |
| `baseline` | `array-like \| model \| None` | `None` | Вектор внешних скоров в порядке строк или готовая модель на условных входах. При `None` база формируется внутри метода. Сохранённые прогнозы должны быть получены без доступа к меткам оцениваемых строк. |
| `baseline_kind` | `str` | `'logit'` | Шкала переданного вектора. `logit` означает необработанный логарифм шансов, `probability` — вероятность от 0 до 1 с ограничением краёв перед логитом. |
| `cv` | `int \| splitter \| iterable` | `3` | Внутренняя проверка моделей. Число частей, объект с `split` или пары позиций обучения и проверки. В каждом блоке нужны все классы. В `recommend` индексы относительны текущей истории отбора. |
| `groups` | `Hashable \| array-like \| None` | `None` | Идентификаторы групп без пропусков. Строки одной группы должны оставаться по одну сторону каждой границы. Для временных и групповых данных задайте совместимые разбиения. |
| `device` | `str` | `'auto'` | `auto` выбирает доступное устройство поддерживаемой операции. Явно доступны `cpu`, `cuda`, `cuda:0`, список вида `cuda:0,2` и `mps` для совместимых путей PyTorch. |
| `top_k` | `int \| None` | `None` | Положительный лимит отобранных признаков отдельно для каждого метода. `None` снимает этот лимит. Отклонённые кандидаты остаются видны при `selected_only=False`. |
| `min_score` | `float` | `0.0` | Конечный неотрицательный порог. Оценка должна строго его превосходить. У разных метрик разные единицы. |
| `min_positive_folds` | `int` | `1` | Минимум проверочных частей с положительным приростом для методов, которые его измеряют. Ноль отключает порог. |
| `selected_only` | `bool` | `False` | Оставить в выводимой таблице только строки, одобренные отдельными селекторами. В `recommend` это меняет `report`, решение о наборе по-прежнему читается отдельно. |
| `metric` | `str \| Callable` | `'logloss'` | Метрика прироста у `tree`, `boost`, `permutation`, `loco`, `newton`, `catboost` и `catboost_batch`. Можно передать функцию `fn(y_true, y_score, **kwargs)`. Именованные методы, например `ap`, сохраняют свой критерий. Допустимы `logloss`, `ap`, `pr_auc`, `roc_auc`, `precision_at_k` и `recall_at_fpr`. |
| `metric_data` | `Mapping[str, str \| int \| array-like] \| None` | `None` | Именованные аргументы функции метрики. Например, `{'amount': 'transaction_sum'}` передаёт значения столбца как `amount=...`. Можно указать имя столбца, целочисленную позицию в NumPy, одномерный вектор или Series с тем же индексом. При `features=None` служебные столбцы исключаются из кандидатов. Чтобы также оценить их как признаки, включите их явно. |
| `greater_is_better` | `bool` | `True` | Направление пользовательских метрик в этом запуске, включая `Config.cat_metric`. `True` означает максимизацию, `False` — минимизацию. Для встроенных имён направление фиксировано. Прирост всегда положителен при улучшении. |
| `p_value` | `bool` | `False` | Вычислить p-value, q-value и интервалы. Печатается уведомление о дополнительных затратах. Эта опция сама по себе не включает отбор по значимости. |
| `n_bootstrap` | `int` | `999` | Не менее двух повторов в имитационных ветках. При больших семействах гипотез проверьте, достаточно ли разрешения порядка `1 / (B + 1)`. |
| `confidence_level` | `float` | `0.95` | Уровень двустороннего доверительного интервала строго между 0 и 1. Не задаёт порог FDR и не меняет интервал доли событий в профиле. |
| `filter_by_q` | `bool` | `False` | Отклонять строки без подходящего q-value. Требует `p_value=True` либо явных перестановок в поддерживаемом MI-режиме. Коррекция выполняется отдельно в каждом методе. |
| `n_permutations` | `int` | `0` | Дополнительная возможность для `mi` и `stats`. Положительное число задаёт перестановочный тест вместо автоматического. Ноль отключает этот выбор, `p_value` работает независимо. |
| `alpha` | `float` | `0.05` | Порог для `passes_fdr` и фильтра по q-value, например `0.05`. Не меняет уровень отдельного интервала. |
| `columns` | `str \| Sequence[str]` | `'all'` | `all` сохраняет доступные поля, `compact` даёт краткий отчёт. Можно передать непустой список существующих имён без повторов. Для графиков сохраните поля идентификации и ранга. |
| `random_state` | `int` | `42` | Начальное состояние генераторов для подвыборок, разбиений и стохастических методов. Один и тот же seed не гарантирует идентичности между устройствами. |
| `config` | `Config \| None` | `None` | Общие настройки дискретизации, категорий, вычислений и моделей. `None` создаёт `Config()`. |
| `discovery` | `RuleSelector \| PatternSelector \| StateSelector \| GraphSelector \| list \| None` | `None` | Генератор или список, заранее обученный на отдельном периоде. В сравнение входят его выходы и явно указанные `features`. Служебные поля автоматически не добавляются. Колонки должны иметь разные имена. |
| `context` | `DataFrame \| None` | `None` | Прошлые события до первого момента анализируемой выборки. Для обученных генераторов по журналу. Метки не нужны. |
| `split` | `AsOfSplit \| None` | `None` | Ограничивает отбор первым периодом плана, включая внутренний CV. Нужен целый cv. |

### Результат

`pandas.DataFrame` — Одна строка на пару метода и кандидата до фильтрации результата. Сортировка внутри метода идёт по убыванию оценки или по пути последовательного отбора. Сведения о выборке находятся в `attrs['mifsift']`.

### Сначала определите вопрос

Для связи без модели используйте `mi`. Для прямого ранжирования по числу — `raw_ap`. Для изменения AP после обучения поправки — `ap`. Это три разных оценки, даже если на входе одни данные.

### Совместная информация

Для короткого списка входов `unique_mi` измеряет потерю при исключении каждого кандидата, а `shapley_mi` распределяет общий сигнал по порядкам добавления. Смотрите `joint_mi` для всего входного списка. Для сравнения шкал установите `Config(mi_report_all=True)` и сохраните полный отчёт.

### Широкий набор входов

Оцените необходимость каждого признака вместе со всеми другими кандидатами. Метод `loco` переобучает модель после исключения одного входа. Метод `masked_mine` оценивает изменение функционала при скрытии входа у критика, обученного на разных масках. В обоих случаях окончательное решение о составе набора требует отдельной проверки.

### Пользовательская метрика

В модельных методах `metric=fn` меняет критерий сравнения прогнозов. Оценка `score` равна `delta_custom`. Методы связи с целью, прямые показатели ранжирования и именованные метрики сохраняют собственную шкалу.

### Как формируется selected

Применимость, константы и дубли проверяются до порогов. Затем действуют строгая граница `score > min_score`, специальные проверки метода, при необходимости FDR и устойчивость. Лимит `top_k` действует отдельно для каждого метода.

### Сравнение шкал

Не усредняйте исходные баллы разных методов. Используйте `combined_rank` как ориентир или передайте методы в `recommend` для проверки набора на отдельном периоде.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method=["mi", "chi2", "newton"], top_k=2,
    columns="compact",
)
print(table[["method", "feature", "score", "selected", "reason"]])
```

### См. также

[Как нормировать MI](#normalization) · [Информация набора и вклад каждого входа](#vector_mi) · [Вклад признаков в широкой таблице](#wide_mi) · [Пользовательские метрики](#custom_metrics) · [METHODS](#METHODS) · [Config](#Config) · [report](#report) · [ranking](#ranking) · [Значимость и интервалы](#inference) · [recommend](#recommend) · [clean_features](#clean_features) · [generate_features](#generate_features) · [select_sequences](#select_sequences) · [discover_rules](#discover_rules) · [discover_sequences](#discover_sequences)

<a id="recommend"></a>

## recommend

[К оглавлению](#contents)

**Сравнение и контроль набора признаков**

Отбор для бинарной классификации с тремя непересекающимися частями данных. Сначала алгоритм строит предложения, затем выбирает одно по проверочным результатам, после чего оценивает его на контрольной выборке.

```python
mifsift.recommend(data, target, features=None, conditional=None, *, method=None,
    strategy='search', costs=None, resources=None, resource_costs=None,
    max_cost=None, search_budget=64, elimination=False, chronological=None,
    time_windows=3, on_failure='warn', categorical=None, positive_label=None,
    baseline=None, baseline_kind='logit', cv=3, groups=None, device='auto',
    top_k=5, shortlist_size=12, final_metric='ap', metric_data=None,
    greater_is_better=True, final_model='auto', min_gain=0.0, stability=0.0,
    stability_blocks=5, split=None, p_value=False, n_bootstrap=999,
    confidence_level=0.95, filter_by_q=False, alpha=0.05, selected_only=False,
    columns='all', random_state=42, config=None, discovery=None, context=None,
    **screen_options)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `data` | `DataFrame \| array-like` | обязательный | Непустая двумерная таблица с уникальными именами столбцов, массив или объект с `to_pandas()`. Для массива используйте целочисленные позиции от нуля. |
| `target` | `Hashable \| array-like` | обязательный | Имя столбца или одномерный вектор меток без пропусков. Индекс Series должен совпадать с индексом таблицы в том же порядке. |
| `features` | `Sequence[Hashable] \| None` | `None` | Кандидаты без повторов и пересечения с `conditional`. При `None` берутся все допустимые признаки, за исключением цели и служебных колонок, переданных по имени. |
| `conditional` | `Sequence[Hashable] \| None` | `None` | Зафиксированные входы уже используемой модели. Их не добавляют в ответ как новые. Способ учёта зависит от метода. |
| `method` | `str \| Sequence[str] \| None` | `None` | Селекторы для сравнения. При `None` используется собственный набор для каждой стратегии. Для дешёвой проверки можно задать, например, `['mi', 'anova']`. |
| `strategy` | `str` | `'search'` | `search` сравнивает наборы на выделенной части. `tournament` сравнивает методы во времени. `conditional_tournament` также выбирает длину списка и требует существующую базу. `stochastic` и `pareto` учитывают стоимость и лимит проверок. |
| `costs` | `mapping \| None` | `None` | Неотрицательная стоимость каждого кандидата в стратегиях `pareto` и `stochastic`. По умолчанию единица. |
| `resources` | `mapping \| None` | `None` | Имя признака → один или несколько общих ресурсов. Для полей из `conditional` их ресурсы уже оплачены. |
| `resource_costs` | `mapping \| None` | `None` | Неотрицательная стоимость каждого ресурса из `resources`. Для одного набора учитывается один раз. |
| `max_cost` | `float \| None` | `None` | Максимальная дополнительная цена набора. None отключает ограничение. |
| `search_budget` | `int` | `64` | Предел проверок непустых наборов в стохастическом или эволюционном поиске. База, последующее исключение и финальная проверка считаются отдельно. |
| `elimination` | `bool` | `False` | Сокращать число участников полного турнира после промежуточных окон с сохранением лидеров и равенств на границе. Недоступно в `search`. |
| `chronological` | `bool \| None` | `None` | Соблюдать порядок строк. В `recommend` автоматический выбор зависит от настроек времени и групп. Для турнира требуется хронологическое разбиение. |
| `time_windows` | `int` | `3` | Запрошенное число внутренних временных окон от 1 до 32. При редких событиях проверяйте фактическое число в диагностике. На обычный поиск не влияет. |
| `on_failure` | `str` | `'warn'` | `warn` допускает предварительный набор с предупреждением при отборе с нуля. `reject` возвращает пустой ответ при неподтверждённом улучшении. При наличии базы используется строгий отказ. |
| `categorical` | `Sequence[Hashable] \| None` | `None` | Дополнительно объявляет номинальные признаки, например целочисленные коды. Строки, pandas category и логические значения распознаются автоматически. |
| `positive_label` | `Hashable \| None` | `None` | Метка события при двух классах. По умолчанию второй класс в порядке кодирования. Указывайте явно, если событие обозначено нулём или строкой. |
| `baseline` | `array-like \| model \| None` | `None` | Вектор внешних скоров в порядке строк или готовая модель на условных входах. При `None` база формируется внутри метода. Сохранённые прогнозы должны быть получены без доступа к меткам оцениваемых строк. |
| `baseline_kind` | `str` | `'logit'` | Шкала переданного вектора. `logit` означает необработанный логарифм шансов, `probability` — вероятность от 0 до 1 с ограничением краёв перед логитом. |
| `cv` | `int \| splitter \| iterable` | `3` | Внутренняя проверка моделей. Число частей, объект с `split` или пары позиций обучения и проверки. В каждом блоке нужны все классы. В `recommend` индексы относительны текущей истории отбора. |
| `groups` | `Hashable \| array-like \| None` | `None` | Идентификаторы групп без пропусков. Строки одной группы должны оставаться по одну сторону каждой границы. Для временных и групповых данных задайте совместимые разбиения. |
| `device` | `str` | `'auto'` | `auto` выбирает доступное устройство поддерживаемой операции. Явно доступны `cpu`, `cuda`, `cuda:0`, список вида `cuda:0,2` и `mps` для совместимых путей PyTorch. |
| `top_k` | `int` | `5` | Положительный верхний предел количества новых колонок в ответе. Отобранных признаков может оказаться меньше, вплоть до нуля. |
| `shortlist_size` | `int` | `12` | Положительное число кандидатов для углублённого сравнения после первичного рейтинга. Финальный предел задаёт `top_k`. |
| `final_metric` | `str \| Callable` | `'ap'` | Критерий сравнения наборов и отдельного контроля. Передайте имя или функцию на бинарных метках и вероятностях события. Для редких событий обычно подходит Average Precision. Параметр `metric` управляет первичным отбором отдельно. Допустимы `logloss`, `ap`, `pr_auc`, `roc_auc`, `precision_at_k` и `recall_at_fpr`. |
| `metric_data` | `Mapping[str, str \| int \| array-like] \| None` | `None` | Именованные аргументы функции метрики. Например, `{'amount': 'transaction_sum'}` передаёт значения столбца как `amount=...`. Можно указать имя столбца, целочисленную позицию в NumPy, одномерный вектор или Series с тем же индексом. При `features=None` служебные столбцы исключаются из кандидатов. Чтобы также оценить их как признаки, включите их явно. |
| `greater_is_better` | `bool` | `True` | Направление пользовательских метрик в этом запуске, включая `Config.cat_metric`. `True` означает максимизацию, `False` — минимизацию. Для встроенных имён направление фиксировано. Прирост всегда положителен при улучшении. |
| `final_model` | `str` | `'auto'` | `auto` предпочитает доступный CatBoost, иначе используется `boost`. Явный выбор `boost` или `catboost` фиксирует тип проверяющей модели. |
| `min_gain` | `float` | `0.0` | Неотрицательная цена усложнения в единицах итоговой метрики. Используется при выборе и проверке улучшения. При нуле требуется положительный эффект. |
| `stability` | `float` | `0.0` | Неотрицательный множитель стандартной ошибки в консервативной оценке улучшения. Чем он больше, тем выше штраф за неустойчивые результаты. |
| `stability_blocks` | `int` | `5` | Положительное число блоков для оценки разброса при проверке набора. Полезно при ненулевом `stability`. |
| `split` | `AsOfSplit \| tuple[array-like, array-like, array-like] \| None` | `None` | Результат as_of_split для временного отбора или три непересекающиеся последовательности позиций либо булевы маски для отбора, настройки и контроля. Можно оставлять зазоры. Во всех трёх частях нужны оба класса. |
| `p_value` | `bool` | `False` | Вычислить p-value, q-value и интервалы. Печатается уведомление о дополнительных затратах. Эта опция сама по себе не включает отбор по значимости. |
| `n_bootstrap` | `int` | `999` | Не менее двух повторов в имитационных ветках. При больших семействах гипотез проверьте, достаточно ли разрешения порядка `1 / (B + 1)`. |
| `confidence_level` | `float` | `0.95` | Уровень двустороннего доверительного интервала строго между 0 и 1. Не задаёт порог FDR и не меняет интервал доли событий в профиле. |
| `filter_by_q` | `bool` | `False` | Отклонять строки без подходящего q-value. Требует `p_value=True` либо явных перестановок в поддерживаемом MI-режиме. Коррекция выполняется отдельно в каждом методе. |
| `alpha` | `float` | `0.05` | Порог для `passes_fdr` и фильтра по q-value, например `0.05`. Не меняет уровень отдельного интервала. |
| `selected_only` | `bool` | `False` | Оставить в выводимой таблице только строки, одобренные отдельными селекторами. В `recommend` это меняет `report`, решение о наборе по-прежнему читается отдельно. |
| `columns` | `str \| Sequence[str]` | `'all'` | `all` сохраняет доступные поля, `compact` даёт краткий отчёт. Можно передать непустой список существующих имён без повторов. Для графиков сохраните поля идентификации и ранга. |
| `random_state` | `int` | `42` | Начальное состояние генераторов для подвыборок, разбиений и стохастических методов. Один и тот же seed не гарантирует идентичности между устройствами. |
| `config` | `Config \| None` | `None` | Общие настройки дискретизации, категорий, вычислений и моделей. `None` создаёт `Config()`. |
| `discovery` | `RuleSelector \| PatternSelector \| StateSelector \| GraphSelector \| list \| None` | `None` | Генератор или список, заранее обученный на отдельном периоде. В сравнение входят его выходы и явно указанные `features`. Служебные поля автоматически не добавляются. Колонки должны иметь разные имена. |
| `context` | `DataFrame \| None` | `None` | Прошлые события до первого момента анализируемой выборки. Для обученных генераторов по журналу. Метки не нужны. |
| `**screen_options` | `keyword arguments` | `—` | Дополнительные аргументы `select` для первичного отбора, например `min_score`, `min_positive_folds`, `metric` или `n_permutations`. Для модельного скрининга можно передать `metric=fn` независимо от `final_metric`. |

### Результат

`Recommendation` — Результат включает отдельные рейтинги, предложения, историю поиска и единственную строку контрольной оценки. Окончательный список доступен через `features_to_add`.

### Поиск набора

`strategy='search'` рассматривает предложения селекторов и последовательно изменяет короткий список. Сравнение при удалении признака относится к части подбора. Оценка `audit.gain` относится ко всему зафиксированному набору.

### Полный турнир

`strategy='tournament'` повторяет отбор на растущей истории, оценивает метод на следующем временном окне и даёт более поздним окнам больший вес. Победивший алгоритм переобучается до контроля. Состав признаков может измениться.

### Условный турнир

`strategy='conditional_tournament'` требует `conditional` или `baseline`. Сравниваются разные длины начального фрагмента рейтинга. При внешнем скоре в каждом окне ориентиром служит более сильная из исходной и уточнённой баз.

### Контроль без повторного поиска

Набор фиксируется до контроля. Провал этого набора не даёт оснований выбрать на том же контроле следующий. Для сравнения многократных экспериментов выделите ещё один независимый тест.

### Разные цели отбора и контроля

Параметр `metric` передаётся модельным селекторам на первом этапе. Параметр `final_metric` задаёт общую шкалу сравнения предложений и последующего контроля. Например, можно ранжировать по изменению log-loss и сравнивать наборы по средней стоимости ошибок.

### Пример

Используется [таблица из примера](#data).

```python
choice = ms.recommend(
    df, "fraud", features=new, conditional=["amount"],
    strategy="conditional_tournament", top_k=2,
    final_model="boost", chronological=True, on_failure="reject"
)
print(choice.audit[["winner", "decision", "gain"]])
print(choice.confirmed_features)
```

### См. также

[Цена набора и поиск Парето](../COST_SEARCH.md)

[Как нормировать MI](#normalization) · [Информация набора и вклад каждого входа](#vector_mi) · [Вклад признаков в широкой таблице](#wide_mi) · [Пользовательские метрики](#custom_metrics) · [Стратегии выбора набора](#strategies) · [Recommendation](#Recommendation) · [Порядок и разбиения](#time) · [Условный отбор](#baseline) · [audit](#audit) · [search](#search) · [overview](#overview) · [clean_features](#clean_features) · [generate_features](#generate_features) · [select_sequences](#select_sequences) · [discover_rules](#discover_rules) · [discover_sequences](#discover_sequences)

<a id="visualize"></a>

## visualize

[К оглавлению](#contents)

**Подготовка графиков и карточек признаков**

Строит компактные агрегаты из результата отбора. Для общего рейтинга достаточно отчёта. Для карточек передайте также исходную таблицу и цель.

```python
mifsift.visualize(result, data=None, target=None, *, features=None,
    categorical=None, positive_label=None, top_n=12, bins=10, binning='uniform',
    max_categories=10, mask_categories=False, title='Отбор признаков')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `result` | `DataFrame \| Recommendation` | обязательный | Результат `select` или объект рекомендации. Для таблицы нужны ключевые поля. Для полного аудита передайте объект рекомендации целиком. |
| `data` | `DataFrame \| array-like \| None` | `None` | Исходные данные в том же порядке и с той же длиной, что при отборе. Укажите вместе с `target` для карточек или опустите оба аргумента для обзора. |
| `target` | `Hashable \| array-like \| None` | `None` | Исходная бинарная цель для карточек. Укажите вместе с `data`. |
| `features` | `Sequence[Hashable] \| None` | `None` | Явный список разных признаков из рейтинга для показа. По умолчанию берутся лидеры по `top_n`. |
| `categorical` | `Sequence[Hashable] \| None` | `None` | Дополнительно объявляет номинальные признаки, например целочисленные коды. Строки, pandas category и логические значения распознаются автоматически. |
| `positive_label` | `Hashable \| None` | `None` | Метка события при двух классах. По умолчанию второй класс в порядке кодирования. Указывайте явно, если событие обозначено нулём или строкой. |
| `top_n` | `int` | `12` | Положительное ограничение размера обзора при автоматическом выборе признаков для показа. |
| `bins` | `int` | `10` | Положительное число интервалов для числовой карточки. При совпадениях значений фактически может быть меньше. |
| `binning` | `str` | `'uniform'` | `uniform` задаёт одинаковую ширину числовых интервалов, `quantile` приближает одинаковое число строк. Второй вариант удобен при длинном хвосте. |
| `max_categories` | `int` | `10` | Положительное число наиболее частых значений, показываемых отдельно. Остальные объединяются в карточке. |
| `mask_categories` | `bool` | `False` | Заменить значения категорий условными обозначениями. Имена признаков и агрегированные числа остаются видимыми. |
| `title` | `str` | `'Отбор признаков'` | Заголовок визуального отчёта, включая экспорт HTML. |

### Результат

`FeatureReport` — Объект с таблицами и агрегатами. Отрисовка вызывается отдельно. Исходные строки не переносятся в файл HTML.

### Область профилей

Для обычного `select` используется входная таблица. У `Recommendation` берутся сохранённые позиции отбора. В поиске и бюджетном турнире это первый этап, в полном турнире — история до контроля. Условную пользу оценивайте по контролю, а не по высоте столбцов профиля.

### Выбор строк

Передавайте ровно те же строки в исходном порядке. Проверки длины и доли событий не выявляют всех перестановок. Если отчёт создан с пользовательским `columns`, нужны `method`, `feature`, `rank`, `score`, `selected`, `metric`, а для общего рейтинга таблицы — ещё и `combined_rank`, `combined_score`.

### Конфиденциальность

Названия категорий отображаются по умолчанию. Маскирование заменяет их кодами, но оставляет названия колонок, размеры групп и частоты. Проверьте содержимое отчёта перед передачей.

### Пример

Используется [таблица из примера](#data).

```python
r = ms.select(df, "fraud", method=["mi", "raw_ap"])
view = ms.visualize(r, df, "fraud", top_n=4, binning="quantile")
print(view.profiles["amount"].distribution)
```

### См. также

[FeatureReport](#FeatureReport) · [FeatureReport.plot](#FeatureReport.plot) · [FeatureReport.to_html](#FeatureReport.to_html) · [Карточка признака](#profile) · [report](#report)

<a id="device_info"></a>

## device_info

[К оглавлению](#contents)

**Проверка доступных вычислительных устройств**

Показывает планы установленных вычислительных библиотек без обучения модели.

```python
mifsift.device_info(device='auto')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `device` | `str` | `'auto'` | `auto` выбирает доступное устройство поддерживаемой операции. Явно доступны `cpu`, `cuda`, `cuda:0`, список вида `cuda:0,2` и `mps` для совместимых путей PyTorch. |

### Результат

`dict` — Ключи `sklearn`, `torch`, `catboost`. Отсутствующий необязательный пакет даёт `None`. Для доступного пакета указаны `device`, строка `device_ids` и число `gpu_count`.

### План и фактический запуск

Разные этапы могут работать на разных устройствах. Проверьте фактический столбец `device` в отчёте. Недоступное устройство, заданное явно, может вызвать исключение при разрешении плана.

### Пример

Используется [таблица из примера](#data).

```python
plans = ms.device_info()
print(plans["sklearn"], plans["torch"], plans["catboost"])
```

### См. также

[Устройства и ограничения](#compute) · [select](#select) · [Config](#Config)

<a id="gaussian_knockoffs"></a>

## gaussian_knockoffs

[К оглавлению](#contents)

**Гауссовский Model-X Knockoff+**

Отбор числовых полей при известном гауссовском распределении и независимых одинаково распределённых наблюдениях. Цель бинарная. Нулевая гипотеза для каждого поля — условная независимость от цели при фиксированных остальных предикторах.

```python
mifsift.gaussian_knockoffs(data, target, *, mean, covariance, fdr=0.1,
    random_state=42, batch_size=8192)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `data` | `DataFrame \| array-like` | обязательный | Полная числовая матрица без пропусков. Столбец цели исключается, если задан именем. |
| `target` | `str \| array-like` | обязательный | Имя столбца или выровненный бинарный вектор. |
| `mean` | `array-like` | обязательный | Известное среднее в порядке предикторов. Индекс Series должен совпадать с именами. |
| `covariance` | `array-like` | обязательный | Известная симметричная положительно определённая ковариация. Обе оси DataFrame должны совпадать с порядком предикторов. |
| `fdr` | `float` | `0.1` | Целевой уровень ожидаемой доли ложных открытий строго между нулём и единицей. |
| `random_state` | `int \| None` | `42` | Начальное значение генератора для воспроизводимой гауссовской копии. |
| `batch_size` | `int` | `8192` | Верхняя граница числа строк при вычислении проекций. Ограничивается доступной памятью. |

### Результат

`pandas.DataFrame` — Для каждого поля показаны модули проекций `original` и `knockoff`, их разность `statistic`, признак включения `selected` и место `rank`. В `attrs` помещаются порог, FDR и параметр эквикоррелированной конструкции. Бесконечный порог означает отсутствие отбора.

### Предпосылки

Нужны истинные моменты генеральной совокупности и полный заранее заданный набор. Подстановка выборочных оценок, предварительный отбор по меткам или зависимые события нарушают предпосылки. Функция вызывается отдельно от авторежима.

### Вычисления

Используется абсолютная проекция на центрированную цель единичной нормы. Гауссовская копия моделируется сразу в пространстве проекций. Затраты памяти квадратичны по числу столбцов, разложение матрицы требует кубического времени. Слабые маргинальные эффекты могут быть пропущены.

### Пример

Используется [таблица из примера](#data).

```python
features = rng.standard_normal((3000, 40))
labels = (features[:, :15].sum(axis=1) > 2).astype(int)
out = ms.gaussian_knockoffs(features, labels, mean=np.zeros(40),
                             covariance=np.eye(40), fdr=0.1)
print(out.loc[out.selected, ["feature", "statistic"]])
```

### См. также

[auto_select](#auto_select) · [select](#select) · [dependence_report](#dependence_report)

<a id="dependence_report"></a>

## dependence_report

[К оглавлению](#contents)

**Зависимости между признаками**

Передайте только признаки или перечислите их в `features`. Метод сравнивает пары без меток. В `select` одноимённые корреляции оценивают связь с целью.

```python
mifsift.dependence_report(data, features=None, *, conditional=None,
    method='auto', categorical=None, threshold=0.95, vif_threshold=10.0,
    max_rows=32768, random_state=42, config=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `data` | `DataFrame \| array-like` | обязательный | Непустая двумерная таблица с уникальными именами столбцов, массив или объект с `to_pandas()`. Для массива используйте целочисленные позиции от нуля. |
| `features` | `Sequence[Hashable] \| None` | `None` | Кандидаты без повторов и пересечения с `conditional`. При `None` берутся все допустимые признаки, за исключением цели и служебных колонок, переданных по имени. |
| `conditional` | `str \| int \| Sequence[Hashable] \| None` | `None` | Столбцы для поправки в обеих регрессиях частной корреляции. Из самих пар и VIF они исключены. При заданных условиях выберите `auto` или укажите хотя бы один из `partial_pearson` и `partial_spearman`. Остальные меры вычисляются без поправки. |
| `method` | `str \| list[str] \| tuple[str, ...]` | `'auto'` | `auto` объединяет Pearson, Spearman, NMI, V Крамера, η и VIF. В `dependence_report` с заданными условиями добавляет обе частные корреляции. В `prune_redundancy` частные корреляции включаются только явно. Допустимые имена — `pearson`, `spearman`, `partial_pearson`, `partial_spearman`, `kendall`, `nmi`, `cramers_v`, `eta` и `vif`. |
| `categorical` | `Sequence[Hashable] \| None` | `None` | Дополнительно объявляет номинальные признаки, например целочисленные коды. Строки, pandas category и логические значения распознаются автоматически. |
| `threshold` | `float` | `0.95` | Минимум силы парной связи от 0 до 1 включительно. У корреляций сравнивается модуль. |
| `vif_threshold` | `float` | `10.0` | Порог VIF больше единицы. Включает значение на границе. |
| `max_rows` | `int \| None` | `32768` | Предел случайной выборки без возвращения. Порядок строк восстанавливается. `None` сохраняет все наблюдения. При очень редком событии увеличьте лимит. |
| `random_state` | `int` | `42` | Начальное состояние генераторов для подвыборок, разбиений и стохастических методов. Один и тот же seed не гарантирует идентичности между устройствами. |
| `config` | `Config \| None` | `None` | Общие настройки дискретизации, категорий, вычислений и моделей. `None` создаёт `Config()`. |

### Результат

`pandas.DataFrame` — Строка на каждую пару и меру выше порога, включая равенство. `value` сохраняет знак, `strength` означает силу связи. `cluster` объединяет связанные компоненты. `attrs['vif']` и `attrs['high_vif']` содержат многомерные результаты даже при пустой таблице пар.

### Шкалы

Pearson, Spearman и Kendall τ-b применяются к числам. V Крамера с поправкой на смещение сравнивает категории. Для смешанных пар η измеряет предсказуемость числа по категории. NMI использует квантильные интервалы и геометрическое среднее двух энтропий в знаменателе.

### Границы

VIF сравнивает каждый числовой столбец со всеми остальными числовыми полями. Для линейной зависимости он может быть бесконечным. При большом числе столбцов учитывайте квадратичное число пар и размер матрицы VIF. Размер блоков зависит от `Config.pair_memory_mb`.

### Пример

Используется [таблица из примера](#data).

```python
x = df[["amount", "velocity", "channel"]].assign(copy=df.amount)
pairs = ms.dependence_report(x, method=["pearson", "spearman", "vif"])
print(pairs)
print(pairs.attrs["high_vif"])
```

### См. также

[prune_redundancy](#prune_redundancy) · [auto_select](#auto_select) · [select](#select) · [mrmr](#mrmr)

<a id="prune_redundancy"></a>

## prune_redundancy

[К оглавлению](#contents)

**Проверка избыточности с переобучением**

На ранней части найдите связи между полями. Затем на более позднем периоде сравните прогнозы модели с каждым кандидатом на исключение и без него. Поля `conditional` защищены от удаления.

```python
mifsift.prune_redundancy(data, target, features=None, conditional=None, *,
    method='auto', strategy='relevance', categorical=None, positive_label=None,
    threshold=0.95, vif_threshold=10.0, costs=None, time=None,
    validation_fraction=0.25, metric='ap', metric_data=None,
    greater_is_better=True, max_loss=0.0, max_rows=32768, random_state=42,
    selected_only=False, config=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `data` | `DataFrame \| array-like` | обязательный | Непустая двумерная таблица с уникальными именами столбцов, массив или объект с `to_pandas()`. Для массива используйте целочисленные позиции от нуля. |
| `target` | `Hashable \| array-like` | обязательный | Имя столбца или одномерный вектор меток без пропусков. Индекс Series должен совпадать с индексом таблицы в том же порядке. |
| `features` | `Sequence[Hashable] \| None` | `None` | Кандидаты без повторов и пересечения с `conditional`. При `None` берутся все допустимые признаки, за исключением цели и служебных колонок, переданных по имени. |
| `conditional` | `str \| int \| Sequence[Hashable] \| None` | `None` | Защищённые столбцы остаются во всех моделях. В обычной диагностике участвуют в сравнении с кандидатами, для частных корреляций входят в регрессии как контролируемые переменные. |
| `method` | `str \| list[str] \| tuple[str, ...]` | `'auto'` | `auto` объединяет Pearson, Spearman, NMI, V Крамера, η и VIF. В `dependence_report` с заданными условиями добавляет обе частные корреляции. В `prune_redundancy` частные корреляции включаются только явно. Допустимые имена — `pearson`, `spearman`, `partial_pearson`, `partial_spearman`, `kendall`, `nmi`, `cramers_v`, `eta` и `vif`. |
| `strategy` | `str` | `'relevance'` | `relevance` оставляет более информативный по MI вход, `stability` учитывает разброс MI по времени, `model` оценивает потерю метрики модели, `cost` предпочитает дешёвые поля, `cluster` ищет центр группы связей. |
| `categorical` | `Sequence[Hashable] \| None` | `None` | Дополнительно объявляет номинальные признаки, например целочисленные коды. Строки, pandas category и логические значения распознаются автоматически. |
| `positive_label` | `Hashable \| None` | `None` | Метка события при двух классах. По умолчанию второй класс в порядке кодирования. Указывайте явно, если событие обозначено нулём или строкой. |
| `threshold` | `float` | `0.95` | Минимум силы парной связи от 0 до 1 включительно. У корреляций сравнивается модуль. |
| `vif_threshold` | `float` | `10.0` | Порог VIF больше единицы. Включает значение на границе. |
| `costs` | `mapping \| None` | `None` | Для `strategy='cost'` задайте неотрицательную стоимость каждого кандидата. |
| `time` | `str \| int \| None` | `None` | Колонка упорядоченных дат или меток времени ISO. Одновременные события остаются вместе на границе поиска и проверки. По умолчанию используется порядок строк. |
| `validation_fraction` | `float` | `0.25` | Доля поздних строк для сравнения моделей, строго между 0 и 1. Для внешней проверки оставьте следующий период вне вызова. |
| `metric` | `str \| Callable` | `'ap'` | Критерий сравнения до и после исключения. Для нескольких классов доступны макро AP через `ap`, `logloss` и своя функция. Для двух классов можно передать свою функцию или имя. Допустимы `logloss`, `ap`, `pr_auc`, `roc_auc`, `precision_at_k` и `recall_at_fpr`. |
| `metric_data` | `Mapping[str, str \| int \| array-like] \| None` | `None` | Именованные аргументы функции метрики. Например, `{'amount': 'transaction_sum'}` передаёт значения столбца как `amount=...`. Можно указать имя столбца, целочисленную позицию в NumPy, одномерный вектор или Series с тем же индексом. При `features=None` служебные столбцы исключаются из кандидатов. Чтобы также оценить их как признаки, включите их явно. |
| `greater_is_better` | `bool` | `True` | Направление пользовательских метрик в этом запуске, включая `Config.cat_metric`. `True` означает максимизацию, `False` — минимизацию. Для встроенных имён направление фиксировано. Прирост всегда положителен при улучшении. |
| `max_loss` | `float` | `0.0` | Допустимая абсолютная потеря метрики относительно начального набора и предыдущего шага. При нуле ухудшение запрещено. |
| `max_rows` | `int \| None` | `32768` | Предел случайной выборки без возвращения. Порядок строк восстанавливается. `None` сохраняет все наблюдения. При очень редком событии увеличьте лимит. |
| `random_state` | `int` | `42` | Начальное состояние генераторов для подвыборок, разбиений и стохастических методов. Один и тот же seed не гарантирует идентичности между устройствами. |
| `selected_only` | `bool` | `False` | Показать только кандидатов, которые остались после проверки избыточности. |
| `config` | `Config \| None` | `None` | Общие настройки дискретизации, категорий, вычислений и моделей. `None` создаёт `Config()`. |

### Результат

`pandas.DataFrame` — Строка на кандидата. `selected` означает сохранение. `representative` показывает прямого соседа. `before` и `without` дают метрику до и после исключения, положительная `loss` означает ухудшение. `attrs['edges']` содержит найденные связи.

### Защита сигнала

Для числовой пары `contrast` показывает качество при замене кандидата остатком линейной регрессии по представителю. Если остаток улучшает метрику сверх допуска, сохраняются исходные входы. При доле новых значений категориального представителя выше 5% замена отклоняется.

### Интерпретация

`redundant` означает принятое исключение. Один высокий коэффициент не гарантирует удаление. Метрика подбора относится к неглубокому гистограммному бустингу, для проверки качества своей модели отложите ещё один период.

### Пример

Используется [таблица из примера](#data).

```python
data = df.assign(amount_copy=df.amount)
check = ms.prune_redundancy(
    data, "fraud", ["amount_copy", "channel"], conditional=["amount"]
)
print(check[["feature", "selected", "reason", "loss"]])
```

### См. также

[dependence_report](#dependence_report) · [auto_select](#auto_select) · [Пользовательские метрики](#custom_metrics) · [loco](#loco)

<a id="as_of_split"></a>

## as_of_split

[К оглавлению](#contents)

**Единый план проверки по времени**

Разделяет упорядоченные строки примерно в пропорции 60/20/20 или по переданным границам. Одновременные события остаются в одном периоде.

```python
mifsift.as_of_split(data, time, *, label_available_at=None,
    feature_available_at=None, event_id=None, group=None, cutoffs=None,
    audit_end=None, split=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `data` | `DataFrame` | обязательный | Исходные строки, для разбиения по возрастанию момента принятия решения. |
| `time` | `str` | обязательный | Столбец времени. В TemporalFeatures это время события, в других методах момент решения. |
| `label_available_at` | `str \| None` | `None` | Момент фактического получения метки. Пропущенная дата исключает её из обучения. |
| `feature_available_at` | `str \| None` | `None` | Дата готовности всей строки входов. При задержке либо пропущенной дате строка исключается из оценивания. |
| `event_id` | `str \| None` | `None` | Идентификатор события. Временная шкала связывает его версии внутри сущности. Банк соседей требует уникальные опоры. |
| `group` | `str \| None` | `None` | Дополнительная единица изоляции, например клиент. |
| `cutoffs` | `pair \| None` | `None` | Два строго возрастающих начала подбора и аудита. |
| `audit_end` | `datetime \| None` | `None` | Правая невключительная граница зрелости аудита. Без неё доступны все датированные метки. |
| `split` | `tuple \| None` | `None` | Три возрастающих набора позиций или масок. Укажите вместо cutoffs. |

### Результат

`AsOfSplit` — Позиции screen, tune и audit. `report` содержит причины исключения. `history` отражает обращения к внутренним разбиениям. `cv()` возвращает индексы относительно screen.

### Условия применения

Передайте исходный DataFrame в том же порядке и целый cv. Для обучения доступны только метки, поступившие строго до отсечки. Для каждой группы, встреченной позже, отбрасываются её более ранние размеченные строки. Историю событий храните отдельно от набора меток.

### Пример

Используется [таблица из примера](#data).

```python
log = df.assign(at=pd.date_range("2025", periods=n, freq="min"),
                client=np.arange(n) % 12)
log["known"] = log["at"] + pd.Timedelta("3min")
p = ms.as_of_split(log, "at", label_available_at="known")
print(p.report)
print(ms.select(log, "fraud", ["velocity"], split=p, method="tree"))
```

### См. также

[recommend](#recommend) · [quick_select](#quick_select) · [TemporalFeatures](#TemporalFeatures) · [HistoricalNeighbors](#HistoricalNeighbors)

<a id="nearest_positive_tail"></a>

## nearest_positive_tail

[К оглавлению](#contents)

**Хвост до ближайшей положительной опоры**

Вероятность встретить хотя бы одну положительную метку в наблюдаемом замкнутом шаре при фиксированных размерах классов.

```python
mifsift.nearest_positive_tail(n, j, m)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `n` | `int \| vector` | обязательный | Фактические размеры доступных пулов. |
| `j` | `int \| vector` | обязательный | Число опор в каждой страте до общего радиуса первого положительного соседа включительно. |
| `m` | `int \| vector` | обязательный | Число положительных меток в каждом пуле. |

### Результат

`float` — `1 − ∏ C(n−j,m) / C(n,m)`. При полном отсутствии положительных меток возвращается NaN.

### Условия применения

Требуется совместная обменность меток внутри заранее заданных страт при фиксированной геометрии. Без неё значение служит только ранговой диагностикой. Вероятность события для клиента из этой формулы не следует.

### Пример

Используется [таблица из примера](#data).

```python
print(ms.nearest_positive_tail(10, 2, 5))
```

### См. также

[HistoricalNeighbors](#HistoricalNeighbors) · [event_tests](#event_tests)

<a id="prior_information"></a>

## prior_information

[К оглавлению](#contents)

**Информация при заданной доле классов**

Восстанавливает совместное распределение через эмпирические условные распределения и заданное распределение классов.

```python
mifsift.prior_information(data, target, features=None, *, target_prior=None,
    methods=('mi', 'pearson'), normalization='target', bins=None, smoothing=0.0,
    sample_weight=None, n_bootstrap=0, confidence_level=0.95, random_state=42)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `data` | `DataFrame` | обязательный | Исходные строки, для разбиения по возрастанию момента принятия решения. |
| `target` | `str \| array-like` | обязательный | Цель в том же порядке, для проверки событий укажите имя столбца. |
| `features` | `str \| sequence` | `None` | Поля для сравнения или числовые координаты банка. С vector_spec передайте одно имя. |
| `target_prior` | `float \| vector \| dict \| None` | `None` | Целевая вероятность второго класса, вектор в отсортированном порядке или словарь. Наблюдаемые доли сохраняются в отчёте. |
| `methods` | `sequence[str]` | `('mi', 'pearson')` | Поддержаны `mi`, `pearson`, `hellinger` (квадрат расстояния), `tv` и `js`. |
| `normalization` | `str` | `'target'` | Нормировка MI по восстановленным энтропиям. Допустимы target, feature, geometric, arithmetic, min, max и none. |
| `bins` | `int \| mapping \| None` | `None` | Для числа задаёт взвешенные квантили, словарь задаёт границы по полям. Без параметра используются наблюдаемые уровни. |
| `smoothing` | `float` | `0.0` | Неотрицательная масса на каждую ячейку наблюдаемой сетки перед нормировкой по классам. |
| `sample_weight` | `vector \| None` | `None` | Неотрицательные веса исходных объектов. Каждому классу нужна положительная суммарная масса. |
| `n_bootstrap` | `int` | `0` | Число независимых повторных выборок внутри классов. Ноль отключает интервалы. |
| `confidence_level` | `float` | `0.95` | Номинальный уровень интервала или односторонней границы, строго между 0 и 1. |
| `random_state` | `int` | `42` | Начальное состояние локального генератора. |

### Результат

`pandas.DataFrame` — Одна строка на метод и поле. Сравнивайте score внутри method. Доступны размер классов, наблюдаемые и заданные доли, границы корзин, MI в натах, обе энтропии и интервалы.

### Условия применения

Поправка предполагает стабильное распределение признака внутри класса. Для непрерывных полей задайте корзины. Процентильный bootstrap условен на выбранных границах и целевых долях. Требуются независимые выборки внутри классов.

### Пример

Используется [таблица из примера](#data).

```python
r = ms.prior_information(df, "fraud", ["velocity","channel"],
    target_prior=.01, methods=["mi","pearson","hellinger"], n_bootstrap=40)
print(r[["feature","method","score","raw_prevalence","target_prevalence"]])
```

### См. также

[Как нормировать MI](#normalization) · [low_fpr](#low_fpr) · [event_tests](#event_tests)

<a id="event_tests"></a>

## event_tests

[К оглавлению](#contents)

**Проверки на уровне событий**

Единая семья гипотез независимости каждого фиксированного дискретизированного поля и бинарной метки внутри страт. Проверяются все пары метод × поле.

```python
mifsift.event_tests(data, target, features, *, event_id=None, strata=None,
    event_order=None, methods=('mi', 'pearson'), bins=8, n_permutations=999,
    adjustment='by', exchangeable=False, alpha=0.05, random_state=42)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `data` | `DataFrame` | обязательный | Исходные строки, для разбиения по возрастанию момента принятия решения. |
| `target` | `str \| array-like` | обязательный | Цель в том же порядке, для проверки событий укажите имя столбца. |
| `features` | `str \| sequence` | обязательный | Поля для сравнения или числовые координаты банка. С vector_spec передайте одно имя. |
| `event_id` | `str \| None` | `None` | Идентификатор события. Временная шкала связывает его версии внутри сущности. Банк соседей требует уникальные опоры. |
| `strata` | `str \| None` | `None` | Заранее определённая страта обменности. Для event_tests допустим список имён. |
| `event_order` | `str \| None` | `None` | Заранее выбранный порядок состояний внутри события без совпадений. Берётся первое состояние. |
| `methods` | `sequence[str]` | `('mi', 'pearson')` | Статистики `mi` и `pearson` для одной гипотезы независимости. |
| `bins` | `int` | `8` | Максимальное число квантильных корзин числовых полей. Пропуски получают отдельный код. |
| `n_permutations` | `int` | `999` | Бюджет. Когда число разметок умещается в него, выполняется полный перебор. |
| `adjustment` | `str \| None` | `'by'` | `by` для FDR, `bonferroni` для вероятности хотя бы одной ошибки, None отключает поправку. |
| `exchangeable` | `bool` | `False` | Явное утверждение об обменности меток при заданном плане. По умолчанию хвост только диагностический. |
| `alpha` | `float` | `0.05` | Уровень решения по скорректированным значениям. |
| `random_state` | `int` | `42` | Начальное состояние локального генератора. |

### Результат

`pandas.DataFrame` — `tail` содержит точный хвост либо оценку с поправкой +1. `p_value` открывается при exchangeable=True, `adjusted_p` и `reject` дополнительно требуют поправку.

### Условия применения

Заранее фиксируйте семейство и представление события. Требуется обменность меток при допустимых перестановках. Коррекция BY охватывает строки отчёта. После выбора метода нельзя автоматически перенести FDR на подмножество или на проверки вклада модели.

### Пример

Используется [таблица из примера](#data).

```python
events = pd.DataFrame({"id": range(6), "x": [0,0,0,1,1,1]})
events["y"] = events.x
rows = events.loc[events.index.repeat(2)]
print(ms.event_tests(rows, "y", ["x"], event_id="id", exchangeable=True))
```

### См. также

[prior_information](#prior_information) · [gaussian_knockoffs](#gaussian_knockoffs)

<a id="information_loss"></a>

## information_loss

[К оглавлению](#contents)

**Нижняя граница потери информации**

Сопоставляет независимые объекты с одинаковыми оставляемыми координатами, используя прогноз одной замороженной полной модели.

```python
mifsift.information_loss(y, score, retained=None, *, population_weights=None,
    prior=None, continuous=False, lipschitz=None, confidence_level=0.95,
    independent_audit=False, random_state=42, bound='log')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `y` | `vector` | обязательный | Наблюдаемые независимые единицы аудита с метками 0 и 1. Зависимые строки допустимы для описательной диагностики. |
| `score` | `vector` | обязательный | Замороженные конечные скоры. Для потери информации обязательны значения от 0 до 1. |
| `retained` | `vector \| matrix \| None` | `None` | Полный набор оставленных координат Z. None оставляет одну общую страту. |
| `population_weights` | `dict \| None` | `None` | Известные извне вероятности всех страт, в сумме 1. Для нескольких координат ключи являются кортежами. |
| `prior` | `float \| None` | `None` | Известная из дизайна доля положительного класса в популяции для нормировки Pearson. |
| `continuous` | `bool` | `False` | Разрешить пары соседних в лексикографическом порядке числовых векторов Z с явным штрафом. |
| `lipschitz` | `float \| None` | `None` | Внешне обоснованная верхняя граница константы Липшица E[Y\|Z] в евклидовой норме. |
| `confidence_level` | `float` | `0.95` | Номинальный уровень интервала или односторонней границы, строго между 0 и 1. |
| `independent_audit` | `bool` | `False` | Подтвердите независимую проверку замороженного правила и корректную схему выборки для расчёта границы. |
| `random_state` | `int` | `42` | Начальное состояние локального генератора. |
| `bound` | `str` | `'log'` | Заранее выберите `'log'` для границы по логарифмам произведения или `'hoeffding'` для границы 0.10.7. Выбор лучшей оценки на аудите без поправки нарушает обоснование покрытия. |

### Результат

`pandas.DataFrame` — `observed` — сумма взвешенных парных вкладов. `brier_lower` и `pearson_lower` — односторонние границы при выполненных предпосылках. Покрытие сопоставлений отражают `matched_mass` и `unmatched`.

### Условия применения

Нужны бинарная цель, заранее зафиксированный прогноз на полном наборе и независимый аудит. Для непрерывных координат обязательно внешнее обоснование константы Липшица риска. Слабый прогноз или редкие совпадения могут дать нулевую нижнюю границу при существенной потере.

### Пример

Используется [таблица из примера](#data).

```python
y = np.array([0, 0, 1, 0, 1])
p = np.array([.1, .2, .8, .8, .9])
print(ms.information_loss(y, p, retained=[0,0,0,1,1]))
```

### См. также

[audit_contributions](#audit_contributions) · [event_tests](#event_tests)

<a id="decision_cost"></a>

## decision_cost

[К оглавлению](#contents)

**Расходы при фиксированном пороге**

Оценивает готовое правило на размеченных данных. Каждое срабатывание оплачивается по цене проверки. При ложной тревоге добавляется цена ошибки, при пропуске оплачивается соответствующая потеря.

```python
mifsift.decision_cost(y, score, threshold, *, fp_cost=0.0, fn_cost=1.0,
    review_cost=0.0, sample_weight=None, feature_cost=0.0)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `y` | `vector` | обязательный | Метки 0 и 1 по одной на наблюдение. Положительный класс обозначен единицей. |
| `score` | `vector` | обязательный | Конечные скоры в порядке меток. Более высокий скор означает больший риск. |
| `threshold` | `float` | обязательный | Замороженный порог. Срабатывание при score ≥ threshold. |
| `fp_cost` | `float \| vector` | `0.0` | Дополнительная цена ложной тревоги. Одно неотрицательное конечное число или вектор по строкам. |
| `fn_cost` | `float \| vector` | `1.0` | Потеря при пропуске положительного события. Одно неотрицательное конечное число или вектор по строкам. |
| `review_cost` | `float \| vector` | `0.0` | Цена каждой проверки, включая верную. Одно неотрицательное конечное число или вектор по строкам. |
| `sample_weight` | `vector \| None` | `None` | Неотрицательные конечные веса с положительной суммой применяются и к расходам, и к частотам ошибок. При None все веса равны единице. У всех Series должны совпадать индексы. |
| `feature_cost` | `float` | `0.0` | Цена расчёта признаков для каждой строки, даже когда срабатывания нет. Суммарная стоимость равна цене, умноженной на сумму весов. При постоянном составе колонок эта цена одинакова для всех порогов. |

### Результат

`pandas.DataFrame` — Одна строка с порогом, числом наблюдений `rows`, взвешенными `tp`, `fp`, `tn`, `fn`, частотами `fpr` и `recall`. `monetary_recall` показывает долю потерь, покрытую обнаруженными событиями. `total_cost` и `mean_cost` дают сумму и расходы на единицу веса. `savings` равна `cost_if_silent - total_cost`.

### Условия применения

Зафиксируйте порог до аудита. Сравнение идёт с режимом без проверок. Отрицательная экономия означает перерасход. При отсутствии положительного веса хотя бы у одного класса `status='insufficient'`, доступные расходы сохраняются. У метрик с нулевым знаменателем значение NaN. Все цены задавайте в одной валюте или единице потерь.

### Пример

```python
import mifsift as ms

future = ms.decision_cost([1, 0, 1, 0], [.97, .96, .93, .60], .95,
    fn_cost=[10, 0, 100, 0], fp_cost=15, review_cost=2)
print(future[["recall", "monetary_recall", "total_cost", "savings"]])
assert future.savings.iat[0] == -9
```

### См. также

[Стоимость ошибок и выбор порога](../COSTS.md)

[optimize_cutoff](#optimize_cutoff) · [audit_cutoff](#audit_cutoff) · [diagnose_drift](#diagnose_drift) · [OperatingPolicy](#OperatingPolicy)

<a id="optimize_cutoff"></a>

## optimize_cutoff

[К оглавлению](#contents)

**Подбор порога с ограничениями на FPR и полноту**

На калибровочном периоде перебирает все уникальные скоры и `+inf` для полного отключения проверок. Правило `score >= threshold` сохраняет равные скоры одной группой.

```python
mifsift.optimize_cutoff(y, score, *, max_fpr=1.0, min_recall=0.0,
    objective='recall', fp_cost=0.0, fn_cost=1.0, review_cost=0.0,
    sample_weight=None, max_alerts=None, max_alert_rate=None,
    min_monetary_recall=0.0, feature_cost=0.0)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `y` | `vector` | обязательный | Метки 0 и 1 по одной на наблюдение. Положительный класс обозначен единицей. |
| `score` | `vector` | обязательный | Конечные скоры в порядке меток. Более высокий скор означает больший риск. |
| `max_fpr` | `float` | `1.0` | Наибольшая допустимая доля ложных срабатываний среди отрицательных объектов, от 0 до 1 включительно. |
| `min_recall` | `float` | `0.0` | Минимальная доля обнаруженных положительных событий, от 0 до 1 включительно. |
| `objective` | `str` | `'recall'` | `'recall'` максимизирует полноту, затем минимизирует расходы. `'monetary_recall'` отдаёт приоритет доле обнаруженной суммы, затем полноте и экономии. `'cost'` минимизирует расходы, затем максимизирует полноту. При дальнейшем равенстве предпочтительны меньший FPR и более высокий порог. |
| `fp_cost` | `float \| vector` | `0.0` | Дополнительная цена ложной тревоги. Одно неотрицательное конечное число или вектор по строкам. |
| `fn_cost` | `float \| vector` | `1.0` | Потеря при пропуске положительного события. Одно неотрицательное конечное число или вектор по строкам. |
| `review_cost` | `float \| vector` | `0.0` | Цена каждой проверки, включая верную. Одно неотрицательное конечное число или вектор по строкам. |
| `sample_weight` | `vector \| None` | `None` | Неотрицательные конечные веса с положительной суммой применяются и к расходам, и к частотам ошибок. При None все веса равны единице. У всех Series должны совпадать индексы. |
| `max_alerts` | `int \| None` | `None` | Целый лимит числа срабатываний. Считаются строки, включая строки с нулевым весом. |
| `max_alert_rate` | `float \| None` | `None` | Предельная доля срабатываний от 0 до 1. При заданных весах ограничивает долю веса. |
| `min_monetary_recall` | `float` | `0.0` | Минимальная доля обнаруженной суммы fn_cost среди положительных объектов с учётом весов, от 0 до 1. |
| `feature_cost` | `float` | `0.0` | Цена расчёта признаков для каждой строки, даже когда срабатывания нет. Суммарная стоимость равна цене, умноженной на сумму весов. При постоянном составе колонок эта цена одинакова для всех порогов. |

### Результат

`pandas.DataFrame` — Поля `decision_cost` и флаг `feasible`. При `status='ok'` ограничения соблюдены на калибровке. При `'infeasible'` возвращается диагностический порог с наибольшей доступной полнотой под верхними лимитами. При `'insufficient'` нет класса с положительным весом либо требуемая денежная полнота не определена. Порог тогда равен NaN.

### Условия применения

Оценки на подборе зависят от просмотренных данных. Проверьте `feasible` и затем оцените решение на независимом периоде через `decision_cost`. В примере максимум полноты даёт порог 0.60, минимум расходов достигается при 0.95. Ограничения на будущих данных могут нарушаться.

### Пример

```python
import mifsift as ms

prices = dict(fn_cost=[100, 0, 5, 5, 0, 0, 0], review_cost=2, fp_cost=15)
for goal in ("recall", "cost"):
    result = ms.optimize_cutoff([1, 0, 1, 1, 0, 0, 0],
        [.95, .80, .80, .60, .50, .40, .30],
        max_fpr=.25, min_recall=1/3, objective=goal, **prices)
    print(goal, result[["feasible", "threshold", "recall", "total_cost"]])
```

### См. также

[Стоимость ошибок и выбор порога](../COSTS.md)

[decision_cost](#decision_cost) · [OperatingPolicy](#OperatingPolicy) · [calibrate_cutoff](#calibrate_cutoff) · [diagnose_drift](#diagnose_drift) · [allocate_alerts](#allocate_alerts)

<a id="diagnose_drift"></a>

## diagnose_drift

[К оглавлению](#contents)

**Диагностика нарушения лимита FPR или цели полноты**

Сопоставляет фиксированный порог, обновление по доступным отрицательным исходам и наилучшую достижимую полноту при заданном FPR. Для каждого блока учитываются только исходы, известные строго до его конца.

```python
mifsift.diagnose_drift(y, score, threshold, *, max_fpr, min_recall, time,
    available_at, cutoffs, audit_at, window=10000, min_negatives=1,
    confidence_level=0.95, min_audit_negatives=100, min_positives=20,
    min_coverage=0.9, patience=2)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `y` | `vector` | обязательный | Метки 0 и 1 для строк с известным исходом. Метка 0 означает отрицательный пример. |
| `score` | `vector` | обязательный | Конечные скоры одной замороженной модели на тех же строках. Больший скор означает больший риск. |
| `threshold` | `float` | обязательный | Замороженный порог. Срабатывание при score ≥ threshold. |
| `max_fpr` | `float` | обязательный | Наибольшая допустимая доля ложных срабатываний среди отрицательных объектов, от 0 до 1 включительно. |
| `min_recall` | `float` | обязательный | Минимальная доля обнаруженных положительных событий, от 0 до 1 включительно. |
| `time` | `vector` | обязательный | Время события каждой строки, включая исходную калибровку. |
| `available_at` | `vector` | обязательный | Время получения каждой метки. Для обновления нужны исходы, известные строго до начала блока, для оценки строго до конца. NaT исключает исход. Указывайте даты в едином режиме часовых поясов. |
| `cutoffs` | `sequence[datetime]` | обязательный | Непустое строго возрастающее расписание. Решение действует с текущей даты включительно до следующей исключительно. |
| `audit_at` | `datetime` | обязательный | Обязательная правая невключительная граница последнего блока, строго позже его начала. Для предыдущих блоков используются следующие отсечки. |
| `window` | `int \| str \| pandas.Timedelta \| None` | `10000` | Последние N зрелых отрицательных примеров по времени события со всеми совпадениями на границе, длительность до отсечки либо вся история при None. |
| `min_negatives` | `int` | `1` | Положительный минимум размера калибровки. При заданной надёжности действует также статистический минимум. |
| `confidence_level` | `float \| None` | `0.95` | Надёжность одной калибровки от 0 до 1 без границ. При None используется эмпирическое правило. |
| `min_audit_negatives` | `int` | `100` | Минимум зрелых отрицательных исходов в блоке для вывода, от 1. |
| `min_positives` | `int` | `20` | Минимум зрелых положительных исходов в блоке для вывода, от 1. |
| `min_coverage` | `float` | `0.9` | Минимальная доля известных к концу блока исходов среди всех его событий, от 0 до 1. |
| `patience` | `int` | `2` | Сколько блоков подряд с одним типом нарушения нужно для рекомендации, от 1. |

### Результат

`pandas.DataFrame` — Строка на блок `[cutoff, decision_at)`. Сравните `fixed_fpr` и `fixed_recall` с `adaptive_fpr` и `adaptive_recall`. `coverage` показывает долю известных меток, `excluded` считает остальные. `best_recall` рассчитана с использованием исходов самого блока. `signal` описывает нарушение, `streak` и `adaptive_successes` считают серии, `action` предлагает следующий шаг.

### Условия применения

При нехватке зрелых исходов `insufficient` сбрасывает серии. Если обе цели соблюдены, действие `keep`. До повторения нарушения действует `watch`. Когда цели достижимы, `review_threshold` предлагает проверить порог, а `recalibrate` указывает на серию успехов скользящего правила. При устойчивом дефиците достижимой полноты `review_model` предлагает проверить данные, цели и модель. Сигналы эвристические. Функция оставляет порог и модель без изменений.

### Пример

```python
import numpy as np
import pandas as pd
import mifsift as ms

days = pd.date_range("2026-01-01", periods=8, freq="D", tz="UTC")
at = days[:-1].repeat(1100)
labels = np.tile(np.repeat([0, 1], [1000, 100]), 7)
scores = labels.astype(float) + 2.0 * (at >= days[2])
scores[at >= days[5]] = 2.0
report = ms.diagnose_drift(labels, scores, .5,
    time=at, available_at=at + pd.Timedelta("6h"),
    cutoffs=days[1:-1], audit_at=days[-1], window="1D",
    max_fpr=.01, min_recall=.75, patience=2)
print(report[["decision_at", "coverage", "best_recall", "action"]])
assert report.action.iloc[-1] == 'review_model'
```

### См. также

[Диагностика дрейфа](../MONITOR.md) · [Обновление порога](../ADAPTIVE.md)

[adaptive_cutoff](#adaptive_cutoff) · [low_fpr](#low_fpr) · [audit_cutoff](#audit_cutoff) · [decision_cost](#decision_cost)

<a id="adaptive_cutoff"></a>

## adaptive_cutoff

[К оглавлению](#contents)

**Обновление порога по расписанию**

Рассчитывает пороги одной замороженной модели по отрицательным примерам, доступным до каждого момента принятия решения.

```python
mifsift.adaptive_cutoff(y, score, limit, *, time, available_at, cutoffs,
    window=10000, min_negatives=1, confidence_level=0.95, on_insufficient='skip',
    initial_threshold=None, audit_at=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `y` | `vector` | обязательный | Метки 0 и 1 для строк с известным исходом. Метка 0 означает отрицательный пример. |
| `score` | `vector` | обязательный | Конечные скоры одной замороженной модели на тех же строках. Больший скор означает больший риск. |
| `limit` | `float` | обязательный | Допустимая доля ложных тревог среди отрицательных объектов, от 0 до 1. |
| `time` | `vector` | обязательный | Время события каждой строки, включая исходную калибровку. |
| `available_at` | `vector` | обязательный | Время появления метки. Обе даты должны быть строго раньше обновления. Неизвестные даты меток исключаются. |
| `cutoffs` | `sequence[datetime]` | обязательный | Непустое строго возрастающее расписание. Решение действует с текущей даты включительно до следующей исключительно. |
| `window` | `int \| str \| pandas.Timedelta \| None` | `10000` | Последние N зрелых отрицательных примеров по времени события со всеми совпадениями на границе, длительность до отсечки либо вся история при None. |
| `min_negatives` | `int` | `1` | Положительный минимум размера калибровки. При заданной надёжности действует также статистический минимум. |
| `confidence_level` | `float \| None` | `0.95` | Надёжность одной калибровки от 0 до 1 без границ. При None используется эмпирическое правило. |
| `on_insufficient` | `str` | `'skip'` | При нехватке данных 'skip' оставит порог пустым, 'hold' сохранит последний доступный порог. |
| `initial_threshold` | `float \| None` | `None` | Исходный замороженный порог для 'hold' до первой успешной калибровки. |
| `audit_at` | `datetime \| None` | `None` | Конец последнего блока и момент проверки доступности меток аудита. Должен быть позже последней отсечки. При None возвращается только история порогов. |

### Результат

`pandas.DataFrame` — Строка на отсечку. `status` и `threshold` задают возможность применения и значение порога. `calibration_negatives`, `minimum_negatives` и `updated_at` описывают опору. При `audit_at` добавляются объём аудита, исключённые строки, числа срабатываний, FPR, полнота и флаг превышения лимита.

### Условия применения

План обновлений фиксируется заранее. Для одной отсечки передайте `cutoffs=[now]`. Соблюдение лимита по вероятности относится к отдельной калибровке при независимости и стабильности распределения отрицательных скоров. Временной дрейф, зависимость меток и многократное применение могут нарушить гарантию. Сравнивайте FPR и полноту вместе.

### Пример

Используется [таблица из примера](#data).

```python
at = pd.date_range("2026-01-01", periods=1000, freq="min")
labels = np.arange(len(at)) % 10 == 0
scores = np.random.default_rng(42).normal(2 * labels)
report = ms.adaptive_cutoff(labels, scores, .01, time=at,
    available_at=at + pd.Timedelta("1h"), cutoffs=at[[600, 800]],
    window=400, audit_at=at[-1] + pd.Timedelta("2h"))
print(report[["cutoff", "status", "threshold", "fpr", "recall"]])
```

### См. также

[Диагностика дрейфа](../MONITOR.md) · [Обновление порога](../ADAPTIVE.md)

[diagnose_drift](#diagnose_drift) · [calibrate_cutoff](#calibrate_cutoff) · [audit_cutoff](#audit_cutoff) · [low_fpr](#low_fpr)

<a id="calibrate_cutoff"></a>

## calibrate_cutoff

[К оглавлению](#contents)

**Порог на отрицательных примерах**

Замораживает порог по зрелым отрицательным примерам независимого калибровочного периода.

```python
mifsift.calibrate_cutoff(negative_scores, limit, *, available_at=None,
    cutoff=None, confidence_level=None, return_report=False)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `negative_scores` | `vector` | обязательный | Скоры заранее выделенных отрицательных наблюдений. |
| `limit` | `float` | обязательный | Допустимая доля ложных тревог среди отрицательных объектов, от 0 до 1. |
| `available_at` | `vector \| None` | `None` | Даты получения отрицательных меток в том же порядке, что скоры. |
| `cutoff` | `datetime \| None` | `None` | Правая невключительная граница зрелости калибровки. |
| `confidence_level` | `float \| None` | `None` | При None сохраняется эмпирическое правило. Число строго между 0 и 1 задаёт надёжность ограничения популяционного FPR для независимых одинаково распределённых отрицательных примеров. |
| `return_report` | `bool` | `False` | True возвращает одну строку с порогом, охватом калибровки, частотой и ограничением риска. При недостатке данных статус `insufficient` и порог NaN. Без отчёта в этом случае возникает ValueError. |

### Результат

`float | pandas.DataFrame` — Для решения `score >= threshold` значение выбирается сразу выше первого недопустимого отрицательного скора.

### Условия применения

Без уровня доверия правило ограничивает эмпирический FPR. Для статистического ограничения нужны фиксированная модель и независимые отрицательные примеры из неизменной популяции. При limit=1 порог равен минус бесконечности.

### Пример

Используется [таблица из примера](#data).

```python
print(ms.calibrate_cutoff(np.linspace(0, 1, 1000), .01,
                          confidence_level=.95, return_report=True))
```

### См. также

[adaptive_cutoff](#adaptive_cutoff) · [audit_cutoff](#audit_cutoff) · [low_fpr](#low_fpr)

<a id="low_fpr"></a>

## low_fpr

[К оглавлению](#contents)

**Достижимая полнота при ограничении FPR**

На каждом блоке выбирает максимальную полноту среди достижимых порогов с учётом всех совпадающих скоров.

```python
mifsift.low_fpr(y, score, *, blocks=None, grid=(0.0001, 0.001, 0.01),
    target_prior=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `y` | `vector` | обязательный | Наблюдаемые независимые единицы аудита с метками 0 и 1. Зависимые строки допустимы для описательной диагностики. |
| `score` | `vector` | обязательный | Замороженные конечные скоры. Для потери информации обязательны значения от 0 до 1. |
| `blocks` | `vector \| None` | `None` | Идентификаторы временных блоков в порядке строк. |
| `grid` | `sequence[float]` | `(0.0001, 0.001, 0.01)` | Сетка допустимых FPR от 0 до 1 включительно. |
| `target_prior` | `float \| None` | `None` | Общая доля класса 1 для взвешенной AP, строго между 0 и 1. |

### Результат

`pandas.DataFrame` — `limit` — бюджет, `fpr` и `tpr` — реализованные частоты. `ap` использует долю событий блока, `common_ap` — целевую смесь. Одноклассовый блок даёт NaN.

### Условия применения

Порог подбирается на том же блоке. Для проверки будущего решения отдельно калибруйте и фиксируйте порог.

### Пример

Используется [таблица из примера](#data).

```python
y = np.array([0, 0, 1, 0, 1])
p = np.array([.1, .2, .8, .8, .9])
print(ms.low_fpr(y,p,grid=[0,.1,.5],target_prior=.02))
```

### См. также

[calibrate_cutoff](#calibrate_cutoff) · [audit_cutoff](#audit_cutoff)

<a id="audit_cutoff"></a>

## audit_cutoff

[К оглавлению](#contents)

**Аудит замороженного порога**

Измеряет частоты ложных тревог и обнаружений на новом периоде и парную разницу полноты с базовым правилом.

```python
mifsift.audit_cutoff(y, score, threshold, *, reference_score=None,
    reference_threshold=None, independent=False, confidence_level=0.95,
    blocks=None, limit=None, available_at=None, cutoff=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `y` | `vector` | обязательный | Наблюдаемые независимые единицы аудита с метками 0 и 1. Зависимые строки допустимы для описательной диагностики. |
| `score` | `vector` | обязательный | Замороженные конечные скоры. Для потери информации обязательны значения от 0 до 1. |
| `threshold` | `float` | обязательный | Замороженный порог. Срабатывание при score ≥ threshold. |
| `reference_score` | `vector \| None` | `None` | Скоры базовой модели на тех же объектах в том же порядке. |
| `reference_threshold` | `float \| None` | `None` | Порог базового решения, задаётся вместе со скорами. |
| `independent` | `bool` | `False` | Разрешить интервалы, если аудит независим, объекты независимы и одинаково распределены, а сравнения зафиксированы заранее. |
| `confidence_level` | `float` | `0.95` | Номинальный уровень интервала или односторонней границы, строго между 0 и 1. |
| `blocks` | `vector \| None` | `None` | Идентификаторы временных блоков в порядке строк. |
| `limit` | `float \| None` | `None` | Лимит FPR от 0 до 1. Включает диагностику превышений. Для p-value и сигнала тревоги отдельно задайте independent=True при обоснованной независимости. |
| `available_at` | `vector \| None` | `None` | Моменты появления меток на аудите. Передавайте вместе с cutoff. Пропущенные даты исключаются. |
| `cutoff` | `datetime \| None` | `None` | Правая невключительная граница доступности меток на аудите. |

### Результат

`pandas.DataFrame` — Числа решений, фактические доли, парный выигрыш и опциональные интервалы по блокам. С `limit` флаг `over_limit` показывает наблюдаемое превышение. Для независимых объектов доступны `p_value`, `p_adjusted` и `alarm` с поправкой Бонферрони.

### Условия применения

При независимых объектах интервалы долей получены методом Клоппера — Пирсона. Для парной разницы используется неравенство Хёффдинга. Каждый интервал относится к одной оценке.

### Пример

Используется [таблица из примера](#data).

```python
y = np.array([0, 0, 1, 0, 1])
p = np.array([.1, .2, .8, .8, .9])
t = ms.calibrate_cutoff([.3,.5,.6], 0)
print(ms.audit_cutoff(y, p, t, blocks=[1,1,1,2,2], limit=.25,
                      reference_score=p, reference_threshold=.85))
```

### См. также

[Диагностика дрейфа](../MONITOR.md) · [Обновление порога](../ADAPTIVE.md)

[low_fpr](#low_fpr) · [calibrate_cutoff](#calibrate_cutoff) · [decision_cost](#decision_cost) · [diagnose_drift](#diagnose_drift)

<a id="audit_contributions"></a>

## audit_contributions

[К оглавлению](#contents)

**Индивидуальный вклад на внешнем контроле**

Сопоставляет ошибки Брайера полной и сокращённых моделей на одних объектах.

```python
mifsift.audit_contributions(y, full, without, *, independent=False,
    confidence_level=0.95)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `y` | `vector` | обязательный | Наблюдаемые независимые единицы аудита с метками 0 и 1. Зависимые строки допустимы для описательной диагностики. |
| `full` | `vector` | обязательный | Вероятности замороженной полной модели. |
| `without` | `DataFrame` | обязательный | Каждая колонка содержит вероятности модели без одноимённого признака. |
| `independent` | `bool` | `False` | Разрешить интервалы, если аудит независим, объекты независимы и одинаково распределены, а сравнения зафиксированы заранее. |
| `confidence_level` | `float` | `0.95` | Номинальный уровень интервала или односторонней границы, строго между 0 и 1. |

### Результат

`pandas.DataFrame` — `brier_gain` положителен при преимуществе полной модели. Добавьте результат в `to_html(contributions=...)`.

### Условия применения

Для доверительных интервалов заморозьте список исключений и модели до независимого аудита. Применяется одновременная поправка Бонферрони к двусторонним границам Хёффдинга.

### Пример

Используется [таблица из примера](#data).

```python
y = np.array([0, 0, 1, 0, 1])
p = np.array([.1, .2, .8, .8, .9])
reduced = pd.DataFrame({"velocity": [.2,.5,.6,.7,.5]})
print(ms.audit_contributions(y, p, reduced, independent=True))
```

### См. также

[AutoSelector.to_html](#AutoSelector.to_html) · [information_loss](#information_loss)

<a id="transform_cost"></a>

## transform_cost

[К оглавлению](#contents)

**Измерение стоимости расчёта**

Выполняет прогрев и повторные вызовы transform на одной порции.

```python
mifsift.transform_cost(operators, X, *, repeats=7)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `operators` | `dict` | обязательный | Имя расчёта → обученный трансформер с синхронным transform. |
| `X` | `DataFrame` | обязательный | Репрезентативная порция новых строк одинакового размера для всех исполнителей. |
| `repeats` | `int` | `7` | Число замеров после прогрева, минимум два. |

### Результат

`pandas.DataFrame` — Медиана и 95-й процентиль длительности порции в микросекундах, амортизированное время строки и размер выхода.

### Условия применения

Передавайте синхронные трансформеры с неизменяемым начальным состоянием. Общую стоимость группы нельзя приписывать каждому полю.

### Пример

Используется [таблица из примера](#data).

```python
v = pd.DataFrame({"a": [[1., 0.], [0., 0.]], "b": [[0., 1.], [1., 0.]]})
spec = ms.VectorSpec(2, "space", "1")
op = ms.EmbeddingFeatures({"a":spec}).fit(v)
print(ms.transform_cost({"vector":op},v))
```

### См. также

[AutoSelector.to_html](#AutoSelector.to_html) · [recommend](#recommend)

<a id="clean_features"></a>

## clean_features

[К оглавлению](#contents)

**Очистка входных столбцов**

Убирает полностью пустые колонки, константы и точные копии. Передайте только предикторы или перечислите кандидатов в `features`.

```python
mifsift.clean_features(data, features=None, conditional=None, *,
    return_report=False)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `data` | `DataFrame \| array-like` | обязательный | Непустая двумерная таблица с уникальными именами столбцов, массив или объект с `to_pandas()`. Для массива используйте целочисленные позиции от нуля. |
| `features` | `str \| int \| sequence \| None` | `None` | Проверяемые столбцы в порядке приоритета. Остальные сохраняются без проверки. По умолчанию проверяются все поля, кроме `conditional`. |
| `conditional` | `str \| int \| sequence \| None` | `None` | Защищённые поля вне списка кандидатов. При совпадении с ними удаляется кандидат. Сами защищённые поля всегда сохраняются. |
| `return_report` | `bool` | `False` | Вернуть также таблицу решений по кандидатам. |

### Результат

`DataFrame | tuple[DataFrame, DataFrame]` — Таблица с сохранением индекса, типов и исходного порядка столбцов. При `return_report=True` второй элемент содержит по строке на кандидата.

### Основание решения

`reason` принимает значения `empty`, `constant`, `duplicate` или `selected`. Для копии `duplicate_of` указывает сохранённое поле. Значения должны совпадать во всех строках, включая позиции пропусков. Поле с одним наблюдаемым значением и пропусками сохраняется, поскольку само наличие пропуска может быть информативно.

### Применение схемы

Выберите столбцы на обучении и перенесите список в следующие периоды. Внутри кросс-валидации повторяйте очистку на обучающих строках каждого разбиения. Для проверки близких по смыслу полей используйте `dependence_report` и `prune_redundancy`.

### Пример

Используется [таблица из примера](#data).

```python
X = df.drop(columns="fraud").assign(copy=df.amount, empty=np.nan, flag=1)
train, report = ms.clean_features(
    X.iloc[:1800], conditional=["amount"], return_report=True,
)
print(report[["feature", "selected", "reason", "duplicate_of"]])
future = X.iloc[1800:].loc[:, train.columns]
assert train.columns.equals(future.columns)
```

### См. также

[generate_features](#generate_features) · [FeatureGenerator](#FeatureGenerator) · [dependence_report](#dependence_report) · [prune_redundancy](#prune_redundancy)

<a id="generate_features"></a>

## generate_features

[К оглавлению](#contents)

**Формулы и оценка новых признаков**

За один вызов очищает входы, строит признаки и при наличии цели оценивает их по MI. Для применения тех же формул в будущем используйте `FeatureGenerator`.

```python
mifsift.generate_features(data, target=None, features=None, conditional=None, *,
    categorical=None, effort='medium', feature_set='interpretable',
    operations=None, top_k=None, keep_original=False, time=None,
    label_available_at=None, n_blocks=16, max_per_class=None, budget=None,
    batch_size=4096, random_state=42, config=None, return_report=False,
    pair_search='auto')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `data` | `DataFrame \| array-like` | обязательный | Непустая двумерная таблица с уникальными именами столбцов, массив или объект с `to_pandas()`. Для массива используйте целочисленные позиции от нуля. |
| `target` | `str \| int \| array-like \| None` | `None` | Имя столбца, позиция в массиве или вектор меток. Индекс Series должен совпадать с индексом таблицы. Среди доступных меток нужно от 2 до 128 классов. Без цели доступны формулы по строкам без рейтинга и ограничения `top_k`. |
| `features` | `str \| int \| sequence \| None` | `None` | Источники формул. По умолчанию все поля, кроме указанной цели, столбцов времени и `conditional`. Укажите список явно, чтобы исключить идентификаторы и другие служебные поля. Порядок влияет на перебор пар и выбор среди копий. |
| `conditional` | `str \| int \| sequence \| None` | `None` | Защищённые входы базовой модели. Их учитывает условная MI при оценке формул. Не включайте их в `features`. Генератор не строит по ним формулы. |
| `categorical` | `str \| int \| sequence \| None` | `None` | Поля, которые нужно считать категориями, например числовые коды. Строки, логические значения и тип category распознаются автоматически. |
| `effort` | `str` | `'medium'` | `light`, `medium` и `heavy` задают набор операций и три лимита. На формулы отводится 48, 160 или 512 мест, на каждую категориальную колонку берутся 3, 6 или 12 частых значений по равномерной сетке до 65 536 строк, для MI выбираются до 4096, 8192 или 16384 строк. Для недостающих классов добавляются примеры. |
| `feature_set` | `str` | `'interpretable'` | `interpretable` оставляет построчные формулы. `all` также разрешает геометрию по классам при наличии числовых входов и меток в `medium` или `heavy`. |
| `operations` | `str \| sequence[str] \| None` | `None` | Явный список операций без повторов заменяет стандартный набор. Например, `['product', 'log', 'gate']`. Семейство `geometry` включается целиком и требует `feature_set='all'`, меток и уровня от `medium`. |
| `top_k` | `int \| None` | `None` | Положительный предел числа новых колонок по рейтингу MI. Нужна цель. Сохраняются только конечные положительные оценки при ненулевом покрытии. `None` возвращает все построенные формулы, в том числе с нулевой оценкой. |
| `keep_original` | `bool` | `False` | Добавить перед новыми полями сначала `conditional`, затем прошедшие очистку входы `features`. Эти поля не расходуют `top_k`. |
| `time` | `str \| int \| None` | `None` | Колонка времени событий без пропусков в неубывающем порядке. События с одинаковой меткой времени остаются в одном блоке. Без `time` в `fit_transform` геометрия рассчитывается по порядку строк. Для применения к новым данным укажите `time` уже при обучении. |
| `label_available_at` | `str \| int \| None` | `None` | Время появления метки, не раньше события. Требует `time` и цель. Для соседей метка должна стать известна строго до начала блока. В рейтинг MI и итоговый набор опор входят метки, известные к концу обучения включительно. `NaT` означает неизвестную метку. Без столбца метка доступна сразу. |
| `n_blocks` | `int` | `16` | Число последовательных блоков для геометрии на обучении, от 2. При короткой истории или совпадающем времени блоков может быть меньше. Чем больше блоков, тем чаще обновляются опоры и масштабирование. |
| `max_per_class` | `int \| None` | `None` | Положительный предел числа опор в каждом классе. По умолчанию 256 для `medium` и 1024 для `heavy`. Выборка равномерная без возвращения. |
| `budget` | `int \| None` | `None` | Положительный лимит кандидатов до ранжирования вместо лимита `effort`. Сначала резервируются места под всю запрошенную геометрию. Если их не хватает, возникнет ошибка. Остальные операции чередуются. |
| `batch_size` | `int` | `4096` | Число строк в порции `transform_batches` и верхний предел размера запроса при расчёте расстояний. Должно быть положительным. |
| `random_state` | `int` | `42` | Неотрицательное начальное значение генератора для выборки строк под MI и выбора опор каждого класса. |
| `config` | `Config \| None` | `None` | Настройки оценки MI на CPU, включая нормировку. `feature_batch_size` управляет числом формул в порции, `threads` ограничивает число потоков, `pair_memory_mb` ограничивает рабочую память для расстояний в пределах 64 МБ. |
| `return_report` | `bool` | `False` | Вернуть также таблицу всех проверенных формул. |
| `pair_search` | `str` | `'auto'` | `'auto'` сравнивает пары по повторяемому выигрышу на более поздних строках. `'ordered'` пропускает этот предварительный поиск. `'guided'` запрашивает его явно и при редком классе разрешает дополнительно подобрать хвостовые границы и отдельные категории на ранних строках. Результаты видны в pair_report_. |

### Результат

`DataFrame | tuple[DataFrame, DataFrame]` — Обучающая матрица с исходным индексом. При `return_report=True` второй элемент описывает все рассмотренные формулы, включая исключённые.

### Базовые операции

`light` строит произведение `product`, разность `difference`, квадрат `square`, знаковый логарифм `log` по формуле `sign(x) × ln(1 + |x|)`, индикатор пропуска `missing` и индикаторы частых категорий `indicator`.

### Поиск взаимодействий

Для бинарной цели в режиме auto поиск пар активируется при top_k и более восьми очищенных входах или двух категориальных полях. В pair_report_ виден выигрыш логарифмического прогноза на второй части истории. Повторяемые пары получают приоритет в рамках budget. Столбцы без сильного одиночного эффекта также участвуют. Режим guided включает дополнительный поиск редких условий. Наиболее сильные пары не обязаны давать лучший набор для модели.

### Явные операции над парами

`xor` проверяет, что истинно ровно одно условие, `both` требует оба. Пропущенное значение не удовлетворяет условию. `same` сравнивает категории и даёт NaN при пропуске. `relative_gap` равен |x−y|/(|x|+|y|), `log_ratio` равен ln(1+|x|)−ln(1+|y|). Укажите их в operations. Предварительный поиск также может предложить xor и both автоматически.

### Дополнительные операции

`medium` добавляет отношение в обе стороны `ratio`, сумму `sum`, модуль `abs`, знаковый корень `sqrt` по формуле `sign(x) × √|x|`, модуль разности `absdiff` и значение числового поля внутри категории `gate`. Вне категории `gate` даёт ноль. Для незнакомого уровня все соответствующие индикаторы равны нулю.

### Расширенный набор

`heavy` добавляет обратную величину `inverse`, минимум `minimum`, максимум `maximum`, относительную разность `contrast` по формуле `(x − y) / (|x| + |y|)` и длину вектора `hypot` по формуле `√(x² + y²)`. При делении на ноль или неконечном результате числовой формулы возвращается `NaN`.

### Что считается соседом

Для `geometry` каждая опора принадлежит уже размеченному событию из более раннего блока. На доступных к началу блока строках повторяется очистка числовых координат. Если все они исключены, значения геометрии равны `NaN`. Евклидово расстояние измеряется по оставшимся входам после вычитания медианы и деления на межквартильный размах опор. При нулевом размахе используется стандартное отклонение. Константы и пропуски получают нулевую координату.

### Расстояния и граница классов

В `medium` для каждого класса рассчитываются расстояние до ближайшей опоры `nearest` и среднее по трём ближайшим `mean_distance`. Обозначим это среднее через D. `log_margin` равен `ln(1 + D ближайшего другого класса) − ln(1 + D данного класса)`. Положительное значение означает, что данный класс ближе. Без опор класса или без соперника для сравнения получится `NaN`.

### Локальное окружение

`heavy` добавляет `log_distance`, логарифм единицы плюс среднее расстояние до 10 ближайших опор класса, `local_center`, расстояние до центра его 32 ближайших опор, и `neighbor_share`, долю класса среди 16 ближайших опор всех классов. Из-за лимита опор доля может отличаться от вероятности события. Если опор меньше, берутся доступные. Для двух классов `log_margin` и `neighbor_share` рассчитываются только для второго класса в порядке сортировки.

### Как читать отчёт

`feature` даёт имя колонки, `operation` и `sources` указывают операцию и входы. `formula` показывает расчёт, `description` поясняет смысл. Для построчных формул `interpretable=True` и `reference='row'`. Для соседей `reference='past_only'`, `class_label` и `k` указывают класс и запрошенное число соседей.

### Как выбираются колонки

При наличии цели `metric` и `score` показывают меру и оценку MI, `coverage` даёт долю конечных значений на проверенных строках, `rank` начинается с 1. При равенстве выше стоит первая формула. `selected` и `reason` показывают решение. Выход сохраняет порядок генерации. Для оценки выигрыша модели оставьте отдельный период вне обучения генератора.

### Объём поиска

В атрибутах таблицы отчёта (`attrs`) записаны число кандидатов `n_evaluated` и число строк для рейтинга `n_scored`. При `truncated=True` часть формул не поместилась в `budget`. Чтобы проверить конкретную гипотезу, сузьте `features` и `operations`.

### Пример

Используется [таблица из примера](#data).

```python
Z, report = ms.generate_features(
    df, "fraud", features=["amount", "velocity", "channel"],
    operations=["product", "log", "ratio", "gate"],
    top_k=4, return_report=True,
)
fields = ["feature", "formula", "score", "selected"]
print(report.sort_values("rank")[fields].to_string(index=False))
print(Z.head(3))
```

### См. также

[FeatureGenerator](#FeatureGenerator) · [FeatureGenerator.fit_transform](#FeatureGenerator.fit_transform) · [clean_features](#clean_features) · [mi](#mi) · [Config](#Config)

<a id="FeatureGenerator"></a>

## FeatureGenerator

[К оглавлению](#contents)

**Генератор для scikit-learn**

Обучается на одной части данных и воспроизводит выбранные формулы на новых строках. Для обучения модели используйте `fit_transform`. Для следующих периодов вызывайте `transform`.

```python
mifsift.FeatureGenerator(features=None, *, conditional=None, categorical=None,
    effort='medium', feature_set='interpretable', operations=None, top_k=None,
    keep_original=False, time=None, label_available_at=None, n_blocks=16,
    max_per_class=None, budget=None, batch_size=4096, random_state=42,
    config=None, pair_search='auto')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `features` | `str \| int \| sequence \| None` | `None` | Источники формул. По умолчанию все поля, кроме указанной цели, столбцов времени и `conditional`. Укажите список явно, чтобы исключить идентификаторы и другие служебные поля. Порядок влияет на перебор пар и выбор среди копий. |
| `conditional` | `str \| int \| sequence \| None` | `None` | Защищённые входы базовой модели. Их учитывает условная MI при оценке формул. Не включайте их в `features`. Генератор не строит по ним формулы. |
| `categorical` | `str \| int \| sequence \| None` | `None` | Поля, которые нужно считать категориями, например числовые коды. Строки, логические значения и тип category распознаются автоматически. |
| `effort` | `str` | `'medium'` | `light`, `medium` и `heavy` задают набор операций и три лимита. На формулы отводится 48, 160 или 512 мест, на каждую категориальную колонку берутся 3, 6 или 12 частых значений по равномерной сетке до 65 536 строк, для MI выбираются до 4096, 8192 или 16384 строк. Для недостающих классов добавляются примеры. |
| `feature_set` | `str` | `'interpretable'` | `interpretable` оставляет построчные формулы. `all` также разрешает геометрию по классам при наличии числовых входов и меток в `medium` или `heavy`. |
| `operations` | `str \| sequence[str] \| None` | `None` | Явный список операций без повторов заменяет стандартный набор. Например, `['product', 'log', 'gate']`. Семейство `geometry` включается целиком и требует `feature_set='all'`, меток и уровня от `medium`. |
| `top_k` | `int \| None` | `None` | Положительный предел числа новых колонок по рейтингу MI. Нужна цель. Сохраняются только конечные положительные оценки при ненулевом покрытии. `None` возвращает все построенные формулы, в том числе с нулевой оценкой. |
| `keep_original` | `bool` | `False` | Добавить перед новыми полями сначала `conditional`, затем прошедшие очистку входы `features`. Эти поля не расходуют `top_k`. |
| `time` | `str \| int \| None` | `None` | Колонка времени событий без пропусков в неубывающем порядке. События с одинаковой меткой времени остаются в одном блоке. Без `time` в `fit_transform` геометрия рассчитывается по порядку строк. Для применения к новым данным укажите `time` уже при обучении. |
| `label_available_at` | `str \| int \| None` | `None` | Время появления метки, не раньше события. Требует `time` и цель. Для соседей метка должна стать известна строго до начала блока. В рейтинг MI и итоговый набор опор входят метки, известные к концу обучения включительно. `NaT` означает неизвестную метку. Без столбца метка доступна сразу. |
| `n_blocks` | `int` | `16` | Число последовательных блоков для геометрии на обучении, от 2. При короткой истории или совпадающем времени блоков может быть меньше. Чем больше блоков, тем чаще обновляются опоры и масштабирование. |
| `max_per_class` | `int \| None` | `None` | Положительный предел числа опор в каждом классе. По умолчанию 256 для `medium` и 1024 для `heavy`. Выборка равномерная без возвращения. |
| `budget` | `int \| None` | `None` | Положительный лимит кандидатов до ранжирования вместо лимита `effort`. Сначала резервируются места под всю запрошенную геометрию. Если их не хватает, возникнет ошибка. Остальные операции чередуются. |
| `batch_size` | `int` | `4096` | Число строк в порции `transform_batches` и верхний предел размера запроса при расчёте расстояний. Должно быть положительным. |
| `random_state` | `int` | `42` | Неотрицательное начальное значение генератора для выборки строк под MI и выбора опор каждого класса. |
| `config` | `Config \| None` | `None` | Настройки оценки MI на CPU, включая нормировку. `feature_batch_size` управляет числом формул в порции, `threads` ограничивает число потоков, `pair_memory_mb` ограничивает рабочую память для расстояний в пределах 64 МБ. |
| `pair_search` | `str` | `'auto'` | `'auto'` сравнивает пары по повторяемому выигрышу на более поздних строках. `'ordered'` пропускает этот предварительный поиск. `'guided'` запрашивает его явно и при редком классе разрешает дополнительно подобрать хвостовые границы и отдельные категории на ранних строках. Результаты видны в pair_report_. |

### Результат

`FeatureGenerator` — Необученный трансформер. В Pipeline он повторяет обучение на каждом разбиении.

### Состояние после обучения

`cleaning_` содержит решения по исходным полям, `report_` описывает формулы. В `selected_features_` входят только новые колонки. `get_feature_names_out()` перечисляет весь результат. `feature_names_in_` и `n_features_in_` хранят имена и число входов.

### Базовые операции

`light` строит произведение `product`, разность `difference`, квадрат `square`, знаковый логарифм `log` по формуле `sign(x) × ln(1 + |x|)`, индикатор пропуска `missing` и индикаторы частых категорий `indicator`.

### Поиск взаимодействий

Для бинарной цели в режиме auto поиск пар активируется при top_k и более восьми очищенных входах или двух категориальных полях. В pair_report_ виден выигрыш логарифмического прогноза на второй части истории. Повторяемые пары получают приоритет в рамках budget. Столбцы без сильного одиночного эффекта также участвуют. Режим guided включает дополнительный поиск редких условий. Наиболее сильные пары не обязаны давать лучший набор для модели.

### Явные операции над парами

`xor` проверяет, что истинно ровно одно условие, `both` требует оба. Пропущенное значение не удовлетворяет условию. `same` сравнивает категории и даёт NaN при пропуске. `relative_gap` равен |x−y|/(|x|+|y|), `log_ratio` равен ln(1+|x|)−ln(1+|y|). Укажите их в operations. Предварительный поиск также может предложить xor и both автоматически.

### Дополнительные операции

`medium` добавляет отношение в обе стороны `ratio`, сумму `sum`, модуль `abs`, знаковый корень `sqrt` по формуле `sign(x) × √|x|`, модуль разности `absdiff` и значение числового поля внутри категории `gate`. Вне категории `gate` даёт ноль. Для незнакомого уровня все соответствующие индикаторы равны нулю.

### Расширенный набор

`heavy` добавляет обратную величину `inverse`, минимум `minimum`, максимум `maximum`, относительную разность `contrast` по формуле `(x − y) / (|x| + |y|)` и длину вектора `hypot` по формуле `√(x² + y²)`. При делении на ноль или неконечном результате числовой формулы возвращается `NaN`.

### Что считается соседом

Для `geometry` каждая опора принадлежит уже размеченному событию из более раннего блока. На доступных к началу блока строках повторяется очистка числовых координат. Если все они исключены, значения геометрии равны `NaN`. Евклидово расстояние измеряется по оставшимся входам после вычитания медианы и деления на межквартильный размах опор. При нулевом размахе используется стандартное отклонение. Константы и пропуски получают нулевую координату.

### Расстояния и граница классов

В `medium` для каждого класса рассчитываются расстояние до ближайшей опоры `nearest` и среднее по трём ближайшим `mean_distance`. Обозначим это среднее через D. `log_margin` равен `ln(1 + D ближайшего другого класса) − ln(1 + D данного класса)`. Положительное значение означает, что данный класс ближе. Без опор класса или без соперника для сравнения получится `NaN`.

### Локальное окружение

`heavy` добавляет `log_distance`, логарифм единицы плюс среднее расстояние до 10 ближайших опор класса, `local_center`, расстояние до центра его 32 ближайших опор, и `neighbor_share`, долю класса среди 16 ближайших опор всех классов. Из-за лимита опор доля может отличаться от вероятности события. Если опор меньше, берутся доступные. Для двух классов `log_margin` и `neighbor_share` рассчитываются только для второго класса в порядке сортировки.

### Как читать отчёт

`feature` даёт имя колонки, `operation` и `sources` указывают операцию и входы. `formula` показывает расчёт, `description` поясняет смысл. Для построчных формул `interpretable=True` и `reference='row'`. Для соседей `reference='past_only'`, `class_label` и `k` указывают класс и запрошенное число соседей.

### Как выбираются колонки

При наличии цели `metric` и `score` показывают меру и оценку MI, `coverage` даёт долю конечных значений на проверенных строках, `rank` начинается с 1. При равенстве выше стоит первая формула. `selected` и `reason` показывают решение. Выход сохраняет порядок генерации. Для оценки выигрыша модели оставьте отдельный период вне обучения генератора.

### Объём поиска

В атрибутах таблицы отчёта (`attrs`) записаны число кандидатов `n_evaluated` и число строк для рейтинга `n_scored`. При `truncated=True` часть формул не поместилась в `budget`. Чтобы проверить конкретную гипотезу, сузьте `features` и `operations`.

### Пример

Используется [таблица из примера](#data).

```python
from sklearn.ensemble import HistGradientBoostingClassifier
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
print(pipe.predict_proba(X.iloc[1800:])[:3, 1])
```

### См. также

[FeatureGenerator.fit](#FeatureGenerator.fit) · [FeatureGenerator.fit_transform](#FeatureGenerator.fit_transform) · [FeatureGenerator.transform](#FeatureGenerator.transform) · [FeatureGenerator.transform_batches](#FeatureGenerator.transform_batches) · [FeatureGenerator.get_feature_names_out](#FeatureGenerator.get_feature_names_out) · [FeatureGenerator.get_metadata_routing](#FeatureGenerator.get_metadata_routing) · [FeatureGenerator.get_params](#FeatureGenerator.get_params) · [FeatureGenerator.set_output](#FeatureGenerator.set_output) · [FeatureGenerator.set_params](#FeatureGenerator.set_params) · [FeatureGenerator.validate_input](#FeatureGenerator.validate_input) · [FeatureGenerator.input_schema_](#FeatureGenerator.input_schema_) · [FeatureGenerator.export_plan](#FeatureGenerator.export_plan) · [generate_features](#generate_features) · [clean_features](#clean_features) · [Config](#Config) · [MIFSiftSelector](#MIFSiftSelector)

<a id="FeatureGenerator.fit"></a>

## FeatureGenerator.fit

[К оглавлению](#contents)

**Определить формулы и опоры**

Очищает источники, выбирает уровни категорий, оценивает формулы при наличии меток и сохраняет опоры выбранных геометрических признаков для будущих строк.

```python
FeatureGenerator.fit(X, y=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Непустая обучающая таблица. При передаче отдельного вектора меток исключите цель из входов. Для геометрии расположите строки от старых событий к новым. |
| `y` | `str \| int \| array-like \| None` | `None` | Имя столбца, позиция в массиве или вектор меток. Индекс Series должен совпадать с индексом таблицы. Среди доступных меток нужно от 2 до 128 классов. Без цели доступны формулы по строкам без рейтинга и ограничения `top_k`. |

### Результат

`FeatureGenerator` — Тот же объект после обучения. Если нужна обучающая матрица, вызовите `fit_transform` вместо повторного применения опор к своим же строкам.

### Пример

Используется [таблица из примера](#data).

```python
X = df.drop(columns="fraud")
train, future = X.iloc[:1800], X.iloc[1800:]
y = df["fraud"].iloc[:1800]
gen = ms.FeatureGenerator(conditional=["velocity"], top_k=5)
gen.fit(train, y)
print(gen.cleaning_)
print(gen.report_.sort_values("rank")[["formula", "score"]].head())
```

### См. также

[FeatureGenerator](#FeatureGenerator) · [generate_features](#generate_features)

<a id="FeatureGenerator.fit_transform"></a>

## FeatureGenerator.fit_transform

[К оглавлению](#contents)

**Построить обучающую матрицу**

Геометрия каждого блока использует только опоры из более ранних блоков с доступными метками. В первом блоке все расстояния пропущены. Очистка, список категорий и выбор формул относятся ко всей обучающей части. Повторяйте обучение внутри каждого временного разбиения.

```python
FeatureGenerator.fit_transform(X, y=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Непустая обучающая таблица. При передаче отдельного вектора меток исключите цель из входов. Для геометрии расположите строки от старых событий к новым. |
| `y` | `str \| int \| array-like \| None` | `None` | Имя столбца, позиция в массиве или вектор меток. Индекс Series должен совпадать с индексом таблицы. Среди доступных меток нужно от 2 до 128 классов. Без цели доступны формулы по строкам без рейтинга и ограничения `top_k`. |

### Результат

`pandas.DataFrame` — Обучающие строки в исходном порядке. Сохраните этот результат для обучения модели. Повторный `transform` с итоговыми опорами предназначен для будущих строк.

### Пример

Используется [таблица из примера](#data).

```python
X = df.drop(columns="fraud")
train, future = X.iloc[:1800], X.iloc[1800:]
y = df["fraud"].iloc[:1800]
events = train.assign(t=pd.date_range("2025-01-01", periods=len(train), freq="h"))
events["known"] = events["t"] + pd.Timedelta("24h")
gen = ms.FeatureGenerator(
    feature_set="all", operations="geometry", effort="heavy",
    time="t", label_available_at="known", n_blocks=6, max_per_class=128,
)
Z = gen.fit_transform(events, y)
print(gen.report_[["operation", "class_label", "k", "coverage"]])
print(Z.iloc[[0, -1]])
```

### См. также

[FeatureGenerator](#FeatureGenerator) · [generate_features](#generate_features)

<a id="FeatureGenerator.transform"></a>

## FeatureGenerator.transform

[К оглавлению](#contents)

**Применить формулы к новому периоду**

Список формул и опоры зафиксированы. Новые строки не пополняют набор соседей. Для геометрии задайте `time` при обучении. Время каждой новой строки должно быть строго позже конца обучения.

```python
FeatureGenerator.transform(X)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Новые строки с источниками выбранных формул и сохраняемыми полями. Для массива сохраните число и порядок входов. При геометрии обязателен заданный при обучении столбец `time` со временем строго после конца обучения. Метки не требуются. |

### Результат

`pandas.DataFrame` — Поля из `get_feature_names_out()` с индексом новых строк.

### Пример

Используется [таблица из примера](#data).

```python
X = df.drop(columns="fraud")
train, future = X.iloc[:1800], X.iloc[1800:]
y = df["fraud"].iloc[:1800]
events = X.assign(t=pd.date_range("2025-01-01", periods=len(X), freq="h"))
gen = ms.FeatureGenerator(time="t", feature_set="all", operations="geometry")
Z_train = gen.fit_transform(events.iloc[:1800], y)
Z_future = gen.transform(events.iloc[1800:])
assert Z_train.columns.equals(Z_future.columns)
print(Z_future.head(3))
```

### См. также

[FeatureGenerator](#FeatureGenerator) · [generate_features](#generate_features)

<a id="FeatureGenerator.transform_batches"></a>

## FeatureGenerator.transform_batches

[К оглавлению](#contents)

**Рассчитать новые признаки порциями**

Принимает таблицу будущих строк и ограничивает размер каждой выходной порции через `batch_size`. Для потока входных данных вызывайте метод отдельно на каждой поступающей таблице.

```python
FeatureGenerator.transform_batches(X)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Новые строки с источниками выбранных формул и сохраняемыми полями. Для массива сохраните число и порядок входов. При геометрии обязателен заданный при обучении столбец `time` со временем строго после конца обучения. Метки не требуются. |

### Результат

`Iterator[pandas.DataFrame]` — Последовательность порций в исходном порядке. Для экономии памяти обрабатывайте каждую порцию сразу.

### Пример

Используется [таблица из примера](#data).

```python
X = df.drop(columns="fraud")
train, future = X.iloc[:1800], X.iloc[1800:]
y = df["fraud"].iloc[:1800]
gen = ms.FeatureGenerator(operations=["gate", "log"], batch_size=128).fit(train)
for batch in gen.transform_batches(future):
    print(batch.index[0], batch.shape)
```

### См. также

[FeatureGenerator](#FeatureGenerator) · [generate_features](#generate_features)

<a id="FeatureGenerator.get_feature_names_out"></a>

## FeatureGenerator.get_feature_names_out

[К оглавлению](#contents)

**Получить имена выходов**

Показывает порядок колонок с учётом `keep_original`. Для расшифровки автоматических имён соедините их с полем `feature` в `report_`.

```python
FeatureGenerator.get_feature_names_out(input_features=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `input_features` | `array-like \| None` | `None` | Если переданы, имена и порядок входов должны совпадать с `feature_names_in_`. |

### Результат

`numpy.ndarray` — Одномерный массив имён выходных полей.

### Пример

Используется [таблица из примера](#data).

```python
X = df.drop(columns="fraud")
train, future = X.iloc[:1800], X.iloc[1800:]
y = df["fraud"].iloc[:1800]
gen = ms.FeatureGenerator(operations="product", keep_original=True).fit(train)
print(gen.get_feature_names_out(train.columns))
print(gen.report_[["feature", "formula"]])
```

### См. также

[FeatureGenerator](#FeatureGenerator) · [generate_features](#generate_features)

<a id="FeatureGenerator.get_metadata_routing"></a>

## FeatureGenerator.get_metadata_routing

[К оглавлению](#contents)

**Запросить правила передачи метаданных**

Показывает, какие дополнительные параметры scikit-learn может направить трансформеру. Столбцы времени передаются внутри данных.

```python
FeatureGenerator.get_metadata_routing()
```

### Результат

`MetadataRequest` — Правила передачи метаданных scikit-learn.

### Пример

Используется [таблица из примера](#data).

```python
print(ms.FeatureGenerator().get_metadata_routing())
```

### См. также

[FeatureGenerator](#FeatureGenerator) · [generate_features](#generate_features)

<a id="FeatureGenerator.get_params"></a>

## FeatureGenerator.get_params

[К оглавлению](#contents)

**Получить настройки генератора**

Позволяет проверить параметры перед клонированием или настройкой Pipeline.

```python
FeatureGenerator.get_params(deep=True)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `deep` | `bool` | `True` | Включить также параметры вложенных оценщиков, если они присутствуют. |

### Результат

`dict` — Словарь параметров конструктора без обученных формул и опор.

### Пример

Используется [таблица из примера](#data).

```python
print(ms.FeatureGenerator(effort="light").get_params(deep=False))
```

### См. также

[FeatureGenerator](#FeatureGenerator) · [generate_features](#generate_features)

<a id="FeatureGenerator.set_output"></a>

## FeatureGenerator.set_output

[К оглавлению](#contents)

**Настроить формат результата**

Управляет контейнером `fit_transform` и `transform` через scikit-learn. Метод `transform_batches` всегда выдаёт порции pandas.

```python
FeatureGenerator.set_output(*, transform=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `transform` | `str \| None` | `None` | `default` сохраняет стандартный вывод, `pandas` запрашивает DataFrame. `None` оставляет прежнюю настройку. Для `polars` нужна поддержка соответствующей версии scikit-learn и установленный Polars. |

### Результат

`FeatureGenerator` — Тот же объект с выбранным форматом вывода.

### Пример

Используется [таблица из примера](#data).

```python
X = df.drop(columns="fraud")
train, future = X.iloc[:1800], X.iloc[1800:]
y = df["fraud"].iloc[:1800]
gen = ms.FeatureGenerator(operations="log").set_output(transform="pandas")
print(gen.fit_transform(train).head(3))
```

### См. также

[FeatureGenerator](#FeatureGenerator) · [generate_features](#generate_features)

<a id="FeatureGenerator.set_params"></a>

## FeatureGenerator.set_params

[К оглавлению](#contents)

**Изменить настройки генератора**

Задаёт параметры конструктора для следующего обучения.

```python
FeatureGenerator.set_params(**params)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `**params` | `keyword arguments` | `—` | Имена и новые значения параметров конструктора. Изменения учитываются при следующем обучении. |

### Результат

`FeatureGenerator` — Тот же объект с обновлёнными параметрами. Обучите его заново.

### Пример

Используется [таблица из примера](#data).

```python
X = df.drop(columns="fraud")
train, future = X.iloc[:1800], X.iloc[1800:]
y = df["fraud"].iloc[:1800]
gen = ms.FeatureGenerator().set_params(effort="light", top_k=3)
print(gen.fit(train, y).selected_features_)
```

### См. также

[FeatureGenerator](#FeatureGenerator) · [generate_features](#generate_features)

<a id="OperatingPolicy"></a>

## OperatingPolicy

[К оглавлению](#contents)

**Выбор набора для заданных FPR, полноты и расходов**

Добавляет к автоматическому отбору сравнение исходной рекомендации, отдельных признаков и финалистов поиска по AP. Поддерживается бинарная цель. Укажите событие через `positive_label` в вызове авторежима. По умолчанию это второй из двух отсортированных классов.

```python
mifsift.OperatingPolicy(max_fpr, min_recall=0.0, objective='recall', fp_cost=0.0,
    fn_cost=1.0, review_cost=0.0, max_candidates=8, protect_ap=True, *,
    max_alerts=None, max_alert_rate=None, min_monetary_recall=0.0,
    feature_costs=None, feature_resources=None, resource_costs=None,
    generation_cost=0.0, max_feature_cost=None, validation_periods=1,
    min_pass_fraction=1.0)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `max_fpr` | `float` | обязательный | Верхняя граница доли ложных срабатываний среди отрицательных объектов, от 0 до 1 включительно. |
| `min_recall` | `float` | `0.0` | Нижняя граница доли обнаруженных положительных событий, от 0 до 1 включительно. |
| `objective` | `str` | `'recall'` | `'recall'` отдаёт приоритет максимальной полноте, затем минимальным расходам. `'cost'` ставит на первое место минимальные средние расходы, затем полноту. `'monetary_recall'` максимизирует долю обнаруженной суммы, затем полноту и экономию. |
| `fp_cost` | `float \| str` | `0.0` | Дополнительная цена ложной тревоги. Неотрицательное конечное число или имя столбца цен. |
| `fn_cost` | `float \| str` | `1.0` | Потеря при пропуске события. Неотрицательное конечное число или имя столбца цен. |
| `review_cost` | `float \| str` | `0.0` | Цена проверки для каждого срабатывания. Неотрицательное конечное число или имя столбца цен. |
| `max_candidates` | `int` | `8` | Лимит сравниваемых наборов до очистки избыточности, от 1 до 64. В лимит входит исходная рекомендация. После устранения повторов и проверки памяти строк в отчёте может быть меньше. |
| `protect_ap` | `bool` | `True` | Если исходный набор и замена проходят все ограничения, по умолчанию действует защита ранжирования. При отсутствии роста полноты и доли пойманной суммы замена отклоняется, если AP на сравнении упала больше чем на одну парную блочную ошибку либо упала и ошибка недоступна. Это эвристика, имеющая приоритет даже перед экономией. False оставляет чистое сравнение по цели. |
| `max_alerts` | `int \| None` | `None` | Верхняя граница числа срабатываний в проверяемой выборке. Считаются строки. Для наборов разного объёма удобнее max_alert_rate. |
| `max_alert_rate` | `float \| None` | `None` | Предел доли веса срабатываний среди всех наблюдений, от 0 до 1. Для жёсткого ограничения очереди при применении используйте allocate_alerts. |
| `min_monetary_recall` | `float` | `0.0` | Минимальная доля суммы потерь по событиям, покрытая выбранными срабатываниями, от 0 до 1. |
| `feature_costs` | `mapping \| None` | `None` | Дополнительная цена исходного поля для каждой оцениваемой строки. Если словарь задан, каждому используемому полю нужна цена, включая бесплатные поля с ценой 0. Неоценённые наборы исключаются. |
| `feature_resources` | `mapping \| None` | `None` | Связи исходных полей с одним или несколькими общими ресурсами. Стоимость ресурса в наборе учитывается один раз. |
| `resource_costs` | `mapping \| None` | `None` | Стоимость каждого общего ресурса на одну строку. Укажите все ресурсы из feature_resources. |
| `generation_cost` | `float` | `0.0` | Единая неотрицательная цена расчёта одной используемой производной колонки на строку. Сюда входят используемые выходы явных builders. |
| `max_feature_cost` | `float \| None` | `None` | Жёсткий предел цены признаков на одну строку. При отсутствии доступного оценённого варианта непустого предложения обучение прерывается. |
| `validation_periods` | `int` | `1` | От 1 до 32. На блоке сравнения и на аудите проверяются также последовательные периоды с целыми группами совпавших времён. Без часов используется порядок строк. |
| `min_pass_fraction` | `float` | `1.0` | Требуемая доля успешных периодов в (0, 1]. Одновременно обязательна проверка на всём блоке. Период без обоих классов не проходит. |

### Результат

`OperatingPolicy` — Неизменяемые настройки для `auto_select(..., policy=...)` и `AutoSelector(policy=...)`. Столбцы цен исключаются из исходных кандидатов. Если сумма известна на момент прогноза и нужна как признак, передайте её отдельную копию для расчёта потерь.

### Два блока подбора

На ранней части периода подбора `optimize_cutoff` проверяет для каждого набора до трёх лимитов FPR. Сначала используется заданный лимит, затем его половина и ноль. Если есть ограничение очереди, дополнительно проверяется половинная вместимость. На следующей части `decision_cost` проверяет полученные пороги при исходных целях. Оба блока участвуют в выборе. Для окончательной проверки остаётся отдельный период аудита. При задержках разметки укажите `schema['label_available_at']` вместе со временем событий или передайте `split`.

### Как читать турнир

В `operating_trials_` одна строка на проверенный набор. `calibration_limit` показывает выбранный лимит, `calibration_fpr` и `calibration_recall` относятся к ранней части. `fpr`, `recall`, `monetary_recall` и `mean_cost` измерены на следующей части. `feasible` требует выполнения заданных ограничений на обеих частях. По умолчанию `protect_ap=True` исключает из сравнения замены с `protected=True` по правилу защиты ранжирования. `validation_ap` измерена на второй части подбора. Среди оставшихся допустимых наборов побеждает лучший по `objective`. При равенстве двух критериев выигрывают меньший FPR, затем меньший набор. Если ни один вариант не подходит, `winner` указывает первое допустимое по бюджету предложение без подтверждения. При нехватке данных для сравнения таблица пуста. В `attrs` смотрите размеры блоков, число исключённых строк `purged` и `status`.

### Бюджет и периоды

`pricing_` описывает стоимость исходных полей, общих ресурсов и производных колонок. Неоценённые варианты при явном словаре цен и варианты дороже max_feature_cost исключаются. `feature_cost_` относится ко всем оцениваемым строкам. На второй части подбора и аудите проверяются также периоды из `operating_periods_`. Поле passed относится к одному периоду. Для общего решения нужны выполнение ограничений на всей части и требуемая доля успешных периодов.

### Ограничения FPR, полноты и стоимости

При заданном `policy` смотрите `operating_trials_` для сравнения наборов и `operating_audit_` для проверки победителя на последнем периоде. `tuning_feasible` показывает соблюдение заданных ограничений на подборе, `feasible` относится к аудиту. Для итогового решения проверьте также `audit_` и `confirmed_features_`. Порог `operating_threshold_` относится к внутренней модели. После обучения своей модели заново откалибруйте порог на её скорах.

### Пример

Используется [таблица из примера](#sequence_data).

```python
policy = ms.OperatingPolicy(max_fpr=.10, min_recall=.20, objective="cost",
    fn_cost="loss", fp_cost=2, review_cost=.5, max_candidates=4)
data = events.assign(loss=events.amount.clip(lower=5))
result = ms.auto_select(data, "fraud", effort="light", policy=policy)
print(result.operating_trials_[["source", "calibration_limit", "fpr", "recall", "feasible", "winner"]])
print(result.operating_threshold_)
print(result.operating_audit_)
print(result.conclusion_)
```

### См. также

[Стоимость ошибок и выбор порога](../COSTS.md)

[Руководство по автоматическому отбору](../AUTO.md)

[allocate_alerts](#allocate_alerts) · [auto_select](#auto_select) · [AutoSelector](#AutoSelector) · [optimize_cutoff](#optimize_cutoff) · [decision_cost](#decision_cost) · [diagnose_drift](#diagnose_drift) · [as_of_split](#as_of_split)

<a id="auto_select"></a>

## auto_select

[К оглавлению](#contents)

**Автоматический отбор**

Автоматически определяет доступные источники и сравнивает наборы по Average Precision на более поздних строках. Аргумент `policy` добавляет отбор по ограничениям на ошибки и стоимости решений.

```python
mifsift.auto_select(data, target, *, effort='medium', schema=None, tabular=True,
    generation='auto', on_unconfirmed='warn', review='auto', split=None,
    builders=None, family_tournament='auto', policy=None, search_mode='adaptive',
    positive_label=None, pair_search='auto')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `data` | `DataFrame \| array-like \| BatchSource` | обязательный | Таблица, массив или источник файла. Для `BatchSource` обучайте через `fit` и применяйте через `transform_batches`. Укажите имя цели среди читаемых полей или передайте согласованный вектор. |
| `target` | `Hashable \| array-like` | обязательный | Имя столбца или одномерный вектор меток без пропусков. Индекс Series должен совпадать с индексом таблицы в том же порядке. |
| `effort` | `str` | `'medium'` | `light` сравнивает MI и ANOVA, простые окна и частоты. `medium` добавляет mRMR, Extra Trees и генерацию взаимодействий. `heavy` расширяет поиск до пар, состояний, фрагментов и двух методов оптимизации набора. Внутри запуска кандидаты сравниваются на одном периоде. На больших таблицах усилие влияет на объём выборки и число горизонтов. |
| `schema` | `mapping \| None` | `None` | Роли полей. При неоднозначности задайте `entity` и `time`, `links` для связей, `events` и `values` для колонок журнала. `sequences` и `symbols` задают массивы прошлых чисел и категорий. `label_available_at` задаёт время разметки. `features` перечисляет исходные кандидаты, `ignore` исключает поля. `{'mode':'table', 'time':'at'}` задаёт таблицу с часами событий без клиентской истории. |
| `tabular` | `bool` | `True` | Включает очистку пустых, постоянных и совпадающих входов. Разрешает формулы и при наличии времени события расстояния до более ранних наблюдений с известной меткой в `medium` и `heavy`. False отключает эти операции. Для работы только с исходными полями с сохранением очистки используйте `generation='off'`. |
| `generation` | `str` | `'auto'` | `'auto'` выбирает семейства по доступным данным и повторяемости сигнала на ранних строках. `'always'` разрешает все подходящие для схемы и усилия семейства, как в 0.10.4. `'off'` оставляет только исходные столбцы, включая отказ от истории и правил. Два явных режима отключают дополнительный подбор компактного набора. Общие проверки времени и памяти сохраняются. |
| `on_unconfirmed` | `str` | `'warn'` | `'warn'` оставляет неподтверждённое непустое предложение с предупреждением. `'raise'` прерывает обучение с ValueError, если нет набора или подтверждённого выигрыша над константой. В обоих случаях окончательная проверка выполняется один раз, после выбора. |
| `review` | `str` | `'auto'` | `'auto'` сравнивает семьи признаков по блокам, предлагает сокращение и отдельно перепроверяет новый сигнал. `'report'` вычисляет диагностику без изменения исходного предложения. `'off'` отключает этот этап. В двух последних режимах сохраняется полный бюджет поиска предыдущей версии. |
| `split` | `AsOfSplit \| None` | `None` | Явный план для входной таблицы в пределах бюджета памяти. Без него работает автоматическая выборка. |
| `builders` | `sequence \| None` | `None` | Целевые метки недоступны генераторам TemporalFeatures и EmbeddingFeatures. Для исходных столбцов задайте schema['features']. Используйте fit_transform для обучающей истории. |
| `family_tournament` | `str` | `'auto'` | `'auto'` сравнивает наборы по семействам генераторов на общих блоках подбора. В heavy при малом числе примеров проверяется устойчивость замены к исключению блоков. `'report'` сохраняет таблицу `family_tournament_` без замены предложения. `'off'` отключает турнир, как в 0.10.7. Явные builders сравниваются и при generation='off'. |
| `policy` | `OperatingPolicy \| None` | `None` | При None остаётся обычный отбор по AP. Для бинарной цели `OperatingPolicy` дополнительно сравнивает наборы по полноте, доле найденной суммы или стоимости с ограничениями на FPR, полноту, число проверок и бюджет расчёта. Передайте цены числами или именами служебных колонок. |
| `search_mode` | `str` | `'adaptive'` | `'adaptive'` позволяет быстро отсеять часть дополнительных наборов при большом поиске heavy. `'full'` сравнивает варианты в пределах бюджета без предварительного отсева. В обоих режимах окончательные оценки и аудит используют полную проверку. |
| `positive_label` | `scalar \| None` | `None` | Явно задаёт событие для бинарной цели на обучающем участке. По умолчанию используется второй из двух отсортированных классов. Сохраняется в positive_label_. |
| `pair_search` | `str` | `'auto'` | `'auto'` сравнивает пары по повторяемому выигрышу на более поздних строках. `'ordered'` пропускает этот предварительный поиск. `'guided'` запрашивает его явно и при редком классе разрешает дополнительно подобрать хвостовые границы и отдельные категории на ранних строках. Результаты видны в pair_report_. |

### Результат

`AutoSelector` — Обученный трансформер с полями `schema_`, `sample_`, `generation_plan_`, `family_tournament_`, `funnel_`, `generated_cleaning_`, `report_`, `audit_`, `selected_features_` и `required_features_`.

### Ограничения FPR, полноты и стоимости

При заданном `policy` смотрите `operating_trials_` для сравнения наборов и `operating_audit_` для проверки победителя на последнем периоде. `tuning_feasible` показывает соблюдение заданных ограничений на подборе, `feasible` относится к аудиту. Для итогового решения проверьте также `audit_` и `confirmed_features_`. Порог `operating_threshold_` относится к внутренней модели. После обучения своей модели заново откалибруйте порог на её скорах.

### Как ограничивается поиск

`pair_report_` сравнивает пары с лучшим одиночным разбиением на более позднем участке поиска. В heavy `nonlinear_report_` показывает устойчивые немонотонные кандидаты. В режиме adaptive `previews_` отражает предварительное сравнение дополнительных вариантов. Оценки этих малых моделей не попадают в итоговый score.

### Смена направления

При review='auto' и сильном развороте бинарного ранжирования на подборе возможна замена набора одним исходным полем с повторяемой пользой. Условие, сравнение AUC и AP и решение указаны в `reversal_`. Это эвристика до аудита. При заданном policy или взвешенной выборке замена отключена.

### Устойчивость и вклад

`stability_` и `stability_blocks_` показывают частоту отбора по блокам. `shadow_report_` оценивает совпадения с шумом на каждом пороге. Выбор кандидатов адаптивен, гарантии FDR здесь нет. `family_loco_` содержит изменения AP при исключении группы, поля или пересмотре свежего сигнала. В `passport_` собраны источники, статистики и вклад финалистов. Лимиты и пропуски отражены в `review_budget_`.

### Как принято решение

`generation_plan_` показывает запуски и пропуски с причинами. `signal_report_` сравнивает одиночные поля и пары на второй части поиска, `selection_checks_` объясняет дополнительные сравнения с компактным набором. Это эвристики подбора. `validation_blocks_` содержит оценки по блокам подбора, `audit_` относится к следующему периоду. Для применения к DataFrame достаточно `required_features_`, массивы сохраняют исходную схему.

### Три этапа очистки

`funnel_` показывает размеры списков. `cleaning_` при включённом `tabular` описывает входы, `input_groups_` показывает выбор источников. В `generated_cleaning_` есть причина, представитель группы и сила связи. Статус `selected` здесь относится к предварительной проверке. Итоговый набор хранится в `selected_features_`.

### Избыточность

`trials_.winner` указывает победителя первичного турнира. После проверки вклада `family_tournament_` сопоставляет исходные поля, семейства генераторов и их сочетания. `winner` показывает рекомендацию, `selected` указывает предложение перед проверкой избыточности. До финального контроля `redundancy_` проверяет его признаки на взаимозаменяемость. `dropped` отмечает исключение, `loss` показывает потерю AP, `worst_block_loss` показывает худшую потерю по временным блокам. Ручной интерфейс — `prune_redundancy`.

### Результат

`report_` содержит ранжирование, `trials_` сравнивает наборы, `steps_` отражает работу по этапам, `generation_` хранит отчёты генераторов. `selected_features_` — замороженное предложение. При слабой проверке оно сохраняется с предупреждением, а `confirmed_features_` пуст. См. `audit_` и `conclusion_`.

### Временной порядок

Строки идут от прошлого к будущему. Массивы содержат только прошлые наблюдения в том же порядке. Опоры геометрии и их метки доступны строго до начала блока. `geometry_` объясняет пропуски проверки. Объект может хранить опоры по классам и недавние исходные события. Защищайте его так же, как входные данные.

### Пример

Используется [таблица из примера](#sequence_data).

```python
result = ms.auto_select(events, "fraud", effort="medium")
print(result.conclusion_)
print(result.generation_plan_)
print(result.family_tournament_[["families", "delta", "winner", "selected"]])
print(result.passport_[["feature","sources","frequency","status","loco"]])
print(result.family_loco_)
print(result.required_features_)
print(result.funnel_)
print(result.selected_features_)
print(result.audit_)
```

### См. также

[Потоковая обработка](../STREAMING.md) · [Подключение и авторизация в S3](../S3.md) · [Файлы](../SOURCES.md) · [Контрольные точки](../CHECKPOINTS.md)

[Руководство по автоматическому отбору](../AUTO.md)

[AutoSelector](#AutoSelector) · [OperatingPolicy](#OperatingPolicy) · [optimize_cutoff](#optimize_cutoff) · [clean_features](#clean_features) · [FeatureGenerator](#FeatureGenerator) · [prune_redundancy](#prune_redundancy) · [Потоковая обработка](#streaming) · [quick_select](#quick_select) · [recommend](#recommend) · [discover_rules](#discover_rules) · [discover_sequences](#discover_sequences) · [discover_states](#discover_states) · [discover_graphs](#discover_graphs) · [DecayFeatures](#DecayFeatures) · [FeaturePlan](#FeaturePlan) · [allocate_alerts](#allocate_alerts)

<a id="AutoSelector"></a>

## AutoSelector

[К оглавлению](#contents)

**Автоматический отбор в Pipeline**

Автоматически определяет доступные источники и сравнивает наборы по Average Precision на более поздних строках. Аргумент `policy` добавляет отбор по ограничениям на ошибки и стоимости решений.

```python
mifsift.AutoSelector(effort='medium', *, schema=None, tabular=True,
    generation='auto', on_unconfirmed='warn', review='auto', split=None,
    builders=None, family_tournament='auto', policy=None, search_mode='adaptive',
    positive_label=None, pair_search='auto')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `effort` | `str` | `'medium'` | `light` сравнивает MI и ANOVA, простые окна и частоты. `medium` добавляет mRMR, Extra Trees и генерацию взаимодействий. `heavy` расширяет поиск до пар, состояний, фрагментов и двух методов оптимизации набора. Внутри запуска кандидаты сравниваются на одном периоде. На больших таблицах усилие влияет на объём выборки и число горизонтов. |
| `schema` | `mapping \| None` | `None` | Роли полей. При неоднозначности задайте `entity` и `time`, `links` для связей, `events` и `values` для колонок журнала. `sequences` и `symbols` задают массивы прошлых чисел и категорий. `label_available_at` задаёт время разметки. `features` перечисляет исходные кандидаты, `ignore` исключает поля. `{'mode':'table', 'time':'at'}` задаёт таблицу с часами событий без клиентской истории. |
| `tabular` | `bool` | `True` | Включает очистку пустых, постоянных и совпадающих входов. Разрешает формулы и при наличии времени события расстояния до более ранних наблюдений с известной меткой в `medium` и `heavy`. False отключает эти операции. Для работы только с исходными полями с сохранением очистки используйте `generation='off'`. |
| `generation` | `str` | `'auto'` | `'auto'` выбирает семейства по доступным данным и повторяемости сигнала на ранних строках. `'always'` разрешает все подходящие для схемы и усилия семейства, как в 0.10.4. `'off'` оставляет только исходные столбцы, включая отказ от истории и правил. Два явных режима отключают дополнительный подбор компактного набора. Общие проверки времени и памяти сохраняются. |
| `on_unconfirmed` | `str` | `'warn'` | `'warn'` оставляет неподтверждённое непустое предложение с предупреждением. `'raise'` прерывает обучение с ValueError, если нет набора или подтверждённого выигрыша над константой. В обоих случаях окончательная проверка выполняется один раз, после выбора. |
| `review` | `str` | `'auto'` | `'auto'` сравнивает семьи признаков по блокам, предлагает сокращение и отдельно перепроверяет новый сигнал. `'report'` вычисляет диагностику без изменения исходного предложения. `'off'` отключает этот этап. В двух последних режимах сохраняется полный бюджет поиска предыдущей версии. |
| `split` | `AsOfSplit \| None` | `None` | Явный план для входной таблицы в пределах бюджета памяти. Без него работает автоматическая выборка. |
| `builders` | `sequence \| None` | `None` | Целевые метки недоступны генераторам TemporalFeatures и EmbeddingFeatures. Для исходных столбцов задайте schema['features']. Используйте fit_transform для обучающей истории. |
| `family_tournament` | `str` | `'auto'` | `'auto'` сравнивает наборы по семействам генераторов на общих блоках подбора. В heavy при малом числе примеров проверяется устойчивость замены к исключению блоков. `'report'` сохраняет таблицу `family_tournament_` без замены предложения. `'off'` отключает турнир, как в 0.10.7. Явные builders сравниваются и при generation='off'. |
| `policy` | `OperatingPolicy \| None` | `None` | При None остаётся обычный отбор по AP. Для бинарной цели `OperatingPolicy` дополнительно сравнивает наборы по полноте, доле найденной суммы или стоимости с ограничениями на FPR, полноту, число проверок и бюджет расчёта. Передайте цены числами или именами служебных колонок. |
| `search_mode` | `str` | `'adaptive'` | `'adaptive'` позволяет быстро отсеять часть дополнительных наборов при большом поиске heavy. `'full'` сравнивает варианты в пределах бюджета без предварительного отсева. В обоих режимах окончательные оценки и аудит используют полную проверку. |
| `positive_label` | `scalar \| None` | `None` | Явно задаёт событие для бинарной цели на обучающем участке. По умолчанию используется второй из двух отсортированных классов. Сохраняется в positive_label_. |
| `pair_search` | `str` | `'auto'` | `'auto'` сравнивает пары по повторяемому выигрышу на более поздних строках. `'ordered'` пропускает этот предварительный поиск. `'guided'` запрашивает его явно и при редком классе разрешает дополнительно подобрать хвостовые границы и отдельные категории на ранних строках. Результаты видны в pair_report_. |

### Результат

`AutoSelector` — Обученный трансформер с полями `schema_`, `sample_`, `generation_plan_`, `family_tournament_`, `funnel_`, `generated_cleaning_`, `report_`, `audit_`, `selected_features_` и `required_features_`.

### Ограничения FPR, полноты и стоимости

При заданном `policy` смотрите `operating_trials_` для сравнения наборов и `operating_audit_` для проверки победителя на последнем периоде. `tuning_feasible` показывает соблюдение заданных ограничений на подборе, `feasible` относится к аудиту. Для итогового решения проверьте также `audit_` и `confirmed_features_`. Порог `operating_threshold_` относится к внутренней модели. После обучения своей модели заново откалибруйте порог на её скорах.

### Как ограничивается поиск

`pair_report_` сравнивает пары с лучшим одиночным разбиением на более позднем участке поиска. В heavy `nonlinear_report_` показывает устойчивые немонотонные кандидаты. В режиме adaptive `previews_` отражает предварительное сравнение дополнительных вариантов. Оценки этих малых моделей не попадают в итоговый score.

### Смена направления

При review='auto' и сильном развороте бинарного ранжирования на подборе возможна замена набора одним исходным полем с повторяемой пользой. Условие, сравнение AUC и AP и решение указаны в `reversal_`. Это эвристика до аудита. При заданном policy или взвешенной выборке замена отключена.

### Устойчивость и вклад

`stability_` и `stability_blocks_` показывают частоту отбора по блокам. `shadow_report_` оценивает совпадения с шумом на каждом пороге. Выбор кандидатов адаптивен, гарантии FDR здесь нет. `family_loco_` содержит изменения AP при исключении группы, поля или пересмотре свежего сигнала. В `passport_` собраны источники, статистики и вклад финалистов. Лимиты и пропуски отражены в `review_budget_`.

### Как принято решение

`generation_plan_` показывает запуски и пропуски с причинами. `signal_report_` сравнивает одиночные поля и пары на второй части поиска, `selection_checks_` объясняет дополнительные сравнения с компактным набором. Это эвристики подбора. `validation_blocks_` содержит оценки по блокам подбора, `audit_` относится к следующему периоду. Для применения к DataFrame достаточно `required_features_`, массивы сохраняют исходную схему.

### Три этапа очистки

`funnel_` показывает размеры списков. `cleaning_` при включённом `tabular` описывает входы, `input_groups_` показывает выбор источников. В `generated_cleaning_` есть причина, представитель группы и сила связи. Статус `selected` здесь относится к предварительной проверке. Итоговый набор хранится в `selected_features_`.

### Избыточность

`trials_.winner` указывает победителя первичного турнира. После проверки вклада `family_tournament_` сопоставляет исходные поля, семейства генераторов и их сочетания. `winner` показывает рекомендацию, `selected` указывает предложение перед проверкой избыточности. До финального контроля `redundancy_` проверяет его признаки на взаимозаменяемость. `dropped` отмечает исключение, `loss` показывает потерю AP, `worst_block_loss` показывает худшую потерю по временным блокам. Ручной интерфейс — `prune_redundancy`.

### Результат

`report_` содержит ранжирование, `trials_` сравнивает наборы, `steps_` отражает работу по этапам, `generation_` хранит отчёты генераторов. `selected_features_` — замороженное предложение. При слабой проверке оно сохраняется с предупреждением, а `confirmed_features_` пуст. См. `audit_` и `conclusion_`.

### Временной порядок

Строки идут от прошлого к будущему. Массивы содержат только прошлые наблюдения в том же порядке. Опоры геометрии и их метки доступны строго до начала блока. `geometry_` объясняет пропуски проверки. Объект может хранить опоры по классам и недавние исходные события. Защищайте его так же, как входные данные.

### Пример

Используется [таблица из примера](#sequence_data).

```python
policy = ms.OperatingPolicy(max_fpr=.10, min_recall=.20)
fs = ms.AutoSelector(effort="light", policy=policy)
X = events.drop(columns="fraud")
fs.fit(X.iloc[:1600], events.fraud.iloc[:1600])
print(fs.operating_audit_)
print(fs.transform(X.iloc[1600:]).head())
```

### См. также

[Руководство по автоматическому отбору](../AUTO.md)

[AutoSelector.fit](#AutoSelector.fit) · [AutoSelector.fit_transform](#AutoSelector.fit_transform) · [AutoSelector.transform](#AutoSelector.transform) · [AutoSelector.transform_batches](#AutoSelector.transform_batches) · [AutoSelector.to_html](#AutoSelector.to_html) · [AutoSelector.set_params](#AutoSelector.set_params) · [AutoSelector.get_params](#AutoSelector.get_params) · [AutoSelector.get_feature_names_out](#AutoSelector.get_feature_names_out) · [AutoSelector.get_metadata_routing](#AutoSelector.get_metadata_routing) · [AutoSelector.set_transform_request](#AutoSelector.set_transform_request) · [AutoSelector.set_output](#AutoSelector.set_output) · [AutoSelector.checkpoint_status](#AutoSelector.checkpoint_status) · [AutoSelector.validate_input](#AutoSelector.validate_input) · [AutoSelector.input_schema_](#AutoSelector.input_schema_) · [AutoSelector.export_plan](#AutoSelector.export_plan) · [auto_select](#auto_select) · [OperatingPolicy](#OperatingPolicy) · [optimize_cutoff](#optimize_cutoff) · [clean_features](#clean_features) · [FeatureGenerator](#FeatureGenerator) · [prune_redundancy](#prune_redundancy) · [Потоковая обработка](#streaming) · [quick_select](#quick_select) · [recommend](#recommend) · [discover_rules](#discover_rules) · [discover_sequences](#discover_sequences) · [discover_states](#discover_states) · [discover_graphs](#discover_graphs) · [DecayFeatures](#DecayFeatures) · [FeaturePlan](#FeaturePlan) · [allocate_alerts](#allocate_alerts)

<a id="AutoSelector.fit"></a>

## AutoSelector.fit

[К оглавлению](#contents)

**Обучение и проверка**

Распознаёт структуру и проверяет ровно один выбранный набор на последнем периоде.

```python
AutoSelector.fit(X, y)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like \| BatchSource` | обязательный | Таблица, массив или источник файла. Для `BatchSource` обучайте через `fit` и применяйте через `transform_batches`. Укажите имя цели среди читаемых полей или передайте согласованный вектор. |
| `y` | `array-like` | обязательный | Метки классификации для строк X. Обязательны при обучении, в том числе в `fit_transform`. |

### Результат

`AutoSelector` — Обученный трансформер с полями `schema_`, `sample_`, `generation_plan_`, `family_tournament_`, `funnel_`, `generated_cleaning_`, `report_`, `audit_`, `selected_features_` и `required_features_`.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.AutoSelector(effort="light")
fs.fit(X.iloc[:1600], y.iloc[:1600])
print(fs.steps_)
```

### См. также

[Потоковая обработка](../STREAMING.md) · [Подключение и авторизация в S3](../S3.md) · [Файлы](../SOURCES.md) · [Контрольные точки](../CHECKPOINTS.md)

[Руководство по автоматическому отбору](../AUTO.md)

[AutoSelector](#AutoSelector) · [auto_select](#auto_select)

<a id="AutoSelector.fit_transform"></a>

## AutoSelector.fit_transform

[К оглавлению](#contents)

**Обучение и применение**

Для оценки всей процедуры оставьте отдельный тестовый период.

```python
AutoSelector.fit_transform(X, y=None, **fit_params)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Двумерная матрица признаков без цели. Для DataFrame используйте исходные имена, для плотного NumPy-массива — позиции от нуля. |
| `y` | `array-like` | `None` | Метки классификации для строк X. Обязательны при обучении, в том числе в `fit_transform`. |
| `**fit_params` | `keyword arguments` | `—` | Именованные аргументы `fit`, например `groups` или `baseline`, с длиной текущей обучающей части. |

### Результат

`DataFrame` — Выбранные столбцы обучающей части в исходном порядке строк.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.AutoSelector(effort="light")
print(fs.fit_transform(X, y).head())
```

### См. также

[Руководство по автоматическому отбору](../AUTO.md)

[AutoSelector](#AutoSelector) · [auto_select](#auto_select)

<a id="AutoSelector.transform"></a>

## AutoSelector.transform

[К оглавлению](#contents)

**Перенос на другой период**

Воспроизводит выбранные формулы без меток, повторного поиска и изменения состояния.

```python
AutoSelector.transform(X, *, context=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Двумерная матрица признаков без цели. Для DataFrame используйте исходные имена, для плотного NumPy-массива — позиции от нуля. |
| `context` | `DataFrame \| None` | `None` | Предыстория в порядке времени, заканчивающаяся строго раньше первой строки X. При её отсутствии генератор для нового периода использует сохранённый конец истории без меток. |

### Результат

`DataFrame` — Типы и пропуски выбранных исходных полей сохранены. Генераторы могут вернуть пропуски для коротких историй.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.AutoSelector(effort="light")
fs.fit(X.iloc[:1600], y.iloc[:1600])
print(fs.transform(X.iloc[1600:]).head())
```

### См. также

[Руководство по автоматическому отбору](../AUTO.md)

[AutoSelector](#AutoSelector) · [auto_select](#auto_select)

<a id="AutoSelector.transform_batches"></a>

## AutoSelector.transform_batches

[К оглавлению](#contents)

**Применение порциями**

В пределах вызова автоматически обновляет контекст. Не разделяет одновременные события.

[Пример с файлами](#streaming) · [Состояние обработки](#AutoSelector.checkpoint_status)

```python
AutoSelector.transform_batches(X, *, context=None, batch_size=32768,
    checkpoint=None, resume=False)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like \| BatchSource \| iterator \| callable` | обязательный | Таблица, массив, источник, итератор порций или функция без аргументов, возвращающая порции. Передайте все исходные поля, необходимые для выбранных формул. Метки не нужны. |
| `context` | `DataFrame \| None` | `None` | Предыстория в порядке времени, заканчивающаяся строго раньше первой строки X. При её отсутствии генератор для нового периода использует сохранённый конец истории без меток. |
| `batch_size` | `int` | `32768` | Желаемый размер порции. Для одновременных событий и ограниченной памяти границы корректируются. |
| `checkpoint` | `str \| Path \| None` | `None` | Локальная SQLite для курсора и истории. Код фиксирует полностью обработанную группу до выдачи результата. |
| `resume` | `bool` | `False` | Для продолжения передайте True, исходную модель и ещё не обработанные строки. Вручную указывать context при этом нельзя. |

### Результат

`iterator` — Порции DataFrame в исходном порядке.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.AutoSelector(effort="light")
fs.fit(X.iloc[:1600], y.iloc[:1600])
for part in fs.transform_batches(X.iloc[1600:], batch_size=256):
    print(part.shape)
```

### См. также

[Потоковая обработка](../STREAMING.md) · [Подключение и авторизация в S3](../S3.md) · [Файлы](../SOURCES.md) · [Контрольные точки](../CHECKPOINTS.md)

[Руководство по автоматическому отбору](../AUTO.md)

[AutoSelector](#AutoSelector) · [auto_select](#auto_select)

<a id="AutoSelector.to_html"></a>

## AutoSelector.to_html

[К оглавлению](#contents)

**Отчёт об отборе**

Формирует автономный отчёт с решением, сравнением вариантов и диагностикой.

```python
AutoSelector.to_html(path=None, *, contributions=None, costs=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `path` | `str \| Path \| None` | `None` | Путь для автономного HTML. Если путь не указан, возвращается строка разметки. |
| `contributions` | `DataFrame \| None` | `None` | Внешняя оценка вклада из audit_contributions. |
| `costs` | `mapping \| None` | `None` | Стоимость каждого заданного финалиста в микросекундах на строку. |

### Результат

`str | Path` — Содержимое или путь к файлу. Возможно присутствие имён и значений категорий.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.AutoSelector(effort="light")
fs.fit(X.iloc[:1600], y.iloc[:1600])
print(len(fs.to_html()))
```

### См. также

[Руководство по автоматическому отбору](../AUTO.md)

[AutoSelector](#AutoSelector) · [auto_select](#auto_select)

<a id="AutoSelector.set_params"></a>

## AutoSelector.set_params

[К оглавлению](#contents)

**Изменение настроек**

Обучите трансформер заново после изменения параметров.

```python
AutoSelector.set_params(**params)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `**params` | `keyword arguments` | `—` | Имена и новые значения параметров конструктора. Изменения учитываются при следующем обучении. |

### Результат

`AutoSelector` — Этот же объект.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.AutoSelector(effort="light")
print(fs.set_params(effort="medium"))
```

### См. также

[Руководство по автоматическому отбору](../AUTO.md)

[AutoSelector](#AutoSelector) · [auto_select](#auto_select)

<a id="AutoSelector.get_params"></a>

## AutoSelector.get_params

[К оглавлению](#contents)

**Настройки**

Возвращает параметры конструктора.

```python
AutoSelector.get_params(deep=True)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `deep` | `bool` | `True` | Включить также параметры вложенных оценщиков, если они присутствуют. |

### Результат

`dict` — Усилие, схема, режимы генерации и реакция на неподтверждённый итог.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.AutoSelector(effort="light")
print(fs.get_params())
```

### См. также

[Руководство по автоматическому отбору](../AUTO.md)

[AutoSelector](#AutoSelector) · [auto_select](#auto_select)

<a id="AutoSelector.get_feature_names_out"></a>

## AutoSelector.get_feature_names_out

[К оглавлению](#contents)

**Имена полученных признаков**

Имена вычисляемых признаков в порядке выходной матрицы. Одному исходному столбцу могут соответствовать несколько имён.

```python
AutoSelector.get_feature_names_out(input_features=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `input_features` | `array-like \| None` | `None` | Имена исходных столбцов в порядке обучения. При наличии `feature_names_in_` должны совпадать с ним. Для массива без имён формируются `x0`, `x1` и далее. |

### Результат

`ndarray` — Имена столбцов результата `transform`.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.AutoSelector(effort="light")
fs.fit(X, y)
print(fs.get_feature_names_out())
```

### См. также

[Руководство по автоматическому отбору](../AUTO.md)

[AutoSelector](#AutoSelector) · [auto_select](#auto_select)

<a id="AutoSelector.get_metadata_routing"></a>

## AutoSelector.get_metadata_routing

[К оглавлению](#contents)

**Правила передачи контекста**

Описывает, какие дополнительные параметры запрашивает оценщик у конвейера scikit-learn.

```python
AutoSelector.get_metadata_routing()
```

### Результат

`MetadataRequest` — Метаданные маршрутизации без самих строк истории.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.AutoSelector(effort="light")
print(fs.get_metadata_routing())
```

### См. также

[Руководство по автоматическому отбору](../AUTO.md)

[AutoSelector](#AutoSelector) · [auto_select](#auto_select)

<a id="AutoSelector.set_transform_request"></a>

## AutoSelector.set_transform_request

[К оглавлению](#contents)

**Запрос предыстории через маршрутизацию**

Настраивает передачу `context` внешним оценщиком. Для вызова `fs.transform(X, context=...)` напрямую маршрутизация не требуется.

```python
AutoSelector.set_transform_request(*, context='$UNCHANGED$')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `context` | `bool \| str \| None` | `'$UNCHANGED$'` | Запрос метаданных scikit-learn при включённой маршрутизации. True запрашивает параметр, строка задаёт псевдоним. |

### Результат

`AutoSelector` — Объект с обновлёнными запросами метаданных.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.AutoSelector(effort="light")
from sklearn import config_context
with config_context(enable_metadata_routing=True):
    fs.set_transform_request(context=True)
    print(fs.get_metadata_routing())
```

### См. также

[Руководство по автоматическому отбору](../AUTO.md)

[AutoSelector](#AutoSelector) · [auto_select](#auto_select)

<a id="AutoSelector.set_output"></a>

## AutoSelector.set_output

[К оглавлению](#contents)

**Формат выхода трансформера**

Унаследованная настройка упаковки выходных данных scikit-learn.

```python
AutoSelector.set_output(*, transform=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `transform` | `str \| None` | `None` | `default` сохраняет стандартный вывод, `pandas` запрашивает DataFrame. `None` оставляет прежнюю настройку. Для `polars` нужна поддержка соответствующей версии scikit-learn и установленный Polars. |

### Результат

`AutoSelector` — Оценщик с выбранным форматом преобразования.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.AutoSelector(effort="light")
fs.set_output(transform='pandas')
print(fs.fit_transform(X, y).columns)
```

### См. также

[Руководство по автоматическому отбору](../AUTO.md)

[AutoSelector](#AutoSelector) · [auto_select](#auto_select)

<a id="AutoSelector.checkpoint_status"></a>

## AutoSelector.checkpoint_status

[К оглавлению](#contents)

**Прогресс обработки**

Читает состояние порционного расчёта для обученного объекта.

```python
AutoSelector.checkpoint_status(path)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `path` | `str \| Path` | обязательный | Локальная контрольная точка того же обученного объекта. |

### Результат

`dict` — `rows` и `batches` показывают готовый префикс. `completed` означает исчерпание входа. `last_time_ns` хранит последнюю границу времени, `history_rows` показывает размер сохранённой истории.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.AutoSelector(effort="light")
fs.fit(X.iloc[:1600], y.iloc[:1600])
from pathlib import Path
from tempfile import TemporaryDirectory
with TemporaryDirectory() as folder:
    db = Path(folder) / "cursor.sqlite"
    for part in fs.transform_batches(X.iloc[1600:], checkpoint=db):
        print(len(part))
    print(fs.checkpoint_status(db))
```

### См. также

[Потоковая обработка](../STREAMING.md) · [Подключение и авторизация в S3](../S3.md) · [Файлы](../SOURCES.md) · [Контрольные точки](../CHECKPOINTS.md)

[Руководство по автоматическому отбору](../AUTO.md)

[AutoSelector.transform_batches](#AutoSelector.transform_batches) · [AutoSelector](#AutoSelector)

<a id="allocate_alerts"></a>

## allocate_alerts

[К оглавлению](#contents)

**Распределение ограниченной очереди**

Выбирает объекты по убыванию скора среди уже доступных строк. Совмещает ограничения на число, долю срабатываний и консервативный предел FPR. Действует самое строгое ограничение.

```python
mifsift.allocate_alerts(score, *, max_alerts=None, max_alert_rate=None,
    max_fpr=None, max_prevalence=None, threshold=-inf, groups=None,
    tie_breaker=None, return_mask=False)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `score` | `array-like` | обязательный | Конечные действительные скоры. Чем выше, тем выше приоритет. |
| `max_alerts` | `int \| mapping \| None` | `None` | Число мест на каждую группу или словарь со всеми наблюдаемыми ключами. Ноль полностью отключает проверки. |
| `max_alert_rate` | `float \| None` | `None` | Максимальная доля всех строк группы, включая не прошедшие порог, от 0 до 1. Число мест округляется вниз. |
| `max_fpr` | `float \| None` | `None` | От 0 до 1. Требует max_prevalence. Ограничение для невзвешенных долей в каждой полной группе, без использования меток. |
| `max_prevalence` | `float \| None` | `None` | Заранее обоснованная верхняя граница фактической доли событий в каждой группе, от 0 включительно до 1 исключительно. Средняя доля в прошлом сама по себе этого не гарантирует. |
| `threshold` | `float` | `-inf` | Нижняя граница допуска включительно. При +inf проверки отключены. |
| `groups` | `array-like \| None` | `None` | Метки групп очереди без пропусков. Один бюджет на всю переданную таблицу при None. |
| `tie_breaker` | `array-like \| None` | `None` | Дополнительный ключ без пропусков, уникальный внутри группы при равном скоре. Меньший ключ получает место первым. |
| `return_mask` | `bool` | `False` | Вернуть только решения. В едином пуле без вторичного ключа используется частичное упорядочивание без расчёта всех рангов. |

### Результат

`DataFrame или Series[bool]` — Индекс сохраняется. `alert` означает допуск, `eligible` означает прохождение порога. `rank` начинается с 1. `tie_size` содержит размер совпадения, `limit` показывает число мест в группе. `reason` объясняет выбор. Если включён предел FPR, `min_negatives` показывает минимальное число отрицательных исходов по условию, `fpr_bound` верхнюю границу при выполнении условия. При `return_mask=True` остаётся только булева серия alert.

### Равные скоры

Если совпадение не помещается, весь блок получает boundary_tie. Более низкие скоры не занимают освободившиеся места. Заранее заданный независимый ключ разрешает совпадения по возрастанию.

### Когда применять

Внутри одной группы вся очередь должна быть доступна до принятия решения. Использовать оставшуюся часть дня для оценки утренней операции нельзя. Ограничение количества не гарантирует заданный FPR.

### Консервативный предел

Пусть n строк содержат не более floor(n × max_prevalence) положительных исходов. Тогда отрицательных не меньше N = n − floor(n × max_prevalence). Ложных срабатываний не больше размера очереди. При max_fpr < 1 достаточно ограничить очередь числом floor(N × max_fpr). Если доля событий в группе превысит заявленный предел, гарантия теряется.

### Пример

Используется [таблица из примера](#data).

```python
s = pd.Series([.9, .8, .8, .5], index=list("abcd"))
r = ms.allocate_alerts(s, max_alerts=2, threshold=.6)
assert r.alert.tolist() == [True, False, False, False]
print(r)
key = [1, 3, 2, 4]
pick = ms.allocate_alerts(s, max_alerts=2, tie_breaker=key, return_mask=True)
assert s.index[pick].tolist() == ["a", "c"]
guard = ms.allocate_alerts(range(1000), max_fpr=.01, max_prevalence=.1)
assert guard.alert.sum() == 9 and guard.min_negatives.iat[0] == 900
```

### См. также

[optimize_cutoff](#optimize_cutoff) · [decision_cost](#decision_cost) · [compare_alerts](#compare_alerts) · [OperatingPolicy](#OperatingPolicy)

<a id="DecayFeatures"></a>

## DecayFeatures

[К оглавлению](#contents)

**История с экспоненциальным затуханием**

Считает статистики прошлых значений отдельно для каждого ключа. Вес события равен 2 в степени −возраст/период полураспада. Возраст измеряется по времени события.

```python
mifsift.DecayFeatures(entity, time, values, *, half_lives=('1h', '1d'),
    statistics=('mass', 'mean', 'std', 'zscore'), decision_time=None,
    available_at=None, prefix='decay')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `entity` | `name \| sequence` | обязательный | Одна колонка или составной ключ, например клиент и канал. Пропуски ключа запрещены. |
| `time` | `name` | обязательный | Время события. По умолчанию также время принятия решения. |
| `values` | `name \| sequence` | обязательный | Числовые значения. Пропуски не меняют историю этого поля. |
| `half_lives` | `duration \| sequence` | `('1h', '1d')` | Различные положительные интервалы реального времени с единицей, например ['15min', '1d']. |
| `statistics` | `sequence[str]` | `('mass', 'mean', 'std', 'zscore')` | mass — сумма весов, sum — взвешенная сумма, mean — среднее, std — стандартное отклонение без поправки, effective_n — квадрат суммы весов, делённый на сумму квадратов. delta, ratio и zscore сравнивают текущую величину с историей. Деление на ноль даёт NaN. |
| `decision_time` | `name \| None` | `None` | Время расчёта, не раньше времени события. Все даты должны быть согласованы по наличию часового пояса. |
| `available_at` | `name \| None` | `None` | Момент фактической доступности значений операции. NaT означает, что событие не станет доступно. |
| `prefix` | `str` | `'decay'` | Непустое начало имён выходных столбцов. |

### Результат

`DecayFeatures` — Трансформер scikit-learn без таргета. После обучения в report_ видны формулы и признак использования текущего значения. Сводка state_summary_ показывает число накопленных ключей, отложенных событий и последнюю границу времени.

### Условие видимости

Каждая строка представляет одно неизменяемое событие. История учитывает его строго после времени решения и публикации. Одновременные строки не видят друг друга. Для текущих отклонений значение самой операции может быть известно к моменту решения включительно.

### Память

Хранятся моменты для каждого ключа, значения и периода плюс очередь задержанных событий. Объём зависит от числа ключей и задержки. При распределении по частям держите полную историю ключа в одной части. Для версий событий используйте TemporalFeatures.

### Пропуски

Нечисловые значения требуют предварительной обработки. NaN и бесконечности не пополняют историю. При пустой истории масса и сумма равны нулю, остальные статистики не определены. При долгом простое масса может численно обратиться в ноль, относительные моменты сохраняются.

### Пример

Используется [таблица из примера](#data).

```python
events = pd.DataFrame({
    "client": [1, 1, 1, 1],
    "at": pd.to_datetime(["2025-01-01 09:00", "2025-01-01 10:00",
                          "2025-01-01 10:00", "2025-01-01 11:00"]),
    "amount": [10., 20., 30., 7.],
})
decay = ms.DecayFeatures("client", "at", "amount", half_lives=["1h"],
                         statistics=["mass", "mean", "delta"])
out = decay.fit_transform(events)
print(out)
assert out.iloc[1, 0] == out.iloc[2, 0] == .5
assert out.iloc[1, 1] == out.iloc[2, 1] == 10
```

### См. также

[DecayFeatures.save_checkpoint](#DecayFeatures.save_checkpoint) · [DecayFeatures.load_checkpoint](#DecayFeatures.load_checkpoint) · [DecayFeatures.fit](#DecayFeatures.fit) · [DecayFeatures.fit_batches](#DecayFeatures.fit_batches) · [DecayFeatures.partial_fit](#DecayFeatures.partial_fit) · [DecayFeatures.partial_fit_transform](#DecayFeatures.partial_fit_transform) · [DecayFeatures.fit_transform](#DecayFeatures.fit_transform) · [DecayFeatures.transform](#DecayFeatures.transform) · [DecayFeatures.transform_batches](#DecayFeatures.transform_batches) · [DecayFeatures.get_feature_names_out](#DecayFeatures.get_feature_names_out) · [DecayFeatures.get_params](#DecayFeatures.get_params) · [DecayFeatures.set_params](#DecayFeatures.set_params) · [DecayFeatures.get_metadata_routing](#DecayFeatures.get_metadata_routing) · [DecayFeatures.set_output](#DecayFeatures.set_output) · [TemporalFeatures](#TemporalFeatures) · [auto_select](#auto_select)

<a id="DecayFeatures.save_checkpoint"></a>

## DecayFeatures.save_checkpoint

[К оглавлению](#contents)

**Сохранить историю и позицию потока**

Записывает активные профили и ещё не видимые события в новый локальный файл с контрольной суммой. Выберите позицию следующей необработанной записи. Сохраняйте между порциями в единственном обработчике.

```python
DecayFeatures.save_checkpoint(path, *, position)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `path` | `str \| Path` | обязательный | Локальный путь к новому файлу при записи или готовому снимку при чтении. |
| `position` | `str \| int` | обязательный | Непустая строка или неотрицательное целое число, обозначающее следующую позицию источника. Тип имеет значение. При восстановлении нужна точная копия. |

### Результат

`DecayFeatures` — Результат соответствует настройкам объекта DecayFeatures.

### Пример

Используется [таблица из примера](#data).

```python
events = pd.DataFrame({
    "client": [1, 1, 1, 1],
    "at": pd.to_datetime(["2025-01-01 09:00", "2025-01-01 10:00",
                          "2025-01-01 10:00", "2025-01-01 11:00"]),
    "amount": [10., 20., 30., 7.],
})
decay = ms.DecayFeatures("client", "at", "amount", half_lives=["1h"],
                         statistics=["mass", "mean", "delta"])
from pathlib import Path
from tempfile import TemporaryDirectory
with TemporaryDirectory() as work:
    path = Path(work) / "history.jsonl"
    decay.fit(events[:2]).save_checkpoint(path, position=2)
    assert path.is_file()
    print(decay.state_summary_)
```

### См. также

[DecayFeatures](#DecayFeatures)

<a id="DecayFeatures.load_checkpoint"></a>

## DecayFeatures.load_checkpoint

[К оглавлению](#contents)

**Восстановить историю с заданной позиции**

Заменяет историю только после проверки конфигурации, позиции, структуры записей и контрольной суммы. Применяйте к доверенному локальному снимку. Приложение само перемещает источник к следующей порции.

```python
DecayFeatures.load_checkpoint(path, *, position)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `path` | `str \| Path` | обязательный | Локальный путь к новому файлу при записи или готовому снимку при чтении. |
| `position` | `str \| int` | обязательный | Непустая строка или неотрицательное целое число, обозначающее следующую позицию источника. Тип имеет значение. При восстановлении нужна точная копия. |

### Результат

`DecayFeatures` — Результат соответствует настройкам объекта DecayFeatures.

### Пример

Используется [таблица из примера](#data).

```python
events = pd.DataFrame({
    "client": [1, 1, 1, 1],
    "at": pd.to_datetime(["2025-01-01 09:00", "2025-01-01 10:00",
                          "2025-01-01 10:00", "2025-01-01 11:00"]),
    "amount": [10., 20., 30., 7.],
})
decay = ms.DecayFeatures("client", "at", "amount", half_lives=["1h"],
                         statistics=["mass", "mean", "delta"])
from pathlib import Path
from tempfile import TemporaryDirectory
from sklearn.base import clone
with TemporaryDirectory() as work:
    path = Path(work) / "history.jsonl"
    decay.fit(events[:2]).save_checkpoint(path, position="partition-a/2")
    resumed = clone(decay).load_checkpoint(path, position="partition-a/2")
    out = resumed.partial_fit_transform(events[2:])
    pd.testing.assert_frame_equal(out, decay.transform(events[2:]), check_exact=True)
```

### См. также

[DecayFeatures](#DecayFeatures)

<a id="DecayFeatures.fit"></a>

## DecayFeatures.fit

[К оглавлению](#contents)

**Зафиксировать историю**

Запоминает состояние на последней строке по времени. Не материализует тренировочную таблицу.

```python
DecayFeatures.fit(X, y=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame` | обязательный | Ключи, даты и значения с уникальными именами. Последовательность порций должна быть хронологической. |
| `y` | `ignored` | `None` | Не используется. Расчёт зависит только от доступной истории. |

### Результат

`DecayFeatures` — Результат соответствует настройкам объекта DecayFeatures.

### Пример

Используется [таблица из примера](#data).

```python
events = pd.DataFrame({
    "client": [1, 1, 1, 1],
    "at": pd.to_datetime(["2025-01-01 09:00", "2025-01-01 10:00",
                          "2025-01-01 10:00", "2025-01-01 11:00"]),
    "amount": [10., 20., 30., 7.],
})
decay = ms.DecayFeatures("client", "at", "amount", half_lives=["1h"],
                         statistics=["mass", "mean", "delta"])
decay.fit(events)
print(decay.state_summary_)
```

### См. также

[DecayFeatures](#DecayFeatures)

<a id="DecayFeatures.fit_batches"></a>

## DecayFeatures.fit_batches

[К оглавлению](#contents)

**Обучить на порциях**

Начинает с пустой истории. Проходит по порциям в порядке времени. Один момент может встретиться на обеих сторонах границы.

```python
DecayFeatures.fit_batches(X)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| iterable[DataFrame]` | обязательный | Ключи, даты и значения с уникальными именами. Последовательность порций должна быть хронологической. |

### Результат

`DecayFeatures` — Результат соответствует настройкам объекта DecayFeatures.

### Пример

Используется [таблица из примера](#data).

```python
events = pd.DataFrame({
    "client": [1, 1, 1, 1],
    "at": pd.to_datetime(["2025-01-01 09:00", "2025-01-01 10:00",
                          "2025-01-01 10:00", "2025-01-01 11:00"]),
    "amount": [10., 20., 30., 7.],
})
decay = ms.DecayFeatures("client", "at", "amount", half_lives=["1h"],
                         statistics=["mass", "mean", "delta"])
decay.fit_batches([events[:2], events[2:]])
print(decay.state_summary_)
```

### См. также

[DecayFeatures](#DecayFeatures)

<a id="DecayFeatures.partial_fit"></a>

## DecayFeatures.partial_fit

[К оглавлению](#contents)

**Продолжить сохранённую историю**

Добавляет порцию в обученное состояние. При ошибке исходная история сохраняется. После изменения параметров начните с fit.

```python
DecayFeatures.partial_fit(X, y=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame` | обязательный | Ключи, даты и значения с уникальными именами. Последовательность порций должна быть хронологической. |
| `y` | `ignored` | `None` | Не используется. Расчёт зависит только от доступной истории. |

### Результат

`DecayFeatures` — Результат соответствует настройкам объекта DecayFeatures.

### Пример

Используется [таблица из примера](#data).

```python
events = pd.DataFrame({
    "client": [1, 1, 1, 1],
    "at": pd.to_datetime(["2025-01-01 09:00", "2025-01-01 10:00",
                          "2025-01-01 10:00", "2025-01-01 11:00"]),
    "amount": [10., 20., 30., 7.],
})
decay = ms.DecayFeatures("client", "at", "amount", half_lives=["1h"],
                         statistics=["mass", "mean", "delta"])
decay.fit(events[:2]).partial_fit(events[2:])
print(decay.state_summary_)
```

### См. также

[DecayFeatures](#DecayFeatures)

<a id="DecayFeatures.partial_fit_transform"></a>

## DecayFeatures.partial_fit_transform

[К оглавлению](#contents)

**Рассчитать и продвинуть историю**

Начинает с сохранённой истории или с пустой при первом вызове. После успешного расчёта признаки и новое состояние соответствуют одной порции. Не добавляйте эту порцию повторно. Один объект должен обновлять один обработчик.

```python
DecayFeatures.partial_fit_transform(X, y=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame` | обязательный | Ключи, даты и значения с уникальными именами. Последовательность порций должна быть хронологической. |
| `y` | `ignored` | `None` | Не используется. Расчёт зависит только от доступной истории. |

### Результат

`DataFrame` — Результат соответствует настройкам объекта DecayFeatures.

### Пример

Используется [таблица из примера](#data).

```python
events = pd.DataFrame({
    "client": [1, 1, 1, 1],
    "at": pd.to_datetime(["2025-01-01 09:00", "2025-01-01 10:00",
                          "2025-01-01 10:00", "2025-01-01 11:00"]),
    "amount": [10., 20., 30., 7.],
})
decay = ms.DecayFeatures("client", "at", "amount", half_lives=["1h"],
                         statistics=["mass", "mean", "delta"])
print(decay.partial_fit_transform(events[:2]))
print(decay.partial_fit_transform(events[2:]))
```

### См. также

[DecayFeatures](#DecayFeatures)

<a id="DecayFeatures.fit_transform"></a>

## DecayFeatures.fit_transform

[К оглавлению](#contents)

**Получить обучающие признаки**

Формирует признаки до добавления текущей операции в историю. Внутри таблицы допускается сортировка с возвратом к исходному порядку.

```python
DecayFeatures.fit_transform(X, y=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame` | обязательный | Ключи, даты и значения с уникальными именами. Последовательность порций должна быть хронологической. |
| `y` | `ignored` | `None` | Не используется. Расчёт зависит только от доступной истории. |

### Результат

`DataFrame` — Результат соответствует настройкам объекта DecayFeatures.

### Пример

Используется [таблица из примера](#data).

```python
events = pd.DataFrame({
    "client": [1, 1, 1, 1],
    "at": pd.to_datetime(["2025-01-01 09:00", "2025-01-01 10:00",
                          "2025-01-01 10:00", "2025-01-01 11:00"]),
    "amount": [10., 20., 30., 7.],
})
decay = ms.DecayFeatures("client", "at", "amount", half_lives=["1h"],
                         statistics=["mass", "mean", "delta"])
print(decay.fit_transform(events))
```

### См. также

[DecayFeatures](#DecayFeatures)

<a id="DecayFeatures.transform"></a>

## DecayFeatures.transform

[К оглавлению](#contents)

**Применить к следующему отрезку**

Учитывает более ранние события из входной порции. Сохранённая история не меняется. Для последовательных порций передайте их в один transform_batches.

```python
DecayFeatures.transform(X)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame` | обязательный | Ключи, даты и значения с уникальными именами. Последовательность порций должна быть хронологической. |

### Результат

`DataFrame` — Результат соответствует настройкам объекта DecayFeatures.

### Пример

Используется [таблица из примера](#data).

```python
events = pd.DataFrame({
    "client": [1, 1, 1, 1],
    "at": pd.to_datetime(["2025-01-01 09:00", "2025-01-01 10:00",
                          "2025-01-01 10:00", "2025-01-01 11:00"]),
    "amount": [10., 20., 30., 7.],
})
decay = ms.DecayFeatures("client", "at", "amount", half_lives=["1h"],
                         statistics=["mass", "mean", "delta"])
decay.fit(events[:1])
print(decay.transform(events[1:]))
```

### См. также

[DecayFeatures](#DecayFeatures)

<a id="DecayFeatures.transform_batches"></a>

## DecayFeatures.transform_batches

[К оглавлению](#contents)

**Применить к потоку**

Порции используют общую рабочую копию истории до конца итератора. Новый вызов снова начинается с сохранённой границы.

```python
DecayFeatures.transform_batches(X)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| iterable[DataFrame]` | обязательный | Ключи, даты и значения с уникальными именами. Последовательность порций должна быть хронологической. |

### Результат

`iterator[DataFrame]` — Результат соответствует настройкам объекта DecayFeatures.

### Пример

Используется [таблица из примера](#data).

```python
events = pd.DataFrame({
    "client": [1, 1, 1, 1],
    "at": pd.to_datetime(["2025-01-01 09:00", "2025-01-01 10:00",
                          "2025-01-01 10:00", "2025-01-01 11:00"]),
    "amount": [10., 20., 30., 7.],
})
decay = ms.DecayFeatures("client", "at", "amount", half_lives=["1h"],
                         statistics=["mass", "mean", "delta"])
decay.fit(events[:1])
print(pd.concat(decay.transform_batches([events[1:2],events[2:]])))
```

### См. также

[DecayFeatures](#DecayFeatures)

<a id="DecayFeatures.get_feature_names_out"></a>

## DecayFeatures.get_feature_names_out

[К оглавлению](#contents)

**Имена статистик**

Показывает порядок столбцов после обучения.

```python
DecayFeatures.get_feature_names_out(input_features=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `input_features` | `array-like \| None` | `None` | Аргумент совместимости со scikit-learn. Имена определяются параметрами трансформера. |

### Результат

`ndarray` — Результат соответствует настройкам объекта DecayFeatures.

### Пример

Используется [таблица из примера](#data).

```python
events = pd.DataFrame({
    "client": [1, 1, 1, 1],
    "at": pd.to_datetime(["2025-01-01 09:00", "2025-01-01 10:00",
                          "2025-01-01 10:00", "2025-01-01 11:00"]),
    "amount": [10., 20., 30., 7.],
})
decay = ms.DecayFeatures("client", "at", "amount", half_lives=["1h"],
                         statistics=["mass", "mean", "delta"])
print(decay.fit(events).get_feature_names_out())
```

### См. также

[DecayFeatures](#DecayFeatures)

<a id="DecayFeatures.get_params"></a>

## DecayFeatures.get_params

[К оглавлению](#contents)

**Параметры истории**

Возвращает параметры конструктора без накопленных значений.

```python
DecayFeatures.get_params(deep=True)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `deep` | `bool` | `True` | Включить также параметры вложенных оценщиков, если они присутствуют. |

### Результат

`dict` — Результат соответствует настройкам объекта DecayFeatures.

### Пример

Используется [таблица из примера](#data).

```python
events = pd.DataFrame({
    "client": [1, 1, 1, 1],
    "at": pd.to_datetime(["2025-01-01 09:00", "2025-01-01 10:00",
                          "2025-01-01 10:00", "2025-01-01 11:00"]),
    "amount": [10., 20., 30., 7.],
})
decay = ms.DecayFeatures("client", "at", "amount", half_lives=["1h"],
                         statistics=["mass", "mean", "delta"])
print(decay.get_params())
```

### См. также

[DecayFeatures](#DecayFeatures)

<a id="DecayFeatures.set_params"></a>

## DecayFeatures.set_params

[К оглавлению](#contents)

**Изменить параметры истории**

После изменения параметров необходимо новое обучение.

```python
DecayFeatures.set_params(**params)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `**params` | `keyword arguments` | `—` | Имена и новые значения параметров конструктора. Изменения учитываются при следующем обучении. |

### Результат

`DecayFeatures` — Результат соответствует настройкам объекта DecayFeatures.

### Пример

Используется [таблица из примера](#data).

```python
events = pd.DataFrame({
    "client": [1, 1, 1, 1],
    "at": pd.to_datetime(["2025-01-01 09:00", "2025-01-01 10:00",
                          "2025-01-01 10:00", "2025-01-01 11:00"]),
    "amount": [10., 20., 30., 7.],
})
decay = ms.DecayFeatures("client", "at", "amount", half_lives=["1h"],
                         statistics=["mass", "mean", "delta"])
print(decay.set_params(half_lives=['2h']).fit_transform(events))
```

### См. также

[DecayFeatures](#DecayFeatures)

<a id="DecayFeatures.get_metadata_routing"></a>

## DecayFeatures.get_metadata_routing

[К оглавлению](#contents)

**Маршрутизация метаданных**

Показывает запросы дополнительных данных в Pipeline.

```python
DecayFeatures.get_metadata_routing()
```

### Результат

`MetadataRequest` — Результат соответствует настройкам объекта DecayFeatures.

### Пример

Используется [таблица из примера](#data).

```python
events = pd.DataFrame({
    "client": [1, 1, 1, 1],
    "at": pd.to_datetime(["2025-01-01 09:00", "2025-01-01 10:00",
                          "2025-01-01 10:00", "2025-01-01 11:00"]),
    "amount": [10., 20., 30., 7.],
})
decay = ms.DecayFeatures("client", "at", "amount", half_lives=["1h"],
                         statistics=["mass", "mean", "delta"])
print(decay.get_metadata_routing())
```

### См. также

[DecayFeatures](#DecayFeatures)

<a id="DecayFeatures.set_output"></a>

## DecayFeatures.set_output

[К оглавлению](#contents)

**Формат выхода**

Для встраивания в Pipeline с именованными колонками используйте pandas.

```python
DecayFeatures.set_output(*, transform=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `transform` | `str \| None` | `None` | `default` сохраняет стандартный вывод, `pandas` запрашивает DataFrame. `None` оставляет прежнюю настройку. Для `polars` нужна поддержка соответствующей версии scikit-learn и установленный Polars. |

### Результат

`DecayFeatures` — Результат соответствует настройкам объекта DecayFeatures.

### Пример

Используется [таблица из примера](#data).

```python
events = pd.DataFrame({
    "client": [1, 1, 1, 1],
    "at": pd.to_datetime(["2025-01-01 09:00", "2025-01-01 10:00",
                          "2025-01-01 10:00", "2025-01-01 11:00"]),
    "amount": [10., 20., 30., 7.],
})
decay = ms.DecayFeatures("client", "at", "amount", half_lives=["1h"],
                         statistics=["mass", "mean", "delta"])
print(decay.set_output(transform='pandas').fit_transform(events))
```

### См. также

[DecayFeatures](#DecayFeatures)

<a id="ReductionSelector.validate_input"></a>

## ReductionSelector.validate_input

[К оглавлению](#contents)

**Сверка входных данных**

Сравнивает типы, заполненность и распределения нужных входов с зафиксированным профилем. Не переобучает модель и не меняет историю.

```python
ReductionSelector.validate_input(X, *, max_missing_increase=0.1, max_psi=0.25,
    max_unknown_rate=0.1, sample_size=8192, strict=False)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Новая порция без меток в том же входном формате. Для трансформеров с заданными источниками сохраните исходные ключи и время. |
| `max_missing_increase` | `float` | `0.1` | Допустимый абсолютный рост доли пропусков. Значение 0.1 означает десять процентных пунктов. |
| `max_psi` | `float` | `0.25` | Порог Population Stability Index для зафиксированных групп признака. Минимум 0. Порог зависит от приложения. |
| `max_unknown_rate` | `float` | `0.1` | Порог доли ранее не виденных значений среди непустых. Применяется только при полном словаре опорной выборки. |
| `sample_size` | `int` | `8192` | Максимум проверяемых строк в новой порции, от 1 до 65 536. Профиль обучения хранит статистики максимум по 8192 строкам. |
| `strict` | `bool` | `False` | При True вызывает ValueError при любом предупреждении или ошибке. По умолчанию возвращает таблицу. |

### Результат

`DataFrame` — Для каждого поля смотрите status (ok, warning или error), reasons, n_checked, psi, missing и unknown_rate. Отсутствие колонки и несовместимый тип считаются ошибками.

### Границы диагностики

Опора содержит агрегаты обучения. В авторежиме это строки этапа поиска, до подбора и аудита. Для чисел фиксируются децили, для массивов проверяется длина, для категорий сохраняются до 64 частых значений в виде хешей. Остальные попадают в общую группу. Хеширование не обеспечивает анонимность.

### Как читать отчёт

PSI использует сглаживание ½ на группу и отдельную группу пропусков. outside_rate измеряет долю значений вне частого словаря, unknown_rate остаётся NaN при неполном словаре. Диагностика по подвыборке может пропустить редкую ошибку. Для старого объекта без профиля потребуется новое обучение.

### Пример

Используется [таблица из примера](#data).

```python
from sklearn.linear_model import LogisticRegression
X = df[["velocity", "amount", "noise"]].fillna(0)
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
classifier = LogisticRegression(random_state=7)
op = ms.ReductionSelector(classifier, sizes=()).fit(train, y.iloc[:1800])
checks = op.validate_input(future, max_psi=.3)
print(checks[["feature", "status", "reasons", "n_checked"]])
```

### См. также

[ReductionSelector](#ReductionSelector) · [ReductionSelector.input_schema_](#ReductionSelector.input_schema_) · [ReductionSelector.export_plan](#ReductionSelector.export_plan)

<a id="ReductionSelector.input_schema_"></a>

## ReductionSelector.input_schema_

[К оглавлению](#contents)

**Входной профиль**

Показывает исходные поля, необходимые для применения текущего набора.

```python
ReductionSelector.input_schema_
```

### Результат

`DataFrame` — Имя, тип, вид профиля, размерность, объём опоры и доля пропусков.

### Пример

Используется [таблица из примера](#data).

```python
from sklearn.linear_model import LogisticRegression
X = df[["velocity", "amount", "noise"]].fillna(0)
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
classifier = LogisticRegression(random_state=7)
op = ms.ReductionSelector(classifier, sizes=()).fit(train, y.iloc[:1800])
print(op.input_schema_)
```

### См. также

[ReductionSelector](#ReductionSelector) · [ReductionSelector.validate_input](#ReductionSelector.validate_input)

<a id="ReductionSelector.export_plan"></a>

## ReductionSelector.export_plan

[К оглавлению](#contents)

**Сохранение вычислений без модели**

Выделяет замороженные формулы, индикаторы правил и исходные столбцы. Если нужен исторический банк, эмбеддинги или состояние, используйте обученный трансформер.

```python
ReductionSelector.export_plan(path=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `path` | `str \| PathLike \| None` | `None` | Дополнительно создать новый файл UTF-8. Существующий файл не заменяется. |

### Результат

`FeaturePlan` — План повторяет выходные имена и порядок для именованного DataFrame. Пустой и неподдерживаемый планы отклоняются.

### Пример

Используется [таблица из примера](#data).

```python
from sklearn.linear_model import LogisticRegression
X = df[["velocity", "amount", "noise"]].fillna(0)
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
classifier = LogisticRegression(random_state=7)
op = ms.ReductionSelector(classifier, sizes=()).fit(train, y.iloc[:1800])
plan = op.export_plan()
print(plan.report_)
pd.testing.assert_frame_equal(plan.transform(future), op.transform(future))
```

### См. также

[ReductionSelector](#ReductionSelector) · [FeaturePlan](#FeaturePlan) · [FeaturePlan.load](#FeaturePlan.load)

<a id="FeatureGenerator.validate_input"></a>

## FeatureGenerator.validate_input

[К оглавлению](#contents)

**Сверка входных данных**

Сравнивает типы, заполненность и распределения нужных входов с зафиксированным профилем. Не переобучает модель и не меняет историю.

```python
FeatureGenerator.validate_input(X, *, max_missing_increase=0.1, max_psi=0.25,
    max_unknown_rate=0.1, sample_size=8192, strict=False)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Новая порция без меток в том же входном формате. Для трансформеров с заданными источниками сохраните исходные ключи и время. |
| `max_missing_increase` | `float` | `0.1` | Допустимый абсолютный рост доли пропусков. Значение 0.1 означает десять процентных пунктов. |
| `max_psi` | `float` | `0.25` | Порог Population Stability Index для зафиксированных групп признака. Минимум 0. Порог зависит от приложения. |
| `max_unknown_rate` | `float` | `0.1` | Порог доли ранее не виденных значений среди непустых. Применяется только при полном словаре опорной выборки. |
| `sample_size` | `int` | `8192` | Максимум проверяемых строк в новой порции, от 1 до 65 536. Профиль обучения хранит статистики максимум по 8192 строкам. |
| `strict` | `bool` | `False` | При True вызывает ValueError при любом предупреждении или ошибке. По умолчанию возвращает таблицу. |

### Результат

`DataFrame` — Для каждого поля смотрите status (ok, warning или error), reasons, n_checked, psi, missing и unknown_rate. Отсутствие колонки и несовместимый тип считаются ошибками.

### Границы диагностики

Опора содержит агрегаты обучения. В авторежиме это строки этапа поиска, до подбора и аудита. Для чисел фиксируются децили, для массивов проверяется длина, для категорий сохраняются до 64 частых значений в виде хешей. Остальные попадают в общую группу. Хеширование не обеспечивает анонимность.

### Как читать отчёт

PSI использует сглаживание ½ на группу и отдельную группу пропусков. outside_rate измеряет долю значений вне частого словаря, unknown_rate остаётся NaN при неполном словаре. Диагностика по подвыборке может пропустить редкую ошибку. Для старого объекта без профиля потребуется новое обучение.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.FeatureGenerator(operations=["product","log"]).fit(train, y.iloc[:1800])
checks = op.validate_input(future, max_psi=.3)
print(checks[["feature", "status", "reasons", "n_checked"]])
```

### См. также

[FeatureGenerator](#FeatureGenerator) · [FeatureGenerator.input_schema_](#FeatureGenerator.input_schema_) · [FeatureGenerator.export_plan](#FeatureGenerator.export_plan)

<a id="FeatureGenerator.input_schema_"></a>

## FeatureGenerator.input_schema_

[К оглавлению](#contents)

**Входной профиль**

Показывает исходные поля, необходимые для применения текущего набора.

```python
FeatureGenerator.input_schema_
```

### Результат

`DataFrame` — Имя, тип, вид профиля, размерность, объём опоры и доля пропусков.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.FeatureGenerator(operations=["product","log"]).fit(train, y.iloc[:1800])
print(op.input_schema_)
```

### См. также

[FeatureGenerator](#FeatureGenerator) · [FeatureGenerator.validate_input](#FeatureGenerator.validate_input)

<a id="FeatureGenerator.export_plan"></a>

## FeatureGenerator.export_plan

[К оглавлению](#contents)

**Сохранение вычислений без модели**

Выделяет замороженные формулы, индикаторы правил и исходные столбцы. Если нужен исторический банк, эмбеддинги или состояние, используйте обученный трансформер.

```python
FeatureGenerator.export_plan(path=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `path` | `str \| PathLike \| None` | `None` | Дополнительно создать новый файл UTF-8. Существующий файл не заменяется. |

### Результат

`FeaturePlan` — План повторяет выходные имена и порядок для именованного DataFrame. Пустой и неподдерживаемый планы отклоняются.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.FeatureGenerator(operations=["product","log"]).fit(train, y.iloc[:1800])
plan = op.export_plan()
print(plan.report_)
pd.testing.assert_frame_equal(plan.transform(future), op.transform(future))
```

### См. также

[FeatureGenerator](#FeatureGenerator) · [FeaturePlan](#FeaturePlan) · [FeaturePlan.load](#FeaturePlan.load)

<a id="MIFSiftSelector.validate_input"></a>

## MIFSiftSelector.validate_input

[К оглавлению](#contents)

**Сверка входных данных**

Сравнивает типы, заполненность и распределения нужных входов с зафиксированным профилем. Не переобучает модель и не меняет историю.

```python
MIFSiftSelector.validate_input(X, *, max_missing_increase=0.1, max_psi=0.25,
    max_unknown_rate=0.1, sample_size=8192, strict=False)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Новая порция без меток в том же входном формате. Для трансформеров с заданными источниками сохраните исходные ключи и время. |
| `max_missing_increase` | `float` | `0.1` | Допустимый абсолютный рост доли пропусков. Значение 0.1 означает десять процентных пунктов. |
| `max_psi` | `float` | `0.25` | Порог Population Stability Index для зафиксированных групп признака. Минимум 0. Порог зависит от приложения. |
| `max_unknown_rate` | `float` | `0.1` | Порог доли ранее не виденных значений среди непустых. Применяется только при полном словаре опорной выборки. |
| `sample_size` | `int` | `8192` | Максимум проверяемых строк в новой порции, от 1 до 65 536. Профиль обучения хранит статистики максимум по 8192 строкам. |
| `strict` | `bool` | `False` | При True вызывает ValueError при любом предупреждении или ошибке. По умолчанию возвращает таблицу. |

### Результат

`DataFrame` — Для каждого поля смотрите status (ok, warning или error), reasons, n_checked, psi, missing и unknown_rate. Отсутствие колонки и несовместимый тип считаются ошибками.

### Границы диагностики

Опора содержит агрегаты обучения. В авторежиме это строки этапа поиска, до подбора и аудита. Для чисел фиксируются децили, для массивов проверяется длина, для категорий сохраняются до 64 частых значений в виде хешей. Остальные попадают в общую группу. Хеширование не обеспечивает анонимность.

### Как читать отчёт

PSI использует сглаживание ½ на группу и отдельную группу пропусков. outside_rate измеряет долю значений вне частого словаря, unknown_rate остаётся NaN при неполном словаре. Диагностика по подвыборке может пропустить редкую ошибку. Для старого объекта без профиля потребуется новое обучение.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.MIFSiftSelector(method="mi", top_k=2).fit(train, y.iloc[:1800])
checks = op.validate_input(future, max_psi=.3)
print(checks[["feature", "status", "reasons", "n_checked"]])
```

### См. также

[MIFSiftSelector](#MIFSiftSelector) · [MIFSiftSelector.input_schema_](#MIFSiftSelector.input_schema_) · [MIFSiftSelector.export_plan](#MIFSiftSelector.export_plan)

<a id="MIFSiftSelector.input_schema_"></a>

## MIFSiftSelector.input_schema_

[К оглавлению](#contents)

**Входной профиль**

Показывает исходные поля, необходимые для применения текущего набора.

```python
MIFSiftSelector.input_schema_
```

### Результат

`DataFrame` — Имя, тип, вид профиля, размерность, объём опоры и доля пропусков.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.MIFSiftSelector(method="mi", top_k=2).fit(train, y.iloc[:1800])
print(op.input_schema_)
```

### См. также

[MIFSiftSelector](#MIFSiftSelector) · [MIFSiftSelector.validate_input](#MIFSiftSelector.validate_input)

<a id="MIFSiftSelector.export_plan"></a>

## MIFSiftSelector.export_plan

[К оглавлению](#contents)

**Сохранение вычислений без модели**

Выделяет замороженные формулы, индикаторы правил и исходные столбцы. Если нужен исторический банк, эмбеддинги или состояние, используйте обученный трансформер.

```python
MIFSiftSelector.export_plan(path=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `path` | `str \| PathLike \| None` | `None` | Дополнительно создать новый файл UTF-8. Существующий файл не заменяется. |

### Результат

`FeaturePlan` — План повторяет выходные имена и порядок для именованного DataFrame. Пустой и неподдерживаемый планы отклоняются.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.MIFSiftSelector(method="mi", top_k=2).fit(train, y.iloc[:1800])
plan = op.export_plan()
print(plan.report_)
pd.testing.assert_frame_equal(plan.transform(future), op.transform(future))
```

### См. также

[MIFSiftSelector](#MIFSiftSelector) · [FeaturePlan](#FeaturePlan) · [FeaturePlan.load](#FeaturePlan.load)

<a id="RuleSelector.validate_input"></a>

## RuleSelector.validate_input

[К оглавлению](#contents)

**Сверка входных данных**

Сравнивает типы, заполненность и распределения нужных входов с зафиксированным профилем. Не переобучает модель и не меняет историю.

```python
RuleSelector.validate_input(X, *, max_missing_increase=0.1, max_psi=0.25,
    max_unknown_rate=0.1, sample_size=8192, strict=False)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Новая порция без меток в том же входном формате. Для трансформеров с заданными источниками сохраните исходные ключи и время. |
| `max_missing_increase` | `float` | `0.1` | Допустимый абсолютный рост доли пропусков. Значение 0.1 означает десять процентных пунктов. |
| `max_psi` | `float` | `0.25` | Порог Population Stability Index для зафиксированных групп признака. Минимум 0. Порог зависит от приложения. |
| `max_unknown_rate` | `float` | `0.1` | Порог доли ранее не виденных значений среди непустых. Применяется только при полном словаре опорной выборки. |
| `sample_size` | `int` | `8192` | Максимум проверяемых строк в новой порции, от 1 до 65 536. Профиль обучения хранит статистики максимум по 8192 строкам. |
| `strict` | `bool` | `False` | При True вызывает ValueError при любом предупреждении или ошибке. По умолчанию возвращает таблицу. |

### Результат

`DataFrame` — Для каждого поля смотрите status (ok, warning или error), reasons, n_checked, psi, missing и unknown_rate. Отсутствие колонки и несовместимый тип считаются ошибками.

### Границы диагностики

Опора содержит агрегаты обучения. В авторежиме это строки этапа поиска, до подбора и аудита. Для чисел фиксируются децили, для массивов проверяется длина, для категорий сохраняются до 64 частых значений в виде хешей. Остальные попадают в общую группу. Хеширование не обеспечивает анонимность.

### Как читать отчёт

PSI использует сглаживание ½ на группу и отдельную группу пропусков. outside_rate измеряет долю значений вне частого словаря, unknown_rate остаётся NaN при неполном словаре. Диагностика по подвыборке может пропустить редкую ошибку. Для старого объекта без профиля потребуется новое обучение.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.RuleSelector(budget=96, top_k=3, min_positives=1).fit(train, y.iloc[:1800])
checks = op.validate_input(future, max_psi=.3)
print(checks[["feature", "status", "reasons", "n_checked"]])
```

### См. также

[RuleSelector](#RuleSelector) · [RuleSelector.input_schema_](#RuleSelector.input_schema_) · [RuleSelector.export_plan](#RuleSelector.export_plan)

<a id="RuleSelector.input_schema_"></a>

## RuleSelector.input_schema_

[К оглавлению](#contents)

**Входной профиль**

Показывает исходные поля, необходимые для применения текущего набора.

```python
RuleSelector.input_schema_
```

### Результат

`DataFrame` — Имя, тип, вид профиля, размерность, объём опоры и доля пропусков.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.RuleSelector(budget=96, top_k=3, min_positives=1).fit(train, y.iloc[:1800])
print(op.input_schema_)
```

### См. также

[RuleSelector](#RuleSelector) · [RuleSelector.validate_input](#RuleSelector.validate_input)

<a id="RuleSelector.export_plan"></a>

## RuleSelector.export_plan

[К оглавлению](#contents)

**Сохранение вычислений без модели**

Выделяет замороженные формулы, индикаторы правил и исходные столбцы. Если нужен исторический банк, эмбеддинги или состояние, используйте обученный трансформер.

```python
RuleSelector.export_plan(path=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `path` | `str \| PathLike \| None` | `None` | Дополнительно создать новый файл UTF-8. Существующий файл не заменяется. |

### Результат

`FeaturePlan` — План повторяет выходные имена и порядок для именованного DataFrame. Пустой и неподдерживаемый планы отклоняются.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.RuleSelector(budget=96, top_k=3, min_positives=1).fit(train, y.iloc[:1800])
plan = op.export_plan()
print(plan.report_)
pd.testing.assert_frame_equal(plan.transform(future), op.transform(future))
```

### См. также

[RuleSelector](#RuleSelector) · [FeaturePlan](#FeaturePlan) · [FeaturePlan.load](#FeaturePlan.load)

<a id="AutoSelector.validate_input"></a>

## AutoSelector.validate_input

[К оглавлению](#contents)

**Сверка входных данных**

Сравнивает типы, заполненность и распределения нужных входов с зафиксированным профилем. Не переобучает модель и не меняет историю.

```python
AutoSelector.validate_input(X, *, max_missing_increase=0.1, max_psi=0.25,
    max_unknown_rate=0.1, sample_size=8192, strict=False)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Новая порция без меток в том же входном формате. Для трансформеров с заданными источниками сохраните исходные ключи и время. |
| `max_missing_increase` | `float` | `0.1` | Допустимый абсолютный рост доли пропусков. Значение 0.1 означает десять процентных пунктов. |
| `max_psi` | `float` | `0.25` | Порог Population Stability Index для зафиксированных групп признака. Минимум 0. Порог зависит от приложения. |
| `max_unknown_rate` | `float` | `0.1` | Порог доли ранее не виденных значений среди непустых. Применяется только при полном словаре опорной выборки. |
| `sample_size` | `int` | `8192` | Максимум проверяемых строк в новой порции, от 1 до 65 536. Профиль обучения хранит статистики максимум по 8192 строкам. |
| `strict` | `bool` | `False` | При True вызывает ValueError при любом предупреждении или ошибке. По умолчанию возвращает таблицу. |

### Результат

`DataFrame` — Для каждого поля смотрите status (ok, warning или error), reasons, n_checked, psi, missing и unknown_rate. Отсутствие колонки и несовместимый тип считаются ошибками.

### Границы диагностики

Опора содержит агрегаты обучения. В авторежиме это строки этапа поиска, до подбора и аудита. Для чисел фиксируются децили, для массивов проверяется длина, для категорий сохраняются до 64 частых значений в виде хешей. Остальные попадают в общую группу. Хеширование не обеспечивает анонимность.

### Как читать отчёт

PSI использует сглаживание ½ на группу и отдельную группу пропусков. outside_rate измеряет долю значений вне частого словаря, unknown_rate остаётся NaN при неполном словаре. Диагностика по подвыборке может пропустить редкую ошибку. Для старого объекта без профиля потребуется новое обучение.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.AutoSelector(effort="light", generation="off").fit(train, y.iloc[:1800])
checks = op.validate_input(future, max_psi=.3)
print(checks[["feature", "status", "reasons", "n_checked"]])
```

### См. также

[AutoSelector](#AutoSelector) · [AutoSelector.input_schema_](#AutoSelector.input_schema_) · [AutoSelector.export_plan](#AutoSelector.export_plan)

<a id="AutoSelector.input_schema_"></a>

## AutoSelector.input_schema_

[К оглавлению](#contents)

**Входной профиль**

Показывает исходные поля, необходимые для применения текущего набора.

```python
AutoSelector.input_schema_
```

### Результат

`DataFrame` — Имя, тип, вид профиля, размерность, объём опоры и доля пропусков.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.AutoSelector(effort="light", generation="off").fit(train, y.iloc[:1800])
print(op.input_schema_)
```

### См. также

[AutoSelector](#AutoSelector) · [AutoSelector.validate_input](#AutoSelector.validate_input)

<a id="AutoSelector.export_plan"></a>

## AutoSelector.export_plan

[К оглавлению](#contents)

**Сохранение вычислений без модели**

Выделяет замороженные формулы, индикаторы правил и исходные столбцы. Если нужен исторический банк, эмбеддинги или состояние, используйте обученный трансформер.

```python
AutoSelector.export_plan(path=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `path` | `str \| PathLike \| None` | `None` | Дополнительно создать новый файл UTF-8. Существующий файл не заменяется. |

### Результат

`FeaturePlan` — План повторяет выходные имена и порядок для именованного DataFrame. Пустой и неподдерживаемый планы отклоняются.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.AutoSelector(effort="light", generation="off").fit(train, y.iloc[:1800])
plan = op.export_plan()
print(plan.report_)
pd.testing.assert_frame_equal(plan.transform(future), op.transform(future))
```

### См. также

[AutoSelector](#AutoSelector) · [FeaturePlan](#FeaturePlan) · [FeaturePlan.load](#FeaturePlan.load)

<a id="FeaturePlan"></a>

## FeaturePlan

[К оглавлению](#contents)

**Переносимый план признаков**

Читает описание формул из текста JSON. Объект не обучается. Для локального файла используйте FeaturePlan.load.

```python
mifsift.FeaturePlan(json_text)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `json_text` | `str` | обязательный | Строка UTF-8 в формате плана. Не путь к файлу. |

### Результат

`FeaturePlan` — Неизменяемый план формата mifsift-features/1. Требует MIFSift и основные зависимости для расчёта.

### Что хранится

План содержит имена, типы, операции, пороги и значения категорий. Обработчик разрешает только известные операции и не исполняет выражения. Размер JSON ограничен 8 МиБ. Проверяйте происхождение файла и ограничивайте доступ к содержимому.

### Что остаётся отдельно

План не содержит модель классификации, калибровку, историю, обучающие строки и профиль мониторинга. Для validate_input сохраните обученный объект. Используйте тот же словарь категорий и формат пропусков при загрузке исходных данных.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.FeatureGenerator(operations=["product", "log"]).fit(train)
plan = op.export_plan()
other = ms.FeaturePlan(plan.to_json())
cols = other.required_features_
out = other.transform(future[cols])
pd.testing.assert_frame_equal(out, op.transform(future))
print(other.report_)
```

### См. также

[FeaturePlan.report_](#FeaturePlan.report_) · [FeaturePlan.input_schema_](#FeaturePlan.input_schema_) · [FeaturePlan.required_features_](#FeaturePlan.required_features_) · [FeaturePlan.load](#FeaturePlan.load) · [FeaturePlan.to_json](#FeaturePlan.to_json) · [FeaturePlan.get_feature_names_out](#FeaturePlan.get_feature_names_out) · [FeaturePlan.transform](#FeaturePlan.transform) · [FeaturePlan.transform_batches](#FeaturePlan.transform_batches) · [AutoSelector.export_plan](#AutoSelector.export_plan) · [FeatureGenerator.export_plan](#FeatureGenerator.export_plan) · [MIFSiftSelector.export_plan](#MIFSiftSelector.export_plan) · [RuleSelector.export_plan](#RuleSelector.export_plan)

<a id="FeaturePlan.report_"></a>

## FeaturePlan.report_

[К оглавлению](#contents)

**Формулы плана**

Для каждого результата показывает имя поля, операцию, источники и формулу для чтения человеком.

```python
FeaturePlan.report_
```

### Результат

`DataFrame` — Для каждого результата показывает имя поля, операцию, источники и формулу для чтения человеком.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.FeatureGenerator(operations=["product", "log"]).fit(train)
plan = op.export_plan()
print(plan.report_)
```

### См. также

[FeaturePlan](#FeaturePlan)

<a id="FeaturePlan.input_schema_"></a>

## FeaturePlan.input_schema_

[К оглавлению](#contents)

**Типы плана**

Имена, типы и флаг числового преобразования. Статистика распределений сюда не входит.

```python
FeaturePlan.input_schema_
```

### Результат

`DataFrame` — Имена, типы и флаг числового преобразования. Статистика распределений сюда не входит.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.FeatureGenerator(operations=["product", "log"]).fit(train)
plan = op.export_plan()
print(plan.input_schema_)
```

### См. также

[FeaturePlan](#FeaturePlan)

<a id="FeaturePlan.required_features_"></a>

## FeaturePlan.required_features_

[К оглавлению](#contents)

**Зависимости плана**

Минимальный список исходных полей для расчёта формул.

```python
FeaturePlan.required_features_
```

### Результат

`list` — Минимальный список исходных полей для расчёта формул.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.FeatureGenerator(operations=["product", "log"]).fit(train)
plan = op.export_plan()
print(plan.required_features_)
```

### См. также

[FeaturePlan](#FeaturePlan)

<a id="FeaturePlan.load"></a>

## FeaturePlan.load

[К оглавлению](#contents)

**Прочитать файл с планом**

Проверяет формат, аргументы, уникальность ключей JSON, имена и зависимости перед использованием.

```python
FeaturePlan.load(path)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `path` | `str \| PathLike` | обязательный | Путь к локальному JSON. |

### Результат

`FeaturePlan` — Проверяет формат, аргументы, уникальность ключей JSON, имена и зависимости перед использованием.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.FeatureGenerator(operations=["product", "log"]).fit(train)
plan = op.export_plan()
from pathlib import Path
from tempfile import TemporaryDirectory
with TemporaryDirectory() as work:
    path = Path(work) / "features.json"
    plan.to_json(path)
    restored = ms.FeaturePlan.load(path)
    print(restored.transform(future).shape)
```

### См. также

[FeaturePlan](#FeaturePlan)

<a id="FeaturePlan.to_json"></a>

## FeaturePlan.to_json

[К оглавлению](#contents)

**Сериализация в JSON**

Возвращает текст плана. При передаче пути одновременно записывает файл.

```python
FeaturePlan.to_json(path=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `path` | `str \| PathLike \| None` | `None` | Необязательный путь к новому файлу. Существующий файл защищён от перезаписи. |

### Результат

`str` — Возвращает текст плана. При передаче пути одновременно записывает файл.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.FeatureGenerator(operations=["product", "log"]).fit(train)
plan = op.export_plan()
print(plan.to_json()[:120])
```

### См. также

[FeaturePlan](#FeaturePlan)

<a id="FeaturePlan.get_feature_names_out"></a>

## FeaturePlan.get_feature_names_out

[К оглавлению](#contents)

**Имена на выходе**

Имена расположены в точном порядке столбцов, ожидаемом моделью.

```python
FeaturePlan.get_feature_names_out()
```

### Результат

`ndarray` — Имена расположены в точном порядке столбцов, ожидаемом моделью.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.FeatureGenerator(operations=["product", "log"]).fit(train)
plan = op.export_plan()
print(plan.get_feature_names_out())
```

### См. также

[FeaturePlan](#FeaturePlan)

<a id="FeaturePlan.transform"></a>

## FeaturePlan.transform

[К оглавлению](#contents)

**Вычислить по плану**

Применяет зафиксированные операции. Сохраняет индекс строк и порядок выходных столбцов.

```python
FeaturePlan.transform(X)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame` | обязательный | Исходные поля с уникальными именами и совместимыми типами. Дополнительные столбцы игнорируются. |

### Результат

`DataFrame` — Применяет зафиксированные операции. Сохраняет индекс строк и порядок выходных столбцов.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.FeatureGenerator(operations=["product", "log"]).fit(train)
plan = op.export_plan()
print(plan.transform(future).head())
```

### См. также

[FeaturePlan](#FeaturePlan)

<a id="FeaturePlan.transform_batches"></a>

## FeaturePlan.transform_batches

[К оглавлению](#contents)

**Вычислить по плану частями**

Даёт порции до batch_size строк. Передавайте их следующему обработчику по мере чтения.

```python
FeaturePlan.transform_batches(X, *, batch_size=32768)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| iterable[DataFrame]` | обязательный | Одна таблица или поток порций. Каждая порция обязана содержать все входы плана. |
| `batch_size` | `int` | `32768` | Верхняя граница числа строк выходной порции. Должна быть положительной. |

### Результат

`iterator[DataFrame]` — Даёт порции до batch_size строк. Передавайте их следующему обработчику по мере чтения.

### Пример

Используется [таблица из примера](#data).

```python
X = df[["velocity", "amount", "channel", "noise"]]
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
op = ms.FeatureGenerator(operations=["product", "log"]).fit(train)
plan = op.export_plan()
for part in plan.transform_batches(future, batch_size=256):
    print(len(part))
```

### См. также

[FeaturePlan](#FeaturePlan)

<a id="ReductionSelector"></a>

## ReductionSelector

[К оглавлению](#contents)

**Сокращение с проверкой полной модели**

Строит путь рекурсивного исключения столбцов с переоценкой важностей. Проверяет меньшие наборы против всех разрешённых полей на той же модели. Поддерживает бинарные задачи.

```python
mifsift.ReductionSelector(estimator, *, features=None, conditional=None,
    sizes='auto', proposals=None, importance_getter=None, positive_label=None,
    max_ap_loss=0.0, safety=1.0, on_unconfirmed='warn')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `estimator` | `estimator` | обязательный | Клонируемый бинарный классификатор с fit, classes_ и predict_proba. Получает таблицу в исходных типах и ответы 0/1. Фиксируйте начальное состояние генераторов. Для автоматического пути нужны важности. |
| `features` | `sequence \| None` | `None` | Разрешённые исходные столбцы без обязательных. По умолчанию все поля кроме цели, условных и метаданных явного временного плана. Исключите идентификаторы и недоступные атрибуты. |
| `conditional` | `sequence \| None` | `None` | Обязательные столбцы, сохраняемые на каждом шаге. Они входят в размеры наборов и в выход трансформера. |
| `sizes` | `'auto' \| sequence[int]` | `'auto'` | Размеры с учётом обязательных полей. По умолчанию ширина уменьшается вдвое с округлением вверх, не более 8 шагов. Вручную можно перечислить до 16 размеров. Пустая последовательность отключает рекурсивное сокращение. |
| `proposals` | `mapping \| None` | `None` | До 16 дополнительных именованных наборов, определённых без меток подбора и аудита. Обязательные поля добавляются автоматически, дубликаты наборов пропускаются. |
| `importance_getter` | `callable \| None` | `None` | Функция от обученного классификатора, возвращающая одну важность на каждое входное поле в том же порядке. Используются модули. По умолчанию feature_importances_, иначе coef_. Для расширения числа столбцов внутри модели агрегируйте важности сами. |
| `positive_label` | `scalar \| None` | `None` | Класс события на первом отрезке. По умолчанию последний после сортировки двух обучающих классов. |
| `max_ap_loss` | `float` | `0.0` | Допустимая абсолютная потеря AP в диапазоне от 0 до 1. Используется в сравнении с полным набором и при выборе по близости к лучшей допустимой AP. |
| `safety` | `float` | `1.0` | Неотрицательный множитель стандартной ошибки парной разности AP при удалении блоков. Ноль оставляет сравнение точечных оценок. Это эвристический запас. |
| `on_unconfirmed` | `str` | `'warn'` | `'warn'` оставляет результат подбора с предупреждением при отказе на аудите. `'raise'` прерывает обучение, без повторного выбора. |

### Результат

`ReductionSelector` — После fit доступны report_ с результатами на подборе, audit_ с единственным решением, n_fits_, split_sizes_, positive_label_, selected_features_ и confirmed_features_. Модель классификации для дальнейшего применения обучите отдельно.

### Правило выбора

Оставляются варианты, для которых ΔAP + max_ap_loss ≥ safety × paired_se по сравнению с полным набором. Выбирается самый узкий в пределах max_ap_loss от лучшей допустимой AP. Сравнение парное и служит правилом устойчивости. Заключения о статистической эквивалентности из него не следуют.

### Контроль

Только победитель и полный набор переобучаются на том же первом отрезке. Требуется точное совпадение прогнозов подбора. reference оставляет полный набор. confirmed означает, что сокращение прошло контроль. При insufficient или unconfirmed подтверждённый список пуст.

### Пример

Используется [таблица из примера](#data).

```python
from sklearn.linear_model import LogisticRegression
X = df[["velocity", "amount", "noise"]].fillna(0)
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
classifier = LogisticRegression(random_state=7)
fs = ms.ReductionSelector(classifier, max_ap_loss=.005)
fs.fit(train, y.iloc[:1800])
print(fs.report_[["source", "width", "ap", "delta", "paired_se", "eligible", "selected"]])
print(fs.audit_.T)
```

### См. также

[ReductionSelector.validate_input](#ReductionSelector.validate_input) · [ReductionSelector.input_schema_](#ReductionSelector.input_schema_) · [ReductionSelector.export_plan](#ReductionSelector.export_plan) · [ReductionSelector.fit](#ReductionSelector.fit) · [ReductionSelector.fit_transform](#ReductionSelector.fit_transform) · [ReductionSelector.transform](#ReductionSelector.transform) · [ReductionSelector.get_support](#ReductionSelector.get_support) · [ReductionSelector.get_feature_names_out](#ReductionSelector.get_feature_names_out) · [ReductionSelector.get_params](#ReductionSelector.get_params) · [ReductionSelector.set_params](#ReductionSelector.set_params) · [ReductionSelector.get_metadata_routing](#ReductionSelector.get_metadata_routing) · [ReductionSelector.set_fit_request](#ReductionSelector.set_fit_request) · [ReductionSelector.set_output](#ReductionSelector.set_output) · [FeaturePlan](#FeaturePlan) · [as_of_split](#as_of_split)

<a id="reduction_path"></a>

## reduction_path

[К оглавлению](#contents)

**Сокращение с проверкой полной модели**

Строит путь рекурсивного исключения столбцов с переоценкой важностей. Проверяет меньшие наборы против всех разрешённых полей на той же модели. Поддерживает бинарные задачи.

```python
mifsift.reduction_path(data, target, *, estimator, features=None,
    conditional=None, sizes='auto', proposals=None, importance_getter=None,
    positive_label=None, max_ap_loss=0.0, safety=1.0, on_unconfirmed='warn',
    split=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `data` | `DataFrame \| array-like` | обязательный | Непустая двумерная таблица с уникальными именами столбцов, массив или объект с `to_pandas()`. Для массива используйте целочисленные позиции от нуля. |
| `target` | `Hashable \| array-like` | обязательный | Имя столбца или одномерный вектор меток без пропусков. Индекс Series должен совпадать с индексом таблицы в том же порядке. |
| `estimator` | `estimator` | обязательный | Клонируемый бинарный классификатор с fit, classes_ и predict_proba. Получает таблицу в исходных типах и ответы 0/1. Фиксируйте начальное состояние генераторов. Для автоматического пути нужны важности. |
| `features` | `sequence \| None` | `None` | Разрешённые исходные столбцы без обязательных. По умолчанию все поля кроме цели, условных и метаданных явного временного плана. Исключите идентификаторы и недоступные атрибуты. |
| `conditional` | `sequence \| None` | `None` | Обязательные столбцы, сохраняемые на каждом шаге. Они входят в размеры наборов и в выход трансформера. |
| `sizes` | `'auto' \| sequence[int]` | `'auto'` | Размеры с учётом обязательных полей. По умолчанию ширина уменьшается вдвое с округлением вверх, не более 8 шагов. Вручную можно перечислить до 16 размеров. Пустая последовательность отключает рекурсивное сокращение. |
| `proposals` | `mapping \| None` | `None` | До 16 дополнительных именованных наборов, определённых без меток подбора и аудита. Обязательные поля добавляются автоматически, дубликаты наборов пропускаются. |
| `importance_getter` | `callable \| None` | `None` | Функция от обученного классификатора, возвращающая одну важность на каждое входное поле в том же порядке. Используются модули. По умолчанию feature_importances_, иначе coef_. Для расширения числа столбцов внутри модели агрегируйте важности сами. |
| `positive_label` | `scalar \| None` | `None` | Класс события на первом отрезке. По умолчанию последний после сортировки двух обучающих классов. |
| `max_ap_loss` | `float` | `0.0` | Допустимая абсолютная потеря AP в диапазоне от 0 до 1. Используется в сравнении с полным набором и при выборе по близости к лучшей допустимой AP. |
| `safety` | `float` | `1.0` | Неотрицательный множитель стандартной ошибки парной разности AP при удалении блоков. Ноль оставляет сравнение точечных оценок. Это эвристический запас. |
| `on_unconfirmed` | `str` | `'warn'` | `'warn'` оставляет результат подбора с предупреждением при отказе на аудите. `'raise'` прерывает обучение, без повторного выбора. |
| `split` | `AsOfSplit \| tuple \| None` | `None` | Три непустые последовательные части для обучения, подбора и контроля. По умолчанию по порядку строк 60%, 20%, 20%. Передайте as_of_split для общих дат и созревания исходов или три отсортированных массива позиций. |

### Результат

`ReductionSelector` — После fit доступны report_ с результатами на подборе, audit_ с единственным решением, n_fits_, split_sizes_, positive_label_, selected_features_ и confirmed_features_. Модель классификации для дальнейшего применения обучите отдельно.

### Правило выбора

Оставляются варианты, для которых ΔAP + max_ap_loss ≥ safety × paired_se по сравнению с полным набором. Выбирается самый узкий в пределах max_ap_loss от лучшей допустимой AP. Сравнение парное и служит правилом устойчивости. Заключения о статистической эквивалентности из него не следуют.

### Контроль

Только победитель и полный набор переобучаются на том же первом отрезке. Требуется точное совпадение прогнозов подбора. reference оставляет полный набор. confirmed означает, что сокращение прошло контроль. При insufficient или unconfirmed подтверждённый список пуст.

### Пример

Используется [таблица из примера](#data).

```python
from sklearn.linear_model import LogisticRegression
X = df[["velocity", "amount", "noise"]].fillna(0)
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
classifier = LogisticRegression(random_state=7)
fs = ms.reduction_path(train, y.iloc[:1800], estimator=classifier, max_ap_loss=.005)
print(fs.report_[["source", "width", "ap", "delta", "paired_se", "eligible", "selected"]])
print(fs.audit_.T)
```

### См. также

[ReductionSelector.fit](#ReductionSelector.fit) · [ReductionSelector.transform](#ReductionSelector.transform) · [ReductionSelector.get_support](#ReductionSelector.get_support) · [ReductionSelector.validate_input](#ReductionSelector.validate_input) · [FeaturePlan](#FeaturePlan) · [as_of_split](#as_of_split)

<a id="ReductionSelector.fit"></a>

## ReductionSelector.fit

[К оглавлению](#contents)

**Построить путь сокращения**

Обучает модели только на ранней части. Следующие две части используются для выбора и контроля.

```python
ReductionSelector.fit(X, y, *, split=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Двумерная матрица признаков без цели. Для DataFrame используйте исходные имена, для плотного NumPy-массива — позиции от нуля. |
| `y` | `array-like` | обязательный | Метки классификации для строк X. Обязательны при обучении, в том числе в `fit_transform`. |
| `split` | `AsOfSplit \| tuple \| None` | `None` | Три непустые последовательные части для обучения, подбора и контроля. По умолчанию по порядку строк 60%, 20%, 20%. Передайте as_of_split для общих дат и созревания исходов или три отсортированных массива позиций. |

### Результат

`ReductionSelector` — Обучает модели только на ранней части. Следующие две части используются для выбора и контроля.

### Пример

Используется [таблица из примера](#data).

```python
from sklearn.linear_model import LogisticRegression
X = df[["velocity", "amount", "noise"]].fillna(0)
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
classifier = LogisticRegression(random_state=7)
fs = ms.ReductionSelector(classifier, max_ap_loss=.005)
fs.fit(train, y.iloc[:1800])
print(fs.n_fits_, fs.split_sizes_)
```

### См. также

[ReductionSelector](#ReductionSelector) · [reduction_path](#reduction_path)

<a id="ReductionSelector.fit_transform"></a>

## ReductionSelector.fit_transform

[К оглавлению](#contents)

**Получить сокращённые данные**

Выбирает набор и применяет маску ко всем переданным строкам. Для внешней проверки оставьте отдельный период.

```python
ReductionSelector.fit_transform(X, y=None, **fit_params)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Двумерная матрица признаков без цели. Для DataFrame используйте исходные имена, для плотного NumPy-массива — позиции от нуля. |
| `y` | `array-like` | `None` | Метки классификации для строк X. Обязательны при обучении, в том числе в `fit_transform`. |
| `**fit_params` | `keyword arguments` | `—` | Дополнительные аргументы fit. Допускается split с позициями текущей обучающей части. |

### Результат

`DataFrame | ndarray` — Выбирает набор и применяет маску ко всем переданным строкам. Для внешней проверки оставьте отдельный период.

### Пример

Используется [таблица из примера](#data).

```python
from sklearn.linear_model import LogisticRegression
X = df[["velocity", "amount", "noise"]].fillna(0)
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
classifier = LogisticRegression(random_state=7)
fs = ms.ReductionSelector(classifier, max_ap_loss=.005)
print(fs.fit_transform(train, y.iloc[:1800]).shape)
```

### См. также

[ReductionSelector](#ReductionSelector) · [reduction_path](#reduction_path)

<a id="ReductionSelector.transform"></a>

## ReductionSelector.transform

[К оглавлению](#contents)

**Применить сокращение**

Сохраняет порядок исходных полей и типы колонок DataFrame. Не требует повторного обучения.

```python
ReductionSelector.transform(X)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Для именованной таблицы достаточно выбранных полей. Массиву нужен исходный порядок и ширина. |

### Результат

`DataFrame | ndarray` — Сохраняет порядок исходных полей и типы колонок DataFrame. Не требует повторного обучения.

### Пример

Используется [таблица из примера](#data).

```python
from sklearn.linear_model import LogisticRegression
X = df[["velocity", "amount", "noise"]].fillna(0)
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
classifier = LogisticRegression(random_state=7)
fs = ms.ReductionSelector(classifier, max_ap_loss=.005)
fs.fit(train,y.iloc[:1800])
print(fs.transform(future).head())
```

### См. также

[ReductionSelector](#ReductionSelector) · [reduction_path](#reduction_path)

<a id="ReductionSelector.get_support"></a>

## ReductionSelector.get_support

[К оглавлению](#contents)

**Маска исходных столбцов**

Показывает маску или позиции всех сохранённых полей, включая условные.

```python
ReductionSelector.get_support(indices=False)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `indices` | `bool` | `False` | `True` возвращает позиции сохранённых столбцов вместо массива логических значений. |

### Результат

`ndarray` — Показывает маску или позиции всех сохранённых полей, включая условные.

### Пример

Используется [таблица из примера](#data).

```python
from sklearn.linear_model import LogisticRegression
X = df[["velocity", "amount", "noise"]].fillna(0)
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
classifier = LogisticRegression(random_state=7)
fs = ms.ReductionSelector(classifier, max_ap_loss=.005)
fs.fit(train,y.iloc[:1800])
print(fs.get_support(indices=True))
```

### См. также

[ReductionSelector](#ReductionSelector) · [reduction_path](#reduction_path)

<a id="ReductionSelector.get_feature_names_out"></a>

## ReductionSelector.get_feature_names_out

[К оглавлению](#contents)

**Имена сокращённого набора**

Показывает возвращаемые поля в исходном порядке.

```python
ReductionSelector.get_feature_names_out(input_features=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `input_features` | `array-like \| None` | `None` | Исходные имена в обучающем порядке. Для NumPy можно задать имена вместо позиций. |

### Результат

`ndarray` — Показывает возвращаемые поля в исходном порядке.

### Пример

Используется [таблица из примера](#data).

```python
from sklearn.linear_model import LogisticRegression
X = df[["velocity", "amount", "noise"]].fillna(0)
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
classifier = LogisticRegression(random_state=7)
fs = ms.ReductionSelector(classifier, max_ap_loss=.005)
fs.fit(train,y.iloc[:1800])
print(fs.get_feature_names_out())
```

### См. также

[ReductionSelector](#ReductionSelector) · [reduction_path](#reduction_path)

<a id="ReductionSelector.get_params"></a>

## ReductionSelector.get_params

[К оглавлению](#contents)

**Параметры сокращения**

Возвращает параметры конструктора и при deep=True вложенной модели.

```python
ReductionSelector.get_params(deep=True)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `deep` | `bool` | `True` | Включить также параметры вложенных оценщиков, если они присутствуют. |

### Результат

`dict` — Возвращает параметры конструктора и при deep=True вложенной модели.

### Пример

Используется [таблица из примера](#data).

```python
from sklearn.linear_model import LogisticRegression
X = df[["velocity", "amount", "noise"]].fillna(0)
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
classifier = LogisticRegression(random_state=7)
fs = ms.ReductionSelector(classifier, max_ap_loss=.005)
print(fs.get_params(deep=False))
```

### См. также

[ReductionSelector](#ReductionSelector) · [reduction_path](#reduction_path)

<a id="ReductionSelector.set_params"></a>

## ReductionSelector.set_params

[К оглавлению](#contents)

**Изменить параметры**

Задаёт новые параметры модели или пути перед следующим fit.

```python
ReductionSelector.set_params(**params)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `**params` | `keyword arguments` | `—` | Имена и новые значения параметров конструктора. Изменения учитываются при следующем обучении. |

### Результат

`ReductionSelector` — Задаёт новые параметры модели или пути перед следующим fit.

### Пример

Используется [таблица из примера](#data).

```python
from sklearn.linear_model import LogisticRegression
X = df[["velocity", "amount", "noise"]].fillna(0)
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
classifier = LogisticRegression(random_state=7)
fs = ms.ReductionSelector(classifier, max_ap_loss=.005)
print(fs.set_params(estimator__C=.5, sizes=[2]))
```

### См. также

[ReductionSelector](#ReductionSelector) · [reduction_path](#reduction_path)

<a id="ReductionSelector.get_metadata_routing"></a>

## ReductionSelector.get_metadata_routing

[К оглавлению](#contents)

**Запрос метаданных**

Описывает передачу метаданных при обучении в Pipeline.

```python
ReductionSelector.get_metadata_routing()
```

### Результат

`MetadataRequest` — Описывает передачу метаданных при обучении в Pipeline.

### Пример

Используется [таблица из примера](#data).

```python
from sklearn.linear_model import LogisticRegression
X = df[["velocity", "amount", "noise"]].fillna(0)
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
classifier = LogisticRegression(random_state=7)
fs = ms.ReductionSelector(classifier, max_ap_loss=.005)
print(fs.get_metadata_routing())
```

### См. также

[ReductionSelector](#ReductionSelector) · [reduction_path](#reduction_path)

<a id="ReductionSelector.set_fit_request"></a>

## ReductionSelector.set_fit_request

[К оглавлению](#contents)

**Передача разбиения**

Настраивает маршрутизацию параметра split в совместимом пайплайне.

```python
ReductionSelector.set_fit_request(*, split='$UNCHANGED$')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `split` | `bool \| None \| str` | `'$UNCHANGED$'` | Запрос метаданных split в scikit-learn. Внутренние индексы должны соответствовать текущему фолду. |

### Результат

`ReductionSelector` — Настраивает маршрутизацию параметра split в совместимом пайплайне.

### Пример

Используется [таблица из примера](#data).

```python
from sklearn.linear_model import LogisticRegression
X = df[["velocity", "amount", "noise"]].fillna(0)
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
classifier = LogisticRegression(random_state=7)
fs = ms.ReductionSelector(classifier, max_ap_loss=.005)
from sklearn import config_context
with config_context(enable_metadata_routing=True):
    fs.set_fit_request(split=True)
    print(fs.get_metadata_routing())
```

### См. также

[ReductionSelector](#ReductionSelector) · [reduction_path](#reduction_path)

<a id="ReductionSelector.set_output"></a>

## ReductionSelector.set_output

[К оглавлению](#contents)

**Формат выхода**

Включает именованные выходы pandas внутри пайплайна.

```python
ReductionSelector.set_output(*, transform=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `transform` | `str \| None` | `None` | `default` сохраняет стандартный вывод, `pandas` запрашивает DataFrame. `None` оставляет прежнюю настройку. Для `polars` нужна поддержка соответствующей версии scikit-learn и установленный Polars. |

### Результат

`ReductionSelector` — Включает именованные выходы pandas внутри пайплайна.

### Пример

Используется [таблица из примера](#data).

```python
from sklearn.linear_model import LogisticRegression
X = df[["velocity", "amount", "noise"]].fillna(0)
y = df["fraud"]
train, future = X.iloc[:1800], X.iloc[1800:]
classifier = LogisticRegression(random_state=7)
fs = ms.ReductionSelector(classifier, max_ap_loss=.005)
fs.set_output(transform='pandas')
print(fs.fit_transform(train, y.iloc[:1800]).shape)
```

### См. также

[ReductionSelector](#ReductionSelector) · [reduction_path](#reduction_path)

<a id="compare_alerts"></a>

## compare_alerts

[К оглавлению](#contents)

**Парное сравнение решений при неизвестных исходах**

Для двух зафиксированных очередей на одних строках определяет, насколько сильно запоздалые метки ещё могут поменять разницу качества и расходов.

```python
mifsift.compare_alerts(y, baseline, candidate, *, available_at=None, cutoff=None,
    blocks=None, fp_cost=0.0, fn_cost=1.0, review_cost=0.0,
    baseline_feature_cost=0.0, candidate_feature_cost=0.0, sample_weight=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `y` | `array-like` | обязательный | Общие метки 0 или 1. Пропуски остаются неизвестными, но строки участвуют в расчёте. |
| `baseline` | `array-like` | обязательный | Замороженные решения действующей модели, 1 означает проверку, 0 означает пропуск. |
| `candidate` | `array-like` | обязательный | Решения новой модели 0/1 по тем же операциям в том же порядке. |
| `available_at` | `array-like \| None` | `None` | Когда исход стал известен. NaT считается неизвестным. Передавайте вместе с cutoff. |
| `cutoff` | `datetime-like \| None` | `None` | Строгая верхняя граница появления меток. Очереди должны быть уже сформированы к этому моменту. |
| `blocks` | `array-like \| None` | `None` | Идентификаторы групп без пропусков. При None получается один блок. Группы выводятся в порядке первого появления. |
| `fp_cost` | `float \| array-like` | `0.0` | Дополнительная цена ложной тревоги, общая или по строкам. |
| `fn_cost` | `float \| array-like` | `1.0` | Цена пропущенного положительного события, общая или по строкам. Для денежной полноты задаёт дополнительный вес положительных случаев. |
| `review_cost` | `float \| array-like` | `0.0` | Стоимость любой проверки независимо от исхода, одна или по строкам. |
| `baseline_feature_cost` | `float` | `0.0` | Цена расчёта признаков исходной модели на каждую строку. |
| `candidate_feature_cost` | `float` | `0.0` | Цена расчёта признаков новой модели на каждую строку. |
| `sample_weight` | `array-like \| None` | `None` | Известные неотрицательные веса строк для метрик и расходов. В каждом блоке сумма положительна, по умолчанию везде единицы. |

### Результат

`DataFrame` — По четыре строки на блок. Поле `metric` содержит total_cost, recall, fpr или monetary_recall. Колонки `baseline_lower`, `baseline_upper`, `candidate_lower`, `candidate_upper` ограничивают показатели каждой модели. `delta_lower` и `delta_upper` ограничивают парную разницу candidate минус baseline. Поля rows, known, pending, baseline_alerts, candidate_alerts, baseline_only, candidate_only, changed_pending содержат невзвешенные количества.

### Как читать status

observed означает отсутствие неизвестной массы для показателя. bounded допускает неизвестные исходы. may_be_undefined ограничивает только варианты с ненулевым знаменателем. При undefined дробь не определена ни при одном варианте и границы пусты.

### Границы применимости

Для каждой метрики перебираются допустимые крайние исходы по четырём парам решений на одной группе объектов. Метка одной строки одинакова для двух очередей. Требуются фиксированные решения, цены и веса. Это диапазон на заданных строках, без доверительного уровня, оценки будущего риска или причинного эффекта.

### Пример

Используется [таблица из примера](#data).

```python
early = ms.compare_alerts(
    [1, 0, None, None], [1, 1, 1, 1], [1, 0, 1, 0],
    fn_cost=[20, 2, 1, 9], fp_cost=1, review_cost=1,
).set_index("metric")
print(early[["status", "changed_pending", "delta_lower", "delta_upper"]])
assert early.loc["total_cost", ["delta_lower", "delta_upper"]].tolist() == [-4, 6]
assert early.loc["recall", "delta_lower"] == -0.5
```

### См. также

[allocate_alerts](#allocate_alerts) · [decision_cost](#decision_cost) · [audit_cutoff](#audit_cutoff) · [diagnose_drift](#diagnose_drift)

<a id="sequence_data"></a>

## Два формата истории

[К оглавлению](#contents)

В журнале `events` строка соответствует одной операции. В `cells` рядом с той же операцией хранятся до шести её предшественников по тому же клиенту. В примере вероятность события зависит от предыдущей суммы, поэтому статистика `last` имеет содержательный смысл.

### Подготовка примера

```python
import numpy as np
import pandas as pd
import mifsift as ms

# Восемь клиентов, каждый возвращается через 40 минут.
rng = np.random.default_rng(42)
n = 2400
events = pd.DataFrame({
    "client": np.arange(n) % 8,
    "at": pd.date_range("2025-01-01", periods=n, freq="5min"),
    "amount": rng.lognormal(3, 1, n),
})
previous = events.groupby("client")["amount"].shift()
p = 0.02 + 0.68 * (previous > 60)
events["fraud"] = rng.binomial(1, p)
events["channel"] = rng.choice(["pos", "atm", "app"], n, p=[0.6, 0.3, 0.1])
events["currency"] = rng.choice(["USD", "EUR"], n)
events["fee"] = np.round(events["amount"] * 0.01, 2)

# Те же события, но в ячейках хранится до шести прошлых наблюдений.
cells = events.copy()
rows = [np.arange(max(i % 8, i - 6 * 8), i, 8) for i in range(n)]
for source, dest in [
    ("amount", "past"), ("at", "when"), ("fraud", "labels"),
    ("channel", "channels"), ("currency", "currencies"),
]:
    values = events[source].to_numpy()
    cells[dest] = [values[idx] for idx in rows]
```

### Журнал событий

Задайте `entity='client'` и `time='at'`. Для каждой операции берётся прошлое этого клиента. Два платежа в 12:00 не попадают в историю друг друга. Для платежа в 12:01 оба уже в прошлом. Отсутствующие идентификаторы недопустимы.

### Массивы в ячейках

При `entity=None` укажите `sequences=['past']`. Подойдут одномерные списки, кортежи или массивы разной длины. Пустая ячейка означает отсутствие истории. Без дат ответственность за исключение текущего и будущих событий лежит на поставщике данных.

### Порядок и проверка дат

Задайте `timestamps='when'` и `time='at'`, чтобы проверить хронологию. Времена обязаны соответствовать порядку элементов и быть строго раньше текущего. При `order='newest_first'` все связанные массивы должны начинаться с самого свежего наблюдения. Длины значений и времени проверяются в каждой строке.

### Формат времени

Используйте datetime или ISO 8601. Числовые отметки заранее преобразуйте, например `pd.to_datetime(epoch, unit='s', utc=True)`. Даты с часовым поясом сравниваются как моменты времени. Не смешивайте их с датами без часового пояса.

### Текущая операция

Сумма текущего платежа может быть известна к моменту решения. Для её сравнения с прошлым задайте `current=True` в журнале или `current='amount'` при массивах. При `sequences=['amount']` в журнале можно передать `conditional=['amount']`, чтобы учесть текущую сумму в базовых входах. В формате массивов для текущей суммы нужна отдельная скалярная колонка.

### Когда форматы дают разные числа

Здесь массив содержит до шести предыдущих операций. Поэтому результаты для трёх последних операций можно сравнивать напрямую. Для окна `None` журнал обычно содержит более длинную историю.

### Пример

```python
params = dict(time="at", method="mi", windows=[3], aggregations=["last", "mean"])
a = ms.select_sequences(events, "fraud", ["amount"], entity="client", **params)
b = ms.select_sequences(cells, "fraud", ["past"], timestamps="when", **params)
left = a.set_index("aggregation").score.sort_index()
right = b.set_index("aggregation").score.sort_index()
np.testing.assert_allclose(left, right, atol=1e-12)
print(left)
```

### См. также

[Руководство по последовательностям](../SEQUENCES.md)

[select_sequences](#select_sequences) · [Окна и агрегаты истории](#sequence_features) · [Сегменты истории по категориям](#segments) · [Совпадение с текущей операцией](#same_as_current) · [Передача информации между рядами](#transfer_entropy) · [SequenceSelector](#SequenceSelector)

<a id="sequence_features"></a>

## Окна и агрегаты истории

[К оглавлению](#contents)

Обычный кандидат определяется источником, окном и статистикой. Для сегмента дополнительно задаются категориальный ключ и правило совпадения. Для короткой первой проверки перечислите `windows=[3, '1h']` и `aggregations=['last', 'mean', 'std']`.

### Граница окна

Число N ограничивает историю последними N событиями, включая события с пропусками. Длительность Δ задаёт интервал `[t − Δ, t)`. При t = 12:00 в часовое окно входит операция ровно в 11:00. Значение `None` использует всё доступное прошлое. Для окон времени с массивами нужны и `time`, и `timestamps`.

### Автоматические окна

При `windows='auto'` выбираются размеры 3, 5, 10, 20, 50, 100, 200, 500 и 1000, не превышающие максимальной глубины истории на этапе отбора. Если доступная глубина не совпала с последним размером или нет подходящих размеров, добавляется вся история. При наличии дат также проверяются интервалы 1 час, 6 часов, 1 день, 7 и 30 дней. В `method='auto'` контрольные строки на этот выбор не влияют.

### Выбор статистик

`aggregations='auto'` включает `count`, `mean`, `std`, `min`, `max`, `last`, `delta`, `trend`, `ewm`, `mean_shift` и `mean_ratio`. Режим `aggregations='all'` включает все обычные статистики. В обоих случаях `current` добавляет сравнения с текущим значением, а `feature_set='all'` — 12 свёрток. Явный список ограничивает расчёт указанными именами.

### Пропуски и нули

Сначала выбирается окно, затем обычные статистики используют только конечные числа внутри него. Бесконечность рассматривается как пропуск. Если таких чисел нет, `count` даёт 0, остальные обычные статистики — пропуск. Деление на ноль также даёт пропуск.

### Два соседних окна

Сравнение средних между двумя непересекающимися окнами показывает смену уровня ряда. Например, для четырёх последних сумм `[2, 4, 6, 8]` и окна 2 средние равны 3 и 7. Значение `mean_shift` равно 4, `mean_ratio` — 7/3. Для окна `None` предшествующего интервала нет, эти две статистики пропускаются.

### Свёртки

При `feature_set='all'` доступны фиксированные фильтры по тройкам a, b, c с шагом d позиций. Учитываются только тройки с тремя конечными значениями в исходных позициях. Положительный отклик `rise` означает рост от a к c. Положительный `peak` означает, что b выше среднего соседних точек. Суффикс `ppv` обозначает долю положительных откликов, независимо от меток класса.

### Пример

Используется [таблица из примера](#sequence_data).

```python
table = ms.select_sequences(
    cells, "fraud", ["past"], time="at", timestamps="when",
    current="amount", method="mi", windows=[5], feature_set="all",
    aggregations=["mean", "current_ratio", "conv_rise_d2_ppv"],
)
print(table[["aggregation", "median_events", "coverage", "score"]])
```

### Уровень, разброс и динамика

| Имя | Интерпретация |
|---|---|
| `count` | Число конечных значений в окне. При пустой истории равно нулю. |
| `sum` | Сумма конечных значений. В пустом окне возвращается пропуск. |
| `mean` | Арифметическое среднее. |
| `std` | Стандартное отклонение с делением на число наблюдений (`ddof=0`). У единственного наблюдения равно нулю. |
| `min` | Минимум. |
| `max` | Максимум. |
| `median` | Медиана с линейной интерполяцией. |
| `q25` | Первый квартиль с линейной интерполяцией. |
| `q75` | Третий квартиль с линейной интерполяцией. |
| `iqr` | Межквартильный размах `q75 − q25`. |
| `mad` | Медиана абсолютных отклонений от медианы без поправочного множителя. |
| `last` | Самое свежее конечное значение до текущего события. |
| `first` | Самое раннее конечное значение окна. |
| `delta` | Изменение от начала к концу окна, `last − first`. |
| `trend` | Наклон линейной регрессии на порядковый номер среди значений без пропусков. Нужны хотя бы две точки. Единица шага — наблюдение. |
| `ewm` | Взвешенное среднее с весами 1, ½, ¼ и далее от последнего конечного значения к первому. Сумма делится на сумму весов. |
| `entropy` | Эмпирическая энтропия частот точных значений в натах. Если все n наблюдений различны, она равна ln n, даже для плавно растущего ряда. |
| `unique` | Число различных конечных значений. |
| `positive_rate` | Доля значений строго больше нуля. К частоте целевого класса эта величина отношения не имеет. |
| `change_rate` | Доля соседних пар с разными значениями после удаления пропусков. Нужна хотя бы одна пара. |
| `autocorr` | Корреляция Пирсона между двумя копиями ряда со сдвигом на одно наблюдение. Нужны хотя бы три значения и ненулевой разброс обоих векторов. |
| `up_streak` | Число последовательных строгих увеличений в конце окна. Для `[2, 1, 3, 5]` ответ равен двум. |
| `last_zscore` | `(last − mean) / std`. Последнее наблюдение входит и в среднее, и в разброс. |

### Сравнение с текущим значением

| Имя | Интерпретация |
|---|---|
| `current_delta` | Текущее значение x за вычетом среднего по прошлому окну. |
| `current_ratio` | `x / mean`. Значение 2 означает, что текущий уровень вдвое выше среднего по положительным суммам. |
| `current_zscore` | `(x − mean) / std`. Текущая операция не входит в опорные статистики. |
| `current_robust_zscore` | `(x − median) / (1.4826 × mad)`. Медиана и MAD уменьшают влияние больших выбросов в истории. |

### Сравнение с предыдущим окном

| Имя | Интерпретация |
|---|---|
| `mean_shift` | Среднее в последнем окне минус среднее в непосредственно предшествующем непересекающемся окне той же ширины. |
| `mean_ratio` | Среднее в последнем окне, делённое на среднее в таком же непосредственно предшествующем окне. |

### Свёртки по тройкам

| Имя | Интерпретация |
|---|---|
| `conv_rise_d1_ppv` | Доля положительных откликов. Отклик `c − a` для тройки с шагом 1. Нужно минимум 3 позиций. |
| `conv_rise_d1_max` | Наибольший отклик. Отклик `c − a` для тройки с шагом 1. Нужно минимум 3 позиций. |
| `conv_rise_d2_ppv` | Доля положительных откликов. Отклик `c − a` для тройки с шагом 2. Нужно минимум 5 позиций. |
| `conv_rise_d2_max` | Наибольший отклик. Отклик `c − a` для тройки с шагом 2. Нужно минимум 5 позиций. |
| `conv_rise_d4_ppv` | Доля положительных откликов. Отклик `c − a` для тройки с шагом 4. Нужно минимум 9 позиций. |
| `conv_rise_d4_max` | Наибольший отклик. Отклик `c − a` для тройки с шагом 4. Нужно минимум 9 позиций. |
| `conv_peak_d1_ppv` | Доля положительных откликов. Отклик `2b − a − c` для тройки с шагом 1. Нужно минимум 3 позиций. |
| `conv_peak_d1_max` | Наибольший отклик. Отклик `2b − a − c` для тройки с шагом 1. Нужно минимум 3 позиций. |
| `conv_peak_d2_ppv` | Доля положительных откликов. Отклик `2b − a − c` для тройки с шагом 2. Нужно минимум 5 позиций. |
| `conv_peak_d2_max` | Наибольший отклик. Отклик `2b − a − c` для тройки с шагом 2. Нужно минимум 5 позиций. |
| `conv_peak_d4_ppv` | Доля положительных откликов. Отклик `2b − a − c` для тройки с шагом 4. Нужно минимум 9 позиций. |
| `conv_peak_d4_max` | Наибольший отклик. Отклик `2b − a − c` для тройки с шагом 4. Нужно минимум 9 позиций. |

### См. также

[Руководство по последовательностям](../SEQUENCES.md)

[select_sequences](#select_sequences) · [Два формата истории](#sequence_data) · [Сегменты истории по категориям](#segments) · [Последние события или совпадения](#segment_window) · [Результат отбора по истории](#sequence_report) · [SequenceSelector](#SequenceSelector)

<a id="segments"></a>

## Сегменты истории по категориям

[К оглавлению](#contents)

Чтобы получить сумму покупок в магазине, передайте числовую серию `amount` и попросите оставить события с `channel='pos'`. Та же операция поддерживает составные ключи, частые категории и сравнение с текущей строкой.

[Как выбрать окно](#segment_window) · [Текущий ключ](#same_as_current) · [Все параметры](#select_sequences)

### Заранее известные значения

Запись `segments={'channel': ['pos', 'atm']}` создаёт отдельные признаки для магазинов и банкоматов. Для пары полей используйте `segments={('channel', 'currency'): [('pos', 'USD')]}`. Тогда в расчёт попадут только платежи, одновременно удовлетворяющие обоим условиям. Явные значения задаются строками или конечными числами. Категории `'1'` и `1` различаются.

### Частые категории

Задайте `segments='channel'`, чтобы автоматически выбрать до `max_segments` самых частых значений. В `segments=['channel', ('channel', 'currency')]` лимит применяется отдельно к каналам и к парам. Цель для подсчёта частот не используется. При `method='auto'` доступен только первый период отбора. При прямой оценке отбору доступна переданная таблица, поэтому будущие строки отделите заранее.

### Какие события учитываются в частотах

В журнале каждое событие, доступное как прошлое хотя бы для одной строки отбора, учитывается один раз. В массивах подсчитываются все позиции в историях строк отбора. Копии одной операции в массивах разных строк могут повлиять на частоты несколько раз. При равной частоте приоритет получает первое вхождение в подготовленном потоке. Если список категорий должен совпадать между форматами, задайте его явно.

### Совместное применение

В словаре можно сочетать фиксированные и автоматические ключи, например `{'channel': ['pos'], 'currency': 'auto'}`. Сравнение с текущей категорией задаётся независимо в `same_as_current`. Остальные колонки таблицы сами по себе фильтров не создают. Категорию в составе существующей модели укажите дополнительно в `conditional`.

### Разные статистики для разных источников

В `aggregations` укажите статистики всей истории, в `segment_aggregations` — статистики совпавших событий. В каждой группе можно передать общий список или словарь по числовым сериям. Источник, отсутствующий в словаре, пропускается в этой группе. Если нужны только сегменты, задайте `aggregations=[]`.

### Какие статистики доступны

В `segment_aggregations='auto'` входят `count`, `sum`, `mean`, `count_share` и `sum_share`. В режиме `'all'` доступны 23 обычных статистики, обе доли и при наличии `current` ещё четыре сравнения с текущим числом. Свёртки, `mean_shift` и `mean_ratio` применяются только к истории без фильтра категории.

### Как читать отчёт

Сравните `match_rate` и `coverage`. Если во всём окне не нашлось нужной категории, её оборот равен нулю. Поэтому у суммы может быть полное покрытие даже для очень редкой категории. Пример имени колонки — `amount__sum__5__by_channel=pos__global`. Для программного разбора используйте поля `segment_by`, `segment_mode` и `segment_value`. Вынесите проверку нового списка на следующий период.

### Пример

Используется [таблица из примера](#sequence_data).

```python
report = ms.select_sequences(
    events, "fraud", ["amount", "fee"], entity="client", time="at",
    windows=[5], method="mi", top_k=4,
    aggregations={"fee": ["mean"]},
    segments={"channel": ["pos", "atm"], ("channel", "currency"): "auto"},
    max_segments=2,
    segment_aggregations={"amount": ["sum", "sum_share"]},
)
fields = ["sequence", "aggregation", "segment_by", "segment_value",
          "segment_mode", "match_rate", "coverage", "score"]
print(report[fields])
```

### Доли в сегменте

| Имя | Интерпретация |
|---|---|
| `count_share` | Число конечных значений в совпавших событиях, делённое на число конечных значений во всём соответствующем окне. |
| `sum_share` | Сумма конечных значений в совпавших событиях, делённая на сумму по тому же исходному окну. Граница для знаменателя зависит от `segment_window`. |

### См. также

[Руководство по последовательностям](../SEQUENCES.md)

[Сегменты истории](../SEGMENTS.md)

[select_sequences](#select_sequences) · [Совпадение с текущей операцией](#same_as_current) · [Последние события или совпадения](#segment_window) · [Окна и агрегаты истории](#sequence_features) · [Результат отбора по истории](#sequence_report) · [SequenceSelector](#SequenceSelector)

<a id="same_as_current"></a>

## Совпадение с текущей операцией

[К оглавлению](#contents)

Для платежа в евро можно посчитать сумму прошлых платежей клиента в той же валюте. Значение для сравнения меняется от строки к строке. В расчёт по-прежнему входят только более ранние операции.

### Журнал

Задайте `same_as_current='channel'` для того же канала. Список `['channel', ('channel', 'currency')]` добавит сравнение по паре из канала и валюты. Совпадать должны все поля составного ключа. Для расчёта обеих версий укажите оба ключа явно.

### Массивы

В `same_as_current={'channels': 'channel'}` слева указана колонка с массивом прошлых категорий, справа — текущая категория одной операции. Для нескольких полей используйте кортежи одинаковой длины, например `{('channels', 'currencies'): ('channel', 'currency')}`. Для фиксированных или автоматических сегментов ключ в `segments` также задаётся именем массива исторических категорий.

### Выравнивание

Для каждой числовой истории укажите соответствующие ей категории тех же событий, в тех же позициях и том же порядке времени. При `order='newest_first'` разверните согласованно значения, категории и даты. В одной строке длины связанных массивов должны совпадать. Не удаляйте элемент лишь из одного массива, даже если его значение отсутствует.

### Что известно при прогнозе

`same_as_current` берёт текущие категории для фильтра. Аргумент `current` служит отдельной цели — сравнению текущего числа со статистиками совпавших событий. Например, `current_delta` показывает, насколько текущая сумма отличается от среднего по выбранной категории. Обе возможности требуют доступности соответствующих полей в момент принятия решения.

### Нет значения или нет совпадений

События с пропущенной частью ключа не совпадают даже с другим пропуском. Когда текущий ключ неизвестен, результат сравнения по нему равен `NaN`, включая `count`. Если ключ известен, но встречается впервые, совпадений ноль. Обычная статистика по всей истории и фиксированные группы могут оставаться доступными.

### Пример

Используется [таблица из примера](#sequence_data).

```python
options = dict(
    time="at", windows=[5], method="mi", aggregations=[],
    segment_aggregations=["count", "sum", "sum_share"],
)
log = ms.select_sequences(
    events, "fraud", ["amount"], entity="client",
    same_as_current=[("channel", "currency")], **options,
)
arrays = ms.select_sequences(
    cells, "fraud", ["past"], timestamps="when",
    same_as_current={("channels", "currencies"): ("channel", "currency")},
    **options,
)
for field in ("match_rate", "coverage", "score"):
    a = log.set_index("aggregation")[field].sort_index()
    b = arrays.set_index("aggregation")[field].sort_index()
    np.testing.assert_allclose(a, b, atol=1e-12)
print(log[["aggregation", "match_rate", "coverage", "score"]])
```

### См. также

[Руководство по последовательностям](../SEQUENCES.md)

[Сегменты истории](../SEGMENTS.md)

[Сегменты истории по категориям](#segments) · [Последние события или совпадения](#segment_window) · [Два формата истории](#sequence_data) · [select_sequences](#select_sequences) · [SequenceSelector.transform](#SequenceSelector.transform)

<a id="segment_window"></a>

## Последние события или совпадения

[К оглавлению](#contents)

При ширине N можно сначала взять последние N операций клиента и найти среди них нужную категорию. Можно также взять последние N операций этой категории. Параметр `segment_window` позволяет проверить обе формулировки.

### Пример с пятью операциями

Пусть по порядку от старых событий к новым прошли суммы `[10, 20, 30, 40, 50]`. Каналы соответственно `[pos, atm, atm, pos, atm]`. Ищем операции `pos` при `windows=[2]`. Текущий платёж лежит за пределами этих пяти событий.

### Окно по всем операциям

В режиме `'global'` берутся последние две суммы, 40 и 50. Совпала одна операция с суммой 40. Поэтому `count_share = 1/2`, а `sum_share = 40/90`. Результат показывает, насколько заметен канал в недавней активности клиента.

### Окно по совпадениям

В режиме `'segment'` берутся последние две суммы в канале `pos`, то есть 10 и 40. Знаменатель учитывает все события от более раннего из этих совпадений и до момента прогноза. Поэтому `count_share = 2/5` и `sum_share = 50/150`. Если совпадений меньше N, для знаменателя используется всё доступное прошлое.

### Оба режима и календарные интервалы

Значение `'both'` создаёт обе версии для целочисленного N. Для окна по длительности и `None` обе версии эквивалентны. В отчёте останется одна с `segment_window='global'`. Если используете `context`, для N совпадений могут понадобиться события гораздо старше последних N операций.

### Суммы и пропуски

В числителе и знаменателе долей учитываются только конечные числа. При отсутствии совпадений `count` и `sum` по сегменту равны нулю. При наличии совпадений с одними пропусками `count` равен нулю, `sum` — пропуску. Нулевой знаменатель даёт `NaN`. Если суммы могут быть отрицательными, `sum_share` может выходить за диапазон от 0 до 1.

### Пример

Используется [таблица из примера](#sequence_data).

```python
report = ms.select_sequences(
    events, "fraud", ["amount"], entity="client", time="at",
    method="mi", windows=[2, "6h"], aggregations=[],
    segments={"channel": ["pos"]}, segment_window="both",
    segment_aggregations=["sum", "count_share", "sum_share"],
)
print(report[["window", "segment_window", "aggregation", "match_rate", "score"]])
```

### См. также

[Руководство по последовательностям](../SEQUENCES.md)

[Сегменты истории](../SEGMENTS.md)

[Сегменты истории по категориям](#segments) · [Совпадение с текущей операцией](#same_as_current) · [Два формата истории](#sequence_data) · [Результат отбора по истории](#sequence_report) · [SequenceSelector.transform](#SequenceSelector.transform)

<a id="transfer_entropy"></a>

## Передача информации между рядами

[К оглавлению](#contents)

Задайте `method='transfer_entropy'` внутри `select_sequences`, чтобы проверить связь статистики истории с текущей меткой сверх того, что уже известно из прежних меток и базовых признаков.

### Какой вопрос решается

Для агрегата A, текущей цели Y, доступных прошлых меток L и известных входов Z оценивается условная связь `I(A; Y | L, Z)` после дискретизации. Оценивается конкретное представление истории. Положительное значение не доказывает причинного влияния. Нормировку и поправку на случайное совпадение проверяйте так же, как у `mi`.

### Две временные отметки

Пусть операция совершена в 09:00, а её метка пришла в 11:00. При прогнозе в 10:30 сумму уже можно учитывать, исход ещё неизвестен. В 11:00 метка также недоступна, так как время получения должно быть строго меньше времени прогноза. В 11:01 метка доступна.

### Что именно считается последним

Из доступных к текущему моменту исходов берутся `label_lags` последних по времени операции. Если результат старой операции пришёл позже более свежего, приоритет у свежей операции. Допустимо от 1 до 32 лагов. Чем их больше, тем реже повторяются условные состояния.

### Журнал

При заданном `entity` прошлые метки извлекаются из цели. Передайте либо задержку `label_delay`, либо колонку `label_available_at`. Дата получения не может предшествовать событию. `NaT` означает неизвестный исход. Если метка доступна сразу после операции, задайте `label_delay='0s'` явно.

### Массивы

Укажите `target_history` с прошлыми метками в тех же классах, что у цели. Нужны общий столбец `timestamps` и текущий `time`. Длины истории, дат и массива моментов получения должны совпадать. Если указана фиксированная задержка, массив моментов получения не нужен.

### Выбор и применение

Предыдущие метки нужны для оценки связи на обучении. Они не добавляются в выходные колонки как признаки. Если к моментам прогнозов не было известно ни одной прошлой метки, этот режим неприменим. Для проверки без такой поправки выберите `method='mi'`.

### Условия и ограничения

Для `transfer_entropy` используются совместные группы. Вариант `Config(conditioning='risk')` и аргумент `baseline` не поддерживаются. Если нужно учесть замороженный скор, положите его в отдельный столбец и перечислите его в `conditional`. При слишком большом числе совместных состояний сократите `label_lags` или упростите дискретизацию.

### Пример

Используется [таблица из примера](#sequence_data).

```python
params = dict(
    time="at", method="transfer_entropy", label_delay="45min",
    label_lags=1, windows=[3], aggregations=["last", "mean"],
)
log = ms.select_sequences(events, "fraud", ["amount"], entity="client", **params)
arrays = ms.select_sequences(
    cells, "fraud", ["past"], timestamps="when", target_history="labels", **params,
)
for report in (log, arrays):
    print(report[["aggregation", "score", "selected"]])
```

### См. также

[Руководство по последовательностям](../SEQUENCES.md)

[select_sequences](#select_sequences) · [Два формата истории](#sequence_data) · [Результат отбора по истории](#sequence_report) · [mi](#mi) · [Как нормировать MI](#normalization)

<a id="sequence_report"></a>

## Результат отбора по истории

[К оглавлению](#contents)

В отчёте одна строка соответствует одной созданной колонке. Сначала найдите источник, статистику и ширину окна, затем проверьте полноту значений и только после этого интерпретируйте оценку.

### Как сравнивать длины

Сопоставляйте вложенные окна одного типа для одной статистики, одного сегмента и одного правила `segment_window`. Значение `incremental_mi` показывает остаточную связь с целью у более широкого окна при известном узком. Это сырая условная MI в натах, её нельзя получить вычитанием двух нормированных `score`. Она не выделяет вклад отдельных событий и не означает прироста AP.

### Обычные и сегментные признаки

Поля сегментов заполняются только для признаков с фильтром по категории. У остальных строк они отсутствуют или пусты. Например, `coverage=1` и `match_rate=0.1` у `count` означают, что число совпадений вычислено везде, но лишь в 10% строк оно могло быть положительным.

### Выбор и решение

При `method='mi'` в отбор поступает вся таблица. В `method='auto'` первичный рейтинг относится к начальной части данных. Итоговый `rank` сначала выделяет выбранные и предложенные колонки, затем учитывает `model_rank` и `screen_rank`. Полную проверку смотрите в `report.attrs['audit']`, список выбранных имён — в `report.attrs['features_to_add']`.

### Фильтры и причины

`low_coverage` обозначает долю конечных значений ниже `min_coverage`. В `auto` причина `outside_shortlist` указывает на отсечение после первичной проверки, `audit_rejected` — на отклонение предложения на контроле. При `provisional` агрегат включён предварительно. Для просмотра отклонённых кандидатов оставьте `selected_only=False`.

### Один и тот же сигнал

Прямой `mi` оценивает каждое сочетание окна и статистики отдельно. В `auto` точные копии исключаются до ограничения короткого списка. Если в одной строке видите `reason='duplicate_window'`, найдите представителя по имени из `duplicate_of`. Совпадение на начальном периоде не гарантирует совпадения на будущих данных.

### Надёжность

При `p_value=True` поправка на множественные проверки учитывает сетку кандидатов. Для журнала событий и `transfer_entropy` выводится предупреждение. Из-за перекрытия историй наблюдения зависимы, поэтому p-value и интервалы на основе строк здесь имеют разведочный смысл. Поправка FDR сама по себе эту зависимость не устраняет. Сопоставьте эффект на следующих периодах.

### Пример

Используется [таблица из примера](#sequence_data).

```python
report = ms.select_sequences(
    events, "fraud", ["amount"], entity="client", time="at",
    method="mi", windows=[3, 5, 10], aggregations=["mean", "std"],
)
columns = ["aggregation", "window", "previous_window", "incremental_mi", "score"]
print(report[columns].sort_values(["aggregation", "window"]))
```

### Описание кандидата

| Имя | Интерпретация |
|---|---|
| `sequence` | Исходная колонка истории. Одна колонка может дать много проверяемых признаков. |
| `aggregation` | Название преобразования, например `mean` или `current_zscore`. |
| `window` | Размер окна по числу событий, длительность окна или `'all'` для всей доступной истории. |
| `window_kind` | `events` — последние N событий, `time` — интервал времени, `all` — история без ограничения. |
| `interpretable` | Признак простой статистики. У свёрток равен `False`. |
| `coverage` | Доля строк, для которых агрегат дал конечное число. При низкой доле проверьте, хватает ли истории и не обнуляется ли знаменатель. |
| `median_events` | Медиана числа событий в окне. В сегменте учитываются только совпавшие операции. События с пропусками в числовых значениях занимают место в окне. Число конечных наблюдений показывает агрегат `count`. |
| `aggregation_ms` | Время расчёта агрегата в миллисекундах без подготовки входа, границ окна и отбора. Общие вычисления учитываются у первого запросившего их агрегата. Это ориентир для пакетного расчёта, а не задержка обработки одной строки. |
| `previous_window` | Предыдущее более узкое окно той же серии и статистики при сравнении по MI. Интервалы времени сравниваются отдельно. Вся история продолжает ряд окон по числу событий. |
| `incremental_mi` | Сырая условная MI в натах для более широкого окна при известном значении узкого. Пропуск возможен при отсутствии предшественника или превышении `Config.max_strata`. |
| `transfer_entropy` | Сырая оценка условной связи в натах с учётом доступных меток прошлого. Для ранжирования используется `score` с выбранными поправкой и нормировкой. |
| `label_lags` | Число запрошенных прошлых исходов, участвующих в условии `transfer_entropy`. |
| `label_coverage` | Доля строк, в которых к моменту прогноза уже известно не менее `label_lags` прошлых исходов. |

### Сегменты

| Имя | Интерпретация |
|---|---|
| `segment_by` | Имя категориального столбца или кортеж имён для составного ключа. |
| `segment_value` | Фиксированная категория или кортеж значений. Для сравнения с текущей строкой фиксированное значение отсутствует. |
| `segment_mode` | Способ задания значения. `fixed` обозначает явный список, `auto` — частые категории, `current` — совпадение с текущей строкой. |
| `segment_window` | Порядок применения ограничения. `global` задаёт общее окно с последующей фильтрацией, `segment` — окно по последним совпадениям. |
| `match_rate` | Доля строк, для которых в окне найдено хотя бы одно совпадение по категории. Считается до удаления пропущенных числовых значений. |

### Рейтинг и решение

| Имя | Интерпретация |
|---|---|
| `method` `feature` | Метод оценки и имя сгенерированной колонки вида `amount__mean__3`. Если такое имя уже есть во входной таблице, переименуйте исходную колонку до вызова. |
| `metric` `score` `rank` | Шкала, значение и ранг кандидата. В `auto` балл показывает первичную связь по MI, а качество выбранного набора показывает `audit_gain`. |
| `selected` `reason` | Включение в ответ и причина решения. Для автоматического режима дополнительно проверьте статус набора. |
| `screen_rank` | Положение в исходном рейтинге MI до проверки набора в `auto`. |
| `shortlisted` | Агрегат прошёл первичную проверку и был передан на сравнение наборов. |
| `duplicate_of` | В режиме `auto` — имя представителя группы точно совпавших значений агрегатов на этапе первичного отбора. Для исключённой копии в `reason` указывается `duplicate_window`. |
| `model_rank` | Позиция в итоговом рейтинге `recommend`. Для кандидатов вне короткого списка не определена. |
| `proposed` | В `auto` показывает, входил ли кандидат в предложение до контроля. |
| `decision` | Решение о предложенном наборе после проверки. Предварительный список требует отдельной проверки на будущем периоде. |
| `audit_gain` | Выигрыш всего предложения на отложенной части в единицах итоговой метрики. Общая величина повторяется на строках. |

### Словарь report.attrs

| Имя | Интерпретация |
|---|---|
| `features_to_add` | Список выбранных имён. При использовании предварительных предложений дополнительно смотрите статус контроля. |
| `n_candidates` | Число проверенных агрегатов до фильтрации вывода через `selected_only`. |
| `n_discovery` | Число строк на этапе первичного отбора. При `auto` может уменьшиться из-за задержки разметки. |
| `audit` | Словарь итоговой проверки в режиме `auto`. Поля `decision`, `confirmed` и `gain` описывают статус и выигрыш. В отсутствие подходящего предложения решение `empty`, число проверенных строк равно нулю. |

### См. также

[Руководство по последовательностям](../SEQUENCES.md)

[select_sequences](#select_sequences) · [Окна и агрегаты истории](#sequence_features) · [Сегменты истории по категориям](#segments) · [Последние события или совпадения](#segment_window) · [Контроль на будущем периоде](#sequence_validation) · [report](#report) · [Значимость и интервалы](#inference)

<a id="sequence_validation"></a>

## Контроль на будущем периоде

[К оглавлению](#contents)

При `method='auto'` история участвует в трёх разных этапах. По первым строкам строятся кандидаты, на следующем отрезке сравниваются предложения, а на контрольном оценивается один выбранный набор.

### Границы

Доли по умолчанию близки к 60%, 20% и 20%. Во всех трёх частях нужны оба класса. При наличии `time` границы проходят между разными отметками времени. Без `time` используется порядок строк. В `split` передавайте три массива позиций исходной таблицы. Можно оставлять зазоры между частями.

### Задержка разметки

Если задана `label_delay` или колонка `label_available_at`, для отбора и подбора исключаются строки с метками, ещё не известными к началу следующего периода. В `auto` это ограничение определяет доступные строки обучения. Прошлые значения целевой метки не становятся признаками.

### Ограничение перебора

После оценки по MI и удаления точных дублей сравнивается до `max(shortlist_size, top_k)` агрегатов. Внутренний `recommend` использует поиск по предложениям `final_methods`. По умолчанию допускается до пяти новых колонок из короткого списка до 24. Итоговый критерий задаёт `metric`.

### Полнота значений

Задайте `min_coverage=0.8`, чтобы не использовать агрегат, вычислимый менее чем на 80% строк начальной выборки. На старте у клиента может быть слишком мало событий, особенно для свёрток и сравнения соседних окон. Проверьте долю пропусков повторно на данных следующего периода.

### Как применять

Положительный эффект на контроле относится ко всему зафиксированному предложению. Для автоматического применения задайте `on_failure='reject'` и предусмотрите пустой ответ. Если меняете окна и настройки, оцените результат на ещё одном, внешнем периоде.

### Память

Режимы `mi`, `conditional_mi`, `transfer_entropy` и первый этап `auto` обрабатывают агрегаты блоками размера `Config.feature_batch_size`. Для сравнения предложений потребуются значения короткого списка. Для остальных скалярных методов учитывайте память под матрицу всех агрегатов. Для первого прогона ограничьте список источников, окон и статистик.

### Пример

Используется [таблица из примера](#sequence_data).

```python
report = ms.select_sequences(
    events.iloc[:1800], "fraud", ["amount"], entity="client", time="at",
    windows=[3, 10], aggregations=["mean", "last", "std"],
    method="auto", final_methods=["mi", "mrmr"], top_k=2, min_coverage=0.8,
    on_failure="reject", device="cpu",
)
print(report.attrs["features_to_add"])
audit = report.attrs["audit"]
print(audit["decision"], audit["gain"])
```

### См. также

[Руководство по последовательностям](../SEQUENCES.md)

[select_sequences](#select_sequences) · [Результат отбора по истории](#sequence_report) · [SequenceSelector](#SequenceSelector) · [recommend](#recommend) · [Порядок и разбиения](#time) · [audit](#audit)

<a id="select_sequences"></a>

## select_sequences

[К оглавлению](#contents)

**Отбор признаков из истории событий**

Постройте агрегаты последовательностей и проверьте, какие из них добавляют информацию о цели. Передайте либо готовые массивы по строкам, либо журнал событий с идентификатором и временем.

[Формат данных](#sequence_data) · [Сегменты](#segments) · [Поля отчёта](#sequence_report) · [Применить к новым данным](#SequenceSelector) · [Готовые признаки](#select)

```python
mifsift.select_sequences(data, target, sequences, conditional=None, *,
    entity=None, time=None, timestamps=None, order='oldest_first', current=None,
    windows='auto', aggregations='auto', feature_set='interpretable',
    segments=None, same_as_current=None, segment_aggregations='auto',
    segment_window='global', max_segments=5, method='auto', target_history=None,
    label_available_at=None, label_delay=None, label_lags=1, min_coverage=0.0,
    top_k=5, shortlist_size=24, final_methods=('mi', 'mrmr', 'extra_trees',
    'permutation'), final_model='boost', metric='ap', metric_data=None,
    greater_is_better=True, on_failure='warn', split=None, cv=3, baseline=None,
    baseline_kind='logit', positive_label=None, device='auto', random_state=42,
    p_value=False, n_bootstrap=999, confidence_level=0.95, filter_by_q=False,
    alpha=0.05, selected_only=False, columns='all', config=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `data` | `pandas.DataFrame` | обязательный | Таблица текущих событий. Строки с массивами и длинные таблицы используют разные способы задания истории. |
| `target` | `Hashable \| array-like` | обязательный | Имя столбца или одномерный вектор меток без пропусков. Индекс Series должен совпадать с индексом таблицы в том же порядке. |
| `sequences` | `str \| Sequence[str]` | обязательный | Непустые имена числовых источников истории без повторов. Укажите колонки с массивами или колонки отдельных событий в зависимости от `entity`. |
| `conditional` | `str \| Sequence[str] \| None` | `None` | Готовые скалярные входы базовой модели. В длинной таблице текущая сумма может одновременно быть входом базы и источником истории. В число отбираемых агрегатов базовые входы не входят. |
| `entity` | `str \| None` | `None` | Имя столбца с идентификатором объекта. При заданном `entity` одна строка соответствует событию, `time` обязателен. Без `entity` каждая ячейка источника содержит историю своей строки. |
| `time` | `str \| None` | `None` | Столбец текущего времени события. Нужен для длинной таблицы, датированных массивов и проверки доступности прошлых меток. |
| `timestamps` | `str \| Mapping[str, str] \| None` | `None` | Для массивов — колонка дат прошлых событий или соответствие источников колонкам дат, например `{'past': 'when'}`. Длины дат и значений в строке должны совпадать. |
| `order` | `str` | `'oldest_first'` | Порядок элементов в массивах. `oldest_first` означает от старого к новому, `newest_first` — от нового к старому. Поддерживайте одинаковый порядок значений и временных отметок. |
| `current` | `bool \| str \| Mapping[str, str] \| None` | `None` | Текущее значение для сравнения с историей. В длинной таблице `True` берёт значение исходной колонки этой строки. Для массивов укажите отдельное числовое поле или соответствие вида `{'past': 'amount'}`. Включайте только то, что известно в момент прогноза. |
| `windows` | `int \| str \| None \| Sequence[int \| str \| None]` | `'auto'` | `'auto'` подбирает окна по доступной для отбора истории. Явный список `[3, '1h', None]` задаёт три последних события, последний час и всю доступную историю. Для длительностей нужны временные отметки. Повторять эквивалентные окна нельзя. |
| `aggregations` | `str \| Sequence[str] \| Mapping` | `'auto'` | Обычные статистики без фильтра по категории. `'auto'` задаёт компактный набор, `'all'` — все преобразования с учётом `feature_set` и `current`. Можно задать список либо словарь по числовым источникам, например `{'amount': ['mean', 'std']}`. В словаре отсутствующие источники пропускаются. Чтобы оставить только признаки по сегментам, укажите `[]`. |
| `feature_set` | `str` | `'interpretable'` | `'interpretable'` ограничивает набор простыми статистиками истории. `'all'` также допускает свёртки по истории без фильтра категории. На агрегаты сегментов этот параметр не влияет. |
| `segments` | `str \| Sequence \| Mapping \| None` | `None` | Ключи группировки прошлых событий. `'channel'` ищет частые каналы, `['channel', ('channel', 'currency')]` также проверяет пары. Словарь `{'channel': ['pos', 'atm']}` перечисляет фиксированные значения. Можно сочетать с `same_as_current`. |
| `same_as_current` | `str \| Sequence \| Mapping \| None` | `None` | Оставить в истории события с тем же ключом, что у текущей строки. В журнале задайте, например, `'channel'`. Для массивов сопоставьте колонкам истории текущие скалярные поля через `{'channels': 'channel'}`. Неизвестный текущий ключ даёт пропуск. |
| `segment_aggregations` | `str \| Sequence[str] \| Mapping` | `'auto'` | Статистики внутри сегментов. `'auto'` даёт `count`, `sum`, `mean`, `count_share` и `sum_share`. `'all'` добавляет остальные простые статистики и доступные сравнения с `current`. Свёртки и сравнения соседних окон не поддерживаются. Для отдельных серий передайте словарь вида `{'amount': ['sum_share']}`. |
| `segment_window` | `str` | `'global'` | `'global'` выбирает совпадения среди N последних событий. `'segment'` ищет последние N совпадений, при необходимости просматривая более ранние события. `'both'` строит оба варианта. Для интервалов времени и всей истории создаётся один вариант `global`. |
| `max_segments` | `int` | `5` | Положительный предел числа автоматически выбранных значений для каждого ключа отдельно. При составном ключе считаются частоты кортежей. Явные списки значений и сравнения с текущим ключом задаются независимо. |
| `method` | `str` | `'auto'` | `'auto'` для бинарной цели сочетает отбор по MI с проверкой набора через `recommend`. `'conditional_mi'` — синоним `'mi'`, в обоих случаях условие задаётся через `conditional`. `'transfer_entropy'` учитывает также известные исходы прошлых событий. Допустимо одно имя скалярного метода из `METHODS`. Списки методов здесь не принимаются. |
| `target_history` | `str \| None` | `None` | Для `transfer_entropy` с массивами укажите столбец массивов прошлых меток в исходных классах. Обязателен общий столбец `timestamps`. В длинной таблице оставьте `None`, история меток строится из цели по каждому объекту. |
| `label_available_at` | `str \| None` | `None` | Момент фактического получения метки. Укажите столбец дат в длинной таблице или столбец массивов дат для `target_history`. Применяется вместо постоянной задержки `label_delay`. |
| `label_delay` | `str \| Timedelta \| None` | `None` | Постоянная задержка до получения метки события, например `'1d'`. Для мгновенной метки явно задайте `'0s'`. Это альтернатива `label_available_at`. Для массивов нужны `timestamps`. |
| `label_lags` | `int` | `1` | Число последних доступных меток в условии `transfer_entropy`, от 1 до 32. Порядок задаётся временем самих событий. Для метки с задержкой учитывается ещё и момент, когда стал известен итог. |
| `min_coverage` | `float` | `0.0` | Минимальная доля строк с конечным значением агрегата, от 0 до 1. Длинное окно или сложная формула могут оставить слишком мало наблюдений для оценки. |
| `top_k` | `int \| None` | `5` | Положительный предел числа выбранных агрегатов. Вне `auto` значение `None` снимает ограничение. Отбор может вернуть пустой набор. |
| `shortlist_size` | `int` | `24` | В `auto` на сравнение из первичного рейтинга MI переходят до `max(shortlist_size, top_k)` подходящих кандидатов. Внутренний поиск ограничивается `shortlist_size`. Верхний предел ответа задаётся через `top_k`. |
| `final_methods` | `Sequence[str]` | `('mi', 'mrmr', 'extra_trees', 'permutation')` | Методы, которые составляют предложения из короткого списка в `auto`. По умолчанию сравниваются MI, mRMR, ExtraTrees и перестановочная важность. Это аргумент `method` внутреннего вызова `recommend`. |
| `final_model` | `str` | `'boost'` | `auto` предпочитает доступный CatBoost, иначе используется `boost`. Явный выбор `boost` или `catboost` фиксирует тип проверяющей модели. |
| `metric` | `str \| Callable` | `'ap'` | В `auto` задаёт критерий сравнения наборов и контроля. По умолчанию это Average Precision. У модельных селекторов меняет метрику прироста. Именованные критерии `mi` и `transfer_entropy` сохраняют информационную шкалу. |
| `metric_data` | `Mapping[str, str \| array-like] \| None` | `None` | По одному имени колонки данных или выровненному вектору на дополнительный именованный аргумент пользовательской метрики. Например, `{'amount': 'amount'}` передаёт стоимость по исходным строкам. |
| `greater_is_better` | `bool` | `True` | Направление пользовательских метрик в этом запуске, включая `Config.cat_metric`. `True` означает максимизацию, `False` — минимизацию. Для встроенных имён направление фиксировано. Прирост всегда положителен при улучшении. |
| `on_failure` | `str` | `'warn'` | `warn` допускает предварительный набор с предупреждением при отборе с нуля. `reject` возвращает пустой ответ при неподтверждённом улучшении. При наличии базы используется строгий отказ. |
| `split` | `AsOfSplit \| tuple \| None` | `None` | План as_of_split ограничивает прямую оценку первой частью и задаёт все периоды в auto. Допустимы позиции строк исходной таблицы для начального отбора, подбора и контроля в `auto`. Учитывайте порядок времени и не разделяйте события одной временной отметки. По умолчанию доли близки к 60%, 20% и 20%. |
| `cv` | `int \| splitter \| iterable` | `3` | Временные разбиения для модельных методов. Проверка следует после обучения. При заданном `time` из обучения удаляются одновременные события и строки, чьи метки к началу проверки ещё недоступны. В `auto` позиции относятся к этапу первичного отбора. |
| `baseline` | `array-like \| model \| None` | `None` | Внешний прогноз для проверки улучшения. Передайте вектор в исходном порядке строк или модель на колонках `conditional`. При одновременном задании `conditional` и `baseline` условие для совместной дискретной MI задают перечисленные колонки. Чтобы учесть в этой MI и готовый скор, перечислите его в `conditional`. В режиме `transfer_entropy` аргумент `baseline` запрещён. Для него запишите внешний прогноз в отдельный столбец и перечислите его в `conditional`. |
| `baseline_kind` | `str` | `'logit'` | Шкала переданного вектора. `logit` означает необработанный логарифм шансов, `probability` — вероятность от 0 до 1 с ограничением краёв перед логитом. |
| `positive_label` | `Hashable \| None` | `None` | Метка события при двух классах. По умолчанию второй класс в порядке кодирования. Указывайте явно, если событие обозначено нулём или строкой. |
| `device` | `str` | `'auto'` | `auto` выбирает доступное устройство поддерживаемой операции. Явно доступны `cpu`, `cuda`, `cuda:0`, список вида `cuda:0,2` и `mps` для совместимых путей PyTorch. |
| `random_state` | `int` | `42` | Начальное состояние генераторов для подвыборок, разбиений и стохастических методов. Один и тот же seed не гарантирует идентичности между устройствами. |
| `p_value` | `bool` | `False` | Включить оценку значимости и доверительных интервалов. При массовом отборе коррекция множественных проверок охватывает сетку агрегатов. Порог по q-value включается отдельно. |
| `n_bootstrap` | `int` | `999` | Не менее двух повторов в имитационных ветках. При больших семействах гипотез проверьте, достаточно ли разрешения порядка `1 / (B + 1)`. |
| `confidence_level` | `float` | `0.95` | Уровень двустороннего доверительного интервала строго между 0 и 1. Не задаёт порог FDR и не меняет интервал доли событий в профиле. |
| `filter_by_q` | `bool` | `False` | Включить отбор по q-value с порогом `alpha`. Требует `p_value=True`. |
| `alpha` | `float` | `0.05` | Порог для `passes_fdr` и фильтра по q-value, например `0.05`. Не меняет уровень отдельного интервала. |
| `selected_only` | `bool` | `False` | Оставить в отчёте только выбранные агрегаты. Для анализа отклонённых сочетаний источников, окон и статистик сохраните `False`. |
| `columns` | `str \| Sequence[str]` | `'all'` | Набор колонок отчёта. `'all'` сохраняет полную диагностику, `'compact'` — краткую таблицу. Можно задать список полей. |
| `config` | `Config \| None` | `None` | Общие настройки дискретизации, категорий, вычислений и моделей. `None` создаёт `Config()`. |

### Результат

`pandas.DataFrame` — Отчёт по сгенерированным признакам. Если нужны их значения для будущей модели, обучите `SequenceSelector` и вызовите `transform`.

### Где проходит граница истории

В длинной таблице участвуют только события того же объекта со временем строго раньше текущего. Порядок строк с одинаковой отметкой не создаёт информацию о прошлом. Текущее значение для сравнения с историей задаётся отдельно через `current`.

### Как выбрать режим

Для обзора связей начните с `mi`, в том числе при нескольких классах. Если метки приходят с задержкой, `transfer_entropy` позволяет проверить остаточную связь при известных к этому моменту исходах. Для проверки качества набора при бинарной цели используйте `auto` и оставьте отдельный будущий период для внешней оценки.

### Когда важна категория операции

Укажите `segments` для фиксированных или часто встречающихся групп и `same_as_current` для сопоставления с текущей операцией. Оба режима можно включить вместе. Например, `sum_share` показывает долю суммы выбранной группы в обороте за окно. Для оценки пользы сверх уже имеющихся входов перечислите их отдельно в `conditional`.

### Как использовать результат

В одномерном рейтинге одинаковые агрегаты могут занять несколько мест. Например, если в часовом окне максимум одно событие, `last`, `mean` и `max` совпадают. Сравните соседние окна и повторяемость после смены периода. По баллу одной колонки нельзя судить о пользе всего списка.

### Пример

Используется [таблица из примера](#sequence_data).

```python
report = ms.select_sequences(
    events, "fraud", sequences=["amount"], entity="client", time="at",
    method="mi", windows=[3, "6h"], aggregations=["mean", "max", "std"],
    top_k=3,
)
print(report[["feature", "score", "selected"]])
```

### См. также

[Руководство по последовательностям](../SEQUENCES.md)

[Сегменты истории](../SEGMENTS.md)

[Два формата истории](#sequence_data) · [Окна и агрегаты истории](#sequence_features) · [Сегменты истории по категориям](#segments) · [Совпадение с текущей операцией](#same_as_current) · [Последние события или совпадения](#segment_window) · [Результат отбора по истории](#sequence_report) · [Контроль на будущем периоде](#sequence_validation) · [Передача информации между рядами](#transfer_entropy) · [SequenceSelector](#SequenceSelector) · [mi](#mi) · [recommend](#recommend) · [select](#select) · [METHODS](#METHODS)

<a id="SequenceSelector"></a>

## SequenceSelector

[К оглавлению](#contents)

**Обучаемый генератор признаков из истории**

Трансформер scikit-learn выбирает агрегаты на обучении и вычисляет выбранные колонки на следующем периоде. Исходные строки между вызовами не сохраняются.

[Отбор по истории](#select_sequences) · [Передать контекст](#SequenceSelector.transform) · [Отбор готовых колонок](#MIFSiftSelector)

```python
mifsift.SequenceSelector(sequences, *, conditional=None, entity=None, time=None,
    timestamps=None, order='oldest_first', current=None, windows='auto',
    aggregations='auto', feature_set='interpretable', segments=None,
    same_as_current=None, segment_aggregations='auto', segment_window='global',
    max_segments=5, method='auto', top_k=5, keep_conditional=False,
    device='auto', random_state=42, config=None, options=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `sequences` | `str \| Sequence[str]` | обязательный | Непустые имена числовых источников истории без повторов. Укажите колонки с массивами или колонки отдельных событий в зависимости от `entity`. |
| `conditional` | `str \| Sequence[str] \| None` | `None` | Готовые скалярные входы базовой модели. В длинной таблице текущая сумма может одновременно быть входом базы и источником истории. В число отбираемых агрегатов базовые входы не входят. |
| `entity` | `str \| None` | `None` | Имя столбца с идентификатором объекта. При заданном `entity` одна строка соответствует событию, `time` обязателен. Без `entity` каждая ячейка источника содержит историю своей строки. |
| `time` | `str \| None` | `None` | Столбец текущего времени события. Нужен для длинной таблицы, датированных массивов и проверки доступности прошлых меток. |
| `timestamps` | `str \| Mapping[str, str] \| None` | `None` | Для массивов — колонка дат прошлых событий или соответствие источников колонкам дат, например `{'past': 'when'}`. Длины дат и значений в строке должны совпадать. |
| `order` | `str` | `'oldest_first'` | Порядок элементов в массивах. `oldest_first` означает от старого к новому, `newest_first` — от нового к старому. Поддерживайте одинаковый порядок значений и временных отметок. |
| `current` | `bool \| str \| Mapping[str, str] \| None` | `None` | Текущее значение для сравнения с историей. В длинной таблице `True` берёт значение исходной колонки этой строки. Для массивов укажите отдельное числовое поле или соответствие вида `{'past': 'amount'}`. Включайте только то, что известно в момент прогноза. |
| `windows` | `int \| str \| None \| Sequence[int \| str \| None]` | `'auto'` | `'auto'` подбирает окна по доступной для отбора истории. Явный список `[3, '1h', None]` задаёт три последних события, последний час и всю доступную историю. Для длительностей нужны временные отметки. Повторять эквивалентные окна нельзя. |
| `aggregations` | `str \| Sequence[str] \| Mapping` | `'auto'` | Обычные статистики без фильтра по категории. `'auto'` задаёт компактный набор, `'all'` — все преобразования с учётом `feature_set` и `current`. Можно задать список либо словарь по числовым источникам, например `{'amount': ['mean', 'std']}`. В словаре отсутствующие источники пропускаются. Чтобы оставить только признаки по сегментам, укажите `[]`. |
| `feature_set` | `str` | `'interpretable'` | `'interpretable'` ограничивает набор простыми статистиками истории. `'all'` также допускает свёртки по истории без фильтра категории. На агрегаты сегментов этот параметр не влияет. |
| `segments` | `str \| Sequence \| Mapping \| None` | `None` | Ключи группировки прошлых событий. `'channel'` ищет частые каналы, `['channel', ('channel', 'currency')]` также проверяет пары. Словарь `{'channel': ['pos', 'atm']}` перечисляет фиксированные значения. Можно сочетать с `same_as_current`. |
| `same_as_current` | `str \| Sequence \| Mapping \| None` | `None` | Оставить в истории события с тем же ключом, что у текущей строки. В журнале задайте, например, `'channel'`. Для массивов сопоставьте колонкам истории текущие скалярные поля через `{'channels': 'channel'}`. Неизвестный текущий ключ даёт пропуск. |
| `segment_aggregations` | `str \| Sequence[str] \| Mapping` | `'auto'` | Статистики внутри сегментов. `'auto'` даёт `count`, `sum`, `mean`, `count_share` и `sum_share`. `'all'` добавляет остальные простые статистики и доступные сравнения с `current`. Свёртки и сравнения соседних окон не поддерживаются. Для отдельных серий передайте словарь вида `{'amount': ['sum_share']}`. |
| `segment_window` | `str` | `'global'` | `'global'` выбирает совпадения среди N последних событий. `'segment'` ищет последние N совпадений, при необходимости просматривая более ранние события. `'both'` строит оба варианта. Для интервалов времени и всей истории создаётся один вариант `global`. |
| `max_segments` | `int` | `5` | Положительный предел числа автоматически выбранных значений для каждого ключа отдельно. При составном ключе считаются частоты кортежей. Явные списки значений и сравнения с текущим ключом задаются независимо. |
| `method` | `str` | `'auto'` | `'auto'` для бинарной цели сочетает отбор по MI с проверкой набора через `recommend`. `'conditional_mi'` — синоним `'mi'`, в обоих случаях условие задаётся через `conditional`. `'transfer_entropy'` учитывает также известные исходы прошлых событий. Допустимо одно имя скалярного метода из `METHODS`. Списки методов здесь не принимаются. |
| `top_k` | `int \| None` | `5` | Положительный предел числа выбранных агрегатов. Вне `auto` значение `None` снимает ограничение. Отбор может вернуть пустой набор. |
| `keep_conditional` | `bool` | `False` | Добавить фиксированные скалярные входы к выходу `transform`. По умолчанию возвращаются только выбранные агрегаты истории. |
| `device` | `str` | `'auto'` | `auto` выбирает доступное устройство поддерживаемой операции. Явно доступны `cpu`, `cuda`, `cuda:0`, список вида `cuda:0,2` и `mps` для совместимых путей PyTorch. |
| `random_state` | `int` | `42` | Начальное состояние генераторов для подвыборок, разбиений и стохастических методов. Один и тот же seed не гарантирует идентичности между устройствами. |
| `config` | `Config \| None` | `None` | Общие настройки дискретизации, категорий, вычислений и моделей. `None` создаёт `Config()`. |
| `options` | `Mapping \| None` | `None` | Дополнительные параметры `select_sequences`, например `{'label_delay': '1d', 'label_lags': 2}` в режиме `transfer_entropy`. Не дублируйте параметры конструктора и не передавайте `columns` и `selected_only`. Привязанные к строкам `baseline` и `metric_data` передаются в `fit`. |

### Результат

`SequenceSelector` — Оценщик с настройками генерации и отбора. Для применения вызовите `fit` или `fit_transform`.

### Разделение по времени

Выберите границу до подбора агрегатов. Для расчёта на будущем периоде передайте прошлые события явно через `context`. Для окон по числу событий нужна достаточная история каждого объекта, для окна без ограничения — всё доступное прошлое.

### Что поступит в модель

По умолчанию на выходе только выбранные признаки истории. При `keep_conditional=True` перед ними идут исходные условные входы. Если отбор вернул пустой набор и условные колонки не сохраняются, выходная таблица имеет нулевую ширину. У новых объектов история может быть пустой.

### Повторяемость сегментов

При `fit` фиксируются выбранные преобразования и автоматически найденные значения категорий. Во время `transform` более популярные значения нового периода не заменяют сохранённые. При `same_as_current` значение берётся из каждой новой строки. В журнале передайте категориальные поля и для предыдущих событий в `context`.

### После обучения

`n_features_in_` и `feature_names_in_` хранят число и имена исходных столбцов. В `report_` записана таблица результатов, в `selected_features_` — список выбранных агрегатов. В `recommendation_` находится результат проверки набора при его наличии. Имена выходных колонок даёт `get_feature_names_out()`.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X, y = events.drop(columns="fraud"), events["fraud"]
fs = ms.SequenceSelector(
    sequences=["amount"], entity="client", time="at", method="mi",
    windows=[5], aggregations=["mean"], top_k=3,
    segments="channel", max_segments=2, same_as_current="currency",
    segment_aggregations=["sum", "sum_share"],
)
train, future = X.iloc[:1800], X.iloc[1800:]
A = fs.fit_transform(train, y.iloc[:1800])
B = fs.transform(future, context=train)
assert list(A.columns) == list(B.columns)
print(fs.get_feature_names_out())
print(B.head())
```

### См. также

[Руководство по последовательностям](../SEQUENCES.md)

[Сегменты истории](../SEGMENTS.md)

[SequenceSelector.fit](#SequenceSelector.fit) · [SequenceSelector.fit_transform](#SequenceSelector.fit_transform) · [SequenceSelector.transform](#SequenceSelector.transform) · [SequenceSelector.get_feature_names_out](#SequenceSelector.get_feature_names_out) · [SequenceSelector.get_params](#SequenceSelector.get_params) · [SequenceSelector.set_params](#SequenceSelector.set_params) · [SequenceSelector.set_output](#SequenceSelector.set_output) · [SequenceSelector.get_metadata_routing](#SequenceSelector.get_metadata_routing) · [SequenceSelector.set_fit_request](#SequenceSelector.set_fit_request) · [SequenceSelector.set_transform_request](#SequenceSelector.set_transform_request) · [select_sequences](#select_sequences) · [Два формата истории](#sequence_data) · [Сегменты истории по категориям](#segments) · [Совпадение с текущей операцией](#same_as_current) · [Результат отбора по истории](#sequence_report) · [MIFSiftSelector](#MIFSiftSelector)

<a id="SequenceSelector.fit"></a>

## SequenceSelector.fit

[К оглавлению](#contents)

**Выбор агрегатов по обучающим событиям**

Строит кандидаты и оценивает их на переданных строках. После обучения повторно применять отбор при поступлении данных не требуется.

```python
SequenceSelector.fit(X, y, *, baseline=None, metric_data=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `pandas.DataFrame` | обязательный | Обучающие строки с источниками, служебными полями и, если нужны, базовыми входами. Цель передаётся отдельно. |
| `y` | `array-like` | обязательный | Метки классификации для строк X. Обязательны при обучении, в том числе в `fit_transform`. |
| `baseline` | `array-like \| model \| None` | `None` | Вектор внешних скоров в порядке строк или готовая модель на условных входах. При `None` база формируется внутри метода. Сохранённые прогнозы должны быть получены без доступа к меткам оцениваемых строк. |
| `metric_data` | `Mapping[str, str \| int \| array-like] \| None` | `None` | Именованные аргументы функции метрики. Например, `{'amount': 'transaction_sum'}` передаёт значения столбца как `amount=...`. Можно указать имя столбца, целочисленную позицию в NumPy, одномерный вектор или Series с тем же индексом. При `features=None` служебные столбцы исключаются из кандидатов. Чтобы также оценить их как признаки, включите их явно. |

### Результат

`SequenceSelector` — Тот же объект с результатами отбора.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.SequenceSelector(
    sequences=["amount"], entity="client", time="at",
    windows=[3], aggregations=["last", "mean"], method="mi", top_k=2,
)
fs.fit(X, y)
print(fs.get_feature_names_out())
```

### См. также

[Руководство по последовательностям](../SEQUENCES.md)

[SequenceSelector](#SequenceSelector) · [select_sequences](#select_sequences) · [Два формата истории](#sequence_data)

<a id="SequenceSelector.fit_transform"></a>

## SequenceSelector.fit_transform

[К оглавлению](#contents)

**Отбор и расчёт на истории**

Выполняет `fit` и рассчитывает выбранные признаки на том же входе. Удобно для подготовки обучающей матрицы.

```python
SequenceSelector.fit_transform(X, y=None, **fit_params)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `pandas.DataFrame` | обязательный | Строки, на которых нужно выбрать агрегаты и сразу вычислить их значения. |
| `y` | `array-like` | `None` | Метки классификации для строк X. Обязательны при обучении, в том числе в `fit_transform`. |
| `**fit_params` | `keyword arguments` | `—` | Именованные аргументы обучения `baseline` и `metric_data` для строк текущей обучающей части. |

### Результат

`pandas.DataFrame` — Значения выбранных агрегатов для обучающих событий.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.SequenceSelector(
    sequences=["amount"], entity="client", time="at",
    windows=[3], aggregations=["last", "mean"], method="mi", top_k=2,
)
train = fs.fit_transform(X, y)
print(train.iloc[6:12])
```

### См. также

[Руководство по последовательностям](../SEQUENCES.md)

[SequenceSelector](#SequenceSelector) · [select_sequences](#select_sequences) · [Два формата истории](#sequence_data)

<a id="SequenceSelector.transform"></a>

## SequenceSelector.transform

[К оглавлению](#contents)

**Расчёт выбранных агрегатов на новых строках**

Восстанавливает признаки по зафиксированному списку. В длинной таблице учитываются более ранние события текущей порции и переданная история. Для каждой следующей порции контекст нужно обновлять самостоятельно.

```python
SequenceSelector.transform(X, *, context=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `pandas.DataFrame` | обязательный | Новые события или готовые истории в ячейках. Метки текущих событий не нужны. |
| `context` | `pandas.DataFrame \| None` | `None` | Предшествующие события для восстановления истории в длинном формате. Последнее время `context` должно быть строго меньше первого времени `X` даже у разных клиентов. Для массивов оставьте `None`. |

### Результат

`pandas.DataFrame` — Выбранные агрегаты для строк `X` и сохранённые при `keep_conditional=True` условные входы. События `context` не увеличивают число строк результата.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.SequenceSelector(
    sequences=["amount"], entity="client", time="at",
    windows=[3], aggregations=["last", "mean"], method="mi", top_k=2,
)
fs.fit(X.iloc[:1800], y.iloc[:1800])
future = X.iloc[1800:]
values = fs.transform(future, context=X.iloc[:1800])
assert values.index.equals(future.index)
print(values.head())
```

### См. также

[Руководство по последовательностям](../SEQUENCES.md)

[SequenceSelector](#SequenceSelector) · [select_sequences](#select_sequences) · [Два формата истории](#sequence_data)

<a id="SequenceSelector.get_feature_names_out"></a>

## SequenceSelector.get_feature_names_out

[К оглавлению](#contents)

**Имена полученных агрегатов**

Имена вычисляемых признаков в порядке выходной матрицы. Одному исходному столбцу могут соответствовать несколько имён.

```python
SequenceSelector.get_feature_names_out(input_features=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `input_features` | `array-like \| None` | `None` | Имена столбцов, поступивших при обучении. Возвращаемый список содержит выходные имена агрегатов и сохранённые условные колонки. |

### Результат

`ndarray` — Имена столбцов результата `transform`.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.SequenceSelector(
    sequences=["amount"], entity="client", time="at",
    windows=[3], aggregations=["last", "mean"], method="mi", top_k=2,
)
fs.fit(X, y)
print(fs.get_feature_names_out())
```

### См. также

[Руководство по последовательностям](../SEQUENCES.md)

[SequenceSelector](#SequenceSelector) · [select_sequences](#select_sequences) · [Два формата истории](#sequence_data)

<a id="SequenceSelector.get_params"></a>

## SequenceSelector.get_params

[К оглавлению](#contents)

**Параметры трансформера**

Возвращает параметры конструктора для клонирования и подбора настроек.

```python
SequenceSelector.get_params(deep=True)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `deep` | `bool` | `True` | Включить также параметры вложенных оценщиков, если они присутствуют. |

### Результат

`dict` — Словарь параметров без обученного состояния.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.SequenceSelector(
    sequences=["amount"], entity="client", time="at",
    windows=[3], aggregations=["last", "mean"], method="mi", top_k=2,
)
print(fs.get_params()['windows'])
```

### См. также

[Руководство по последовательностям](../SEQUENCES.md)

[SequenceSelector](#SequenceSelector) · [select_sequences](#select_sequences) · [Два формата истории](#sequence_data)

<a id="SequenceSelector.set_params"></a>

## SequenceSelector.set_params

[К оглавлению](#contents)

**Изменение настроек генерации**

После изменения окон или правил отбора обучите оценщик заново.

```python
SequenceSelector.set_params(**params)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `**params` | `keyword arguments` | `—` | Имена и новые значения параметров конструктора. Изменения учитываются при следующем обучении. |

### Результат

`SequenceSelector` — Тот же оценщик с обновлёнными параметрами.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.SequenceSelector(
    sequences=["amount"], entity="client", time="at",
    windows=[3], aggregations=["last", "mean"], method="mi", top_k=2,
)
fs.set_params(windows=[4]).fit(X, y)
print(fs.get_feature_names_out())
```

### См. также

[Руководство по последовательностям](../SEQUENCES.md)

[SequenceSelector](#SequenceSelector) · [select_sequences](#select_sequences) · [Два формата истории](#sequence_data)

<a id="SequenceSelector.set_output"></a>

## SequenceSelector.set_output

[К оглавлению](#contents)

**Формат выхода трансформера**

Унаследованная настройка упаковки выходных данных scikit-learn.

```python
SequenceSelector.set_output(*, transform=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `transform` | `str \| None` | `None` | `default` сохраняет стандартный вывод, `pandas` запрашивает DataFrame. `None` оставляет прежнюю настройку. Для `polars` нужна поддержка соответствующей версии scikit-learn и установленный Polars. |

### Результат

`SequenceSelector` — Оценщик с выбранным форматом преобразования.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.SequenceSelector(
    sequences=["amount"], entity="client", time="at",
    windows=[3], aggregations=["last", "mean"], method="mi", top_k=2,
)
fs.set_output(transform='pandas')
print(fs.fit_transform(X, y).columns)
```

### См. также

[Руководство по последовательностям](../SEQUENCES.md)

[SequenceSelector](#SequenceSelector) · [select_sequences](#select_sequences) · [Два формата истории](#sequence_data)

<a id="SequenceSelector.get_metadata_routing"></a>

## SequenceSelector.get_metadata_routing

[К оглавлению](#contents)

**Правила передачи контекста**

Описывает, какие дополнительные параметры запрашивает оценщик у конвейера scikit-learn.

```python
SequenceSelector.get_metadata_routing()
```

### Результат

`MetadataRequest` — Метаданные маршрутизации без самих строк истории.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.SequenceSelector(
    sequences=["amount"], entity="client", time="at",
    windows=[3], aggregations=["last", "mean"], method="mi", top_k=2,
)
print(fs.get_metadata_routing())
```

### См. также

[Руководство по последовательностям](../SEQUENCES.md)

[SequenceSelector](#SequenceSelector) · [select_sequences](#select_sequences) · [Два формата истории](#sequence_data)

<a id="SequenceSelector.set_fit_request"></a>

## SequenceSelector.set_fit_request

[К оглавлению](#contents)

**Дополнительные данные при обучении**

Настраивает маршрутизацию внешнего прогноза и данных пользовательской метрики в `fit` через scikit-learn.

```python
SequenceSelector.set_fit_request(*, baseline='$UNCHANGED$',
    metric_data='$UNCHANGED$')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `baseline` | `bool \| str \| None` | `'$UNCHANGED$'` | Передача внешней базы при обучении через маршрутизацию scikit-learn. `True` запрашивает передачу, `False` пропускает, `None` запрещает передачу, строка задаёт псевдоним. Специальное значение по умолчанию сохраняет настройку. |
| `metric_data` | `bool \| str \| None` | `'$UNCHANGED$'` | Правила передачи дополнительных данных метрики в `fit`. Доступны те же варианты, что для `baseline`. |

### Результат

`SequenceSelector` — Объект с обновлёнными запросами метаданных.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.SequenceSelector(
    sequences=["amount"], entity="client", time="at",
    windows=[3], aggregations=["last", "mean"], method="mi", top_k=2,
)
from sklearn import config_context
with config_context(enable_metadata_routing=True):
    fs.set_fit_request(baseline=True, metric_data=False)
    print(fs.get_metadata_routing())
```

### См. также

[Руководство по последовательностям](../SEQUENCES.md)

[SequenceSelector](#SequenceSelector) · [select_sequences](#select_sequences) · [Два формата истории](#sequence_data)

<a id="SequenceSelector.set_transform_request"></a>

## SequenceSelector.set_transform_request

[К оглавлению](#contents)

**Запрос предыстории через маршрутизацию**

Настраивает передачу `context` внешним оценщиком. Для вызова `fs.transform(X, context=...)` напрямую маршрутизация не требуется.

```python
SequenceSelector.set_transform_request(*, context='$UNCHANGED$')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `context` | `bool \| str \| None` | `'$UNCHANGED$'` | Запрос `context` через маршрутизацию метаданных scikit-learn. `True` запрашивает передачу, `False` пропускает, `None` запрещает передачу, строка задаёт псевдоним. Специальное значение по умолчанию сохраняет настройку. |

### Результат

`SequenceSelector` — Объект с обновлёнными запросами метаданных.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.SequenceSelector(
    sequences=["amount"], entity="client", time="at",
    windows=[3], aggregations=["last", "mean"], method="mi", top_k=2,
)
from sklearn import config_context
with config_context(enable_metadata_routing=True):
    fs.set_transform_request(context=True)
    print(fs.get_metadata_routing())
```

### См. также

[Руководство по последовательностям](../SEQUENCES.md)

[SequenceSelector](#SequenceSelector) · [select_sequences](#select_sequences) · [Два формата истории](#sequence_data)

<a id="discover_rules"></a>

## discover_rules

[К оглавлению](#contents)

**Поиск логических правил**

Фиксирует пороги и выводит индикаторы сочетаний условий. Каждый индикатор можно перенести в SQL.

```python
mifsift.discover_rules(data, target, *, baseline=None, **options)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `data` | `DataFrame \| array-like` | обязательный | Непустая двумерная таблица с уникальными именами столбцов, массив или объект с `to_pandas()`. Для массива используйте целочисленные позиции от нуля. |
| `target` | `Hashable \| array-like` | обязательный | Имя столбца или одномерный вектор меток без пропусков. Индекс Series должен совпадать с индексом таблицы в том же порядке. |
| `baseline` | `column \| array-like \| None` | `None` | Внешний прогноз для каждой строки, полученный без её метки. Для Bias Scan нужны откалиброванные вероятности или их логиты. Передайте вектор в fit или имя колонки в конструкторе. |
| `**options` | `kwargs` | `—` | Именованные аргументы конструктора RuleSelector, включая `features`, `search` и `method`. |

### Результат

`RuleSelector` — Оценщик с полями `report_` и `selected_features_`. На новых данных вызовите `transform`.

### Проверка на будущем

`report_` относится к периоду поиска. Передайте обученный объект через `discovery` в `select`, `quick_select` или `recommend` на других строках. Для отчёта используйте `ms.visualize(fs)` и графики `ranking`, `support`, `observed`.

### Пример

Используется [таблица из примера](#sequence_data).

```python
rules = ms.discover_rules(events.iloc[:1200], "fraud", features=["amount", "channel"],
                          method="mdl", search="hybrid", budget=60, device="cpu")
print(rules.report_.head(3))
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[RuleSelector](#RuleSelector) · [recommend](#recommend) · [select](#select) · [visualize](#visualize)

<a id="RuleSelector"></a>

## RuleSelector

[К оглавлению](#contents)

**Поиск логических правил в конвейере**

Фиксирует пороги и выводит индикаторы сочетаний условий. Каждый индикатор можно перенести в SQL.

```python
mifsift.RuleSelector(features=None, *, conditional=None, categorical=None,
    baseline=None, baseline_kind='logit', positive_label=None, method='auto',
    search='hybrid', max_depth=3, budget=512, beam_width=12, bins=8,
    max_categories=16, top_k=10, min_support=10, min_positives=2,
    max_overlap=0.95, refine=64, memory_mb=128, device='auto', random_state=42,
    config=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `features` | `sequence \| None` | `None` | Явные источники условий. При None используются доступные столбцы за вычетом цели, условий и базы, переданных по имени. Исключайте идентификаторы и признаки, которые появятся позже. |
| `conditional` | `sequence \| None` | `None` | Условные поля для MI и MDL. Bias Scan проверяет переданный прогноз. Отдельно эти поля к нему не подгоняются. |
| `categorical` | `Sequence[Hashable] \| None` | `None` | Дополнительно объявляет номинальные признаки, например целочисленные коды. Строки, pandas category и логические значения распознаются автоматически. |
| `baseline` | `column \| array-like \| None` | `None` | Внешний прогноз для каждой строки, полученный без её метки. Для Bias Scan нужны откалиброванные вероятности или их логиты. Передайте вектор в fit или имя колонки в конструкторе. |
| `baseline_kind` | `str` | `'logit'` | Шкала переданного вектора. `logit` означает необработанный логарифм шансов, `probability` — вероятность от 0 до 1 с ограничением краёв перед логитом. |
| `positive_label` | `Hashable \| None` | `None` | Метка события при двух классах. По умолчанию второй класс в порядке кодирования. Указывайте явно, если событие обозначено нулём или строкой. |
| `method` | `str` | `'auto'` | `mi` оценивает связь с целью с поправкой на случайность, `mdl` вычитает стоимость описания, `bias_scan` ищет недооценку риска. `auto` выбирает Bias Scan при наличии прогноза, иначе MI. |
| `search` | `str` | `'hybrid'` | `beam` сохраняет лучшие префиксы, `rit` пересекает положительные строки, `mcts` исследует дерево условий. `hybrid` начинает с RIT и продолжает MCTS. |
| `max_depth` | `int` | `3` | Максимальное число условий в правиле. Один столбец используется не более одного раза. |
| `budget` | `int` | `512` | Общий предел числа уникальных проверок, включая отсечённые по поддержке. В hybrid до 40% выделяется на RIT. |
| `beam_width` | `int` | `12` | Число расширяемых префиксов на уровне beam. |
| `bins` | `int` | `8` | Число квантильных интервалов от 2 до 254. Порогам соответствуют условия ≤ и >. Пропуски проверяются отдельно. |
| `max_categories` | `int` | `16` | Число наиболее частых значений, для которых строятся условия равенства, отдельно для каждого поля. |
| `top_k` | `int` | `10` | Положительный верхний предел количества новых колонок в ответе. Отобранных признаков может оказаться меньше, вплоть до нуля. |
| `min_support` | `int` | `10` | Минимальное число наблюдений с выполненным условием, совпадением шаблона или конечным значением агрегата. |
| `min_positives` | `int` | `2` | Минимальное число событий положительного класса среди совпадений правила. |
| `max_overlap` | `float` | `0.95` | Порог сходства Жаккара с ранее выбранными правилами в (0, 1]. При 1 удаляются только точные дубли масок. |
| `refine` | `int \| None` | `64` | Для Bias Scan уточнить точное отношение правдоподобий у лучших по приближению, как минимум top_k. None включает уточнение всех прошедших поддержку. |
| `memory_mb` | `int` | `128` | Лимит кэша битовых масок в МиБ. Входные данные, результаты и рабочие векторы учитываются отдельно. |
| `device` | `str` | `'auto'` | `auto` выбирает доступное устройство поддерживаемой операции. Явно доступны `cpu`, `cuda`, `cuda:0`, список вида `cuda:0,2` и `mps` для совместимых путей PyTorch. |
| `random_state` | `int` | `42` | Начальное состояние генераторов для подвыборок, разбиений и стохастических методов. Один и тот же seed не гарантирует идентичности между устройствами. |
| `config` | `Config \| None` | `None` | Общие настройки дискретизации, категорий, вычислений и моделей. `None` создаёт `Config()`. |

### Результат

`RuleSelector` — Оценщик с полями `report_` и `selected_features_`. На новых данных вызовите `transform`.

### Проверка на будущем

`report_` относится к периоду поиска. Передайте обученный объект через `discovery` в `select`, `quick_select` или `recommend` на других строках. Для отчёта используйте `ms.visualize(fs)` и графики `ranking`, `support`, `observed`.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["amount", "channel", "fee"]]
y = events["fraud"]
fs = ms.RuleSelector(budget=40, top_k=3, device="cpu")
fs.fit(X, y)
print(fs.report_.head(3))
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[RuleSelector.fit](#RuleSelector.fit) · [RuleSelector.fit_transform](#RuleSelector.fit_transform) · [RuleSelector.transform](#RuleSelector.transform) · [RuleSelector.get_params](#RuleSelector.get_params) · [RuleSelector.set_params](#RuleSelector.set_params) · [RuleSelector.set_fit_request](#RuleSelector.set_fit_request) · [RuleSelector.get_feature_names_out](#RuleSelector.get_feature_names_out) · [RuleSelector.set_output](#RuleSelector.set_output) · [RuleSelector.get_metadata_routing](#RuleSelector.get_metadata_routing) · [RuleSelector.to_sql](#RuleSelector.to_sql) · [RuleSelector.validate_input](#RuleSelector.validate_input) · [RuleSelector.input_schema_](#RuleSelector.input_schema_) · [RuleSelector.export_plan](#RuleSelector.export_plan) · [discover_rules](#discover_rules) · [recommend](#recommend) · [select](#select) · [visualize](#visualize)

<a id="RuleSelector.fit"></a>

## RuleSelector.fit

[К оглавлению](#contents)

**Обучение генератора**

Отбирает определения по тренировочным строкам. Для массива прогнозов используйте `baseline` в fit.

```python
RuleSelector.fit(X, y, *, baseline=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Двумерная матрица признаков без цели. Для DataFrame используйте исходные имена, для плотного NumPy-массива — позиции от нуля. |
| `y` | `array-like` | обязательный | Метки классификации для строк X. Обязательны при обучении, в том числе в `fit_transform`. |
| `baseline` | `column \| array-like \| None` | `None` | Внешний прогноз для каждой строки, полученный без её метки. Для Bias Scan нужны откалиброванные вероятности или их логиты. Передайте вектор в fit или имя колонки в конструкторе. |

### Результат

`RuleSelector` — Оценщик с полями `report_` и `selected_features_`. На новых данных вызовите `transform`.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["amount", "channel", "fee"]]
y = events["fraud"]
fs = ms.RuleSelector(budget=40, top_k=3, device="cpu")
fs.fit(X, y)
print(fs.selected_features_)
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[RuleSelector](#RuleSelector) · [discover_rules](#discover_rules)

<a id="RuleSelector.fit_transform"></a>

## RuleSelector.fit_transform

[К оглавлению](#contents)

**Получение обучающей матрицы**

Обучение и вычисление на тех же строках. Для проверки оставьте отдельный период.

```python
RuleSelector.fit_transform(X, y=None, **fit_params)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Двумерная матрица признаков без цели. Для DataFrame используйте исходные имена, для плотного NumPy-массива — позиции от нуля. |
| `y` | `array-like` | `None` | Метки классификации для строк X. Обязательны при обучении, в том числе в `fit_transform`. |
| `**fit_params` | `keyword arguments` | `—` | Именованные аргументы `fit`, например `groups` или `baseline`, с длиной текущей обучающей части. |

### Результат

`DataFrame` — Колонки в порядке рейтинга.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["amount", "channel", "fee"]]
y = events["fraud"]
fs = ms.RuleSelector(budget=40, top_k=3, device="cpu")
print(fs.fit_transform(X, y).head())
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[RuleSelector](#RuleSelector) · [discover_rules](#discover_rules)

<a id="RuleSelector.transform"></a>

## RuleSelector.transform

[К оглавлению](#contents)

**Применение формул**

Используются только уже отобранные определения. Цель не нужна.

```python
RuleSelector.transform(X)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Двумерная матрица признаков без цели. Для DataFrame используйте исходные имена, для плотного NumPy-массива — позиции от нуля. |

### Результат

`DataFrame` — Те же индексы, что у X. При пустом выборе нет столбцов.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["amount", "channel", "fee"]]
y = events["fraud"]
fs = ms.RuleSelector(budget=40, top_k=3, device="cpu")
fs.fit(X.iloc[:1600], y.iloc[:1600])
print(fs.transform(X.iloc[1600:]).head())
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[RuleSelector](#RuleSelector) · [discover_rules](#discover_rules)

<a id="RuleSelector.get_params"></a>

## RuleSelector.get_params

[К оглавлению](#contents)

**Параметры конструктора**

Прочитайте настройки без обученных формул.

```python
RuleSelector.get_params(deep=True)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `deep` | `bool` | `True` | Включить также параметры вложенных оценщиков, если они присутствуют. |

### Результат

`dict` — Имена параметров и их значения.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["amount", "channel", "fee"]]
y = events["fraud"]
fs = ms.RuleSelector(budget=40, top_k=3, device="cpu")
print(fs.get_params()['budget'])
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[RuleSelector](#RuleSelector) · [discover_rules](#discover_rules)

<a id="RuleSelector.set_params"></a>

## RuleSelector.set_params

[К оглавлению](#contents)

**Изменить параметры**

После изменения заново вызовите fit.

```python
RuleSelector.set_params(**params)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `**params` | `keyword arguments` | `—` | Имена и новые значения параметров конструктора. Изменения учитываются при следующем обучении. |

### Результат

`RuleSelector` — Оценщик с новыми настройками.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["amount", "channel", "fee"]]
y = events["fraud"]
fs = ms.RuleSelector(budget=40, top_k=3, device="cpu")
print(fs.set_params(top_k=2).fit_transform(X, y).shape)
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[RuleSelector](#RuleSelector) · [discover_rules](#discover_rules)

<a id="RuleSelector.set_fit_request"></a>

## RuleSelector.set_fit_request

[К оглавлению](#contents)

**Передача скора**

Маршрутизация метаданных scikit-learn.

```python
RuleSelector.set_fit_request(*, baseline='$UNCHANGED$')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `baseline` | `bool \| str \| None` | `'$UNCHANGED$'` | Запрос метаданных scikit-learn при включённой маршрутизации. True запрашивает параметр, строка задаёт псевдоним. |

### Результат

`RuleSelector` — Обновлённые запросы.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["amount", "channel", "fee"]]
y = events["fraud"]
fs = ms.RuleSelector(budget=40, top_k=3, device="cpu")
from sklearn import config_context
with config_context(enable_metadata_routing=True):
    fs.set_fit_request(baseline=True)
    print(fs.get_metadata_routing())
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[RuleSelector](#RuleSelector) · [discover_rules](#discover_rules)

<a id="RuleSelector.get_feature_names_out"></a>

## RuleSelector.get_feature_names_out

[К оглавлению](#contents)

**Имена полученных признаков**

Имена вычисляемых признаков в порядке выходной матрицы. Одному исходному столбцу могут соответствовать несколько имён.

```python
RuleSelector.get_feature_names_out(input_features=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `input_features` | `array-like \| None` | `None` | Имена исходных столбцов в порядке обучения. При наличии `feature_names_in_` должны совпадать с ним. Для массива без имён формируются `x0`, `x1` и далее. |

### Результат

`ndarray` — Имена столбцов результата `transform`.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["amount", "channel", "fee"]]
y = events["fraud"]
fs = ms.RuleSelector(budget=40, top_k=3, device="cpu")
fs.fit(X, y)
print(fs.get_feature_names_out())
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[RuleSelector](#RuleSelector) · [discover_rules](#discover_rules)

<a id="RuleSelector.set_output"></a>

## RuleSelector.set_output

[К оглавлению](#contents)

**Формат выхода трансформера**

Унаследованная настройка упаковки выходных данных scikit-learn.

```python
RuleSelector.set_output(*, transform=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `transform` | `str \| None` | `None` | `default` сохраняет стандартный вывод, `pandas` запрашивает DataFrame. `None` оставляет прежнюю настройку. Для `polars` нужна поддержка соответствующей версии scikit-learn и установленный Polars. |

### Результат

`RuleSelector` — Оценщик с выбранным форматом преобразования.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["amount", "channel", "fee"]]
y = events["fraud"]
fs = ms.RuleSelector(budget=40, top_k=3, device="cpu")
fs.set_output(transform='pandas')
print(fs.fit_transform(X, y).columns)
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[RuleSelector](#RuleSelector) · [discover_rules](#discover_rules)

<a id="RuleSelector.get_metadata_routing"></a>

## RuleSelector.get_metadata_routing

[К оглавлению](#contents)

**Правила передачи контекста**

Описывает, какие дополнительные параметры запрашивает оценщик у конвейера scikit-learn.

```python
RuleSelector.get_metadata_routing()
```

### Результат

`MetadataRequest` — Метаданные маршрутизации без самих строк истории.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["amount", "channel", "fee"]]
y = events["fraud"]
fs = ms.RuleSelector(budget=40, top_k=3, device="cpu")
print(fs.get_metadata_routing())
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[RuleSelector](#RuleSelector) · [discover_rules](#discover_rules)

<a id="RuleSelector.to_sql"></a>

## RuleSelector.to_sql

[К оглавлению](#contents)

**Правила для SQL**

Условия CASE WHEN для конечных чисел, строк и NULL. Предварительно согласуйте типы, пропуски и сравнение строк в СУБД.

```python
RuleSelector.to_sql()
```

### Результат

`dict` — Имена колонок и соответствующие выражения SQL.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["amount", "channel", "fee"]]
y = events["fraud"]
fs = ms.RuleSelector(budget=40, top_k=3, device="cpu")
print(fs.fit(X, y).to_sql())
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[RuleSelector](#RuleSelector) · [discover_rules](#discover_rules)

<a id="discover_sequences"></a>

## discover_sequences

[К оглавлению](#contents)

**Поиск шаблонов и интервалов**

Оценивает завершённые цепочки и сравнивает интервалы с разными началом и концом.

```python
mifsift.discover_sequences(data, target, *, as_of=None, label_available_at=None,
    label_delay=None, baseline=None, **kwargs)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `data` | `DataFrame` | обязательный | Журнал с одной строкой на событие. Время решения задайте как datetime или строку ISO. |
| `target` | `Hashable \| array-like` | обязательный | Имя столбца или одномерный вектор меток без пропусков. Индекс Series должен совпадать с индексом таблицы в том же порядке. |
| `as_of` | `datetime \| str \| None` | `None` | Время обучения. При указанной дате нужны строго более ранние операция и доступность её метки. |
| `label_available_at` | `str \| None` | `None` | Колонка даты получения метки. Используйте вместе с as_of вместо label_delay. |
| `label_delay` | `duration \| None` | `None` | Постоянная задержка разметки с as_of. Для разных сроков используйте label_available_at. |
| `baseline` | `column \| array-like \| None` | `None` | Внешний прогноз для каждой строки, полученный без её метки. Для Bias Scan нужны откалиброванные вероятности или их логиты. Передайте вектор в fit или имя колонки в конструкторе. |
| `**kwargs` | `kwargs` | `—` | Параметры PatternSelector. Задайте `entity`, `time` и хотя бы один источник `events` или `values`. |

### Результат

`PatternSelector` — Оценщик с полями `report_` и `selected_features_`. На новых данных вызовите `transform`.

### Проверка на будущем

`report_` относится к периоду поиска. Передайте обученный объект через `discovery` в `select`, `quick_select` или `recommend` на других строках. Для отчёта используйте `ms.visualize(fs)` и графики `ranking`, `support`, `observed`.

### Пример

Используется [таблица из примера](#sequence_data).

```python
patterns = ms.discover_sequences(events.iloc[:1200], "fraud",
    entity="client", time="at", events=["channel"], values="amount",
    windows=[1, 3, 5], max_length=3, device="cpu")
print(patterns.transform(events.iloc[1200:], context=events.iloc[:1200]).head())
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[PatternSelector](#PatternSelector) · [recommend](#recommend) · [select](#select) · [visualize](#visualize)

<a id="PatternSelector"></a>

## PatternSelector

[К оглавлению](#contents)

**Поиск шаблонов и интервалов в конвейере**

Оценивает завершённые цепочки и сравнивает интервалы с разными началом и концом.

```python
mifsift.PatternSelector(*, entity, time, events=None, values=None, method='auto',
    max_length=3, max_gap=None, max_span=None, windows='auto',
    aggregations=('mean', 'min', 'max', 'std', 'trend', 'count'),
    pattern_features=('presence', 'count', 'recency'), min_support=2, top_k=10,
    budget=128, conditional=None, baseline=None, baseline_kind='logit',
    score='auto', device='auto', positive_label=None, random_state=42,
    config=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `entity` | `str` | обязательный | Колонка идентификатора субъекта. История разных субъектов не смешивается. |
| `time` | `str` | обязательный | Колонка времени решения. Доступны только более ранние операции того же субъекта. |
| `events` | `str \| list \| None` | `None` | Символьные поля. Цепочки ищутся в каждом источнике отдельно. |
| `values` | `str \| list \| None` | `None` | Числовые источники агрегатов со смещением. |
| `method` | `str \| sequence` | `'auto'` | `patterns` для цепочек, `intervals` для статистик между границами, оба имени списком. `auto` включает поиск по всем заданным источникам. |
| `max_length` | `int` | `3` | Максимальная длина шаблона от 2 до 16 событий. |
| `max_gap` | `int \| str \| None` | `None` | Сколько событий можно пропустить между соседними элементами либо максимальная пауза. По умолчанию соседние позиции. |
| `max_span` | `int \| str \| None` | `None` | Общая ширина шаблона в событиях или максимальная длительность от первого элемента до последнего. |
| `windows` | `sequence \| 'auto'` | `'auto'` | Глубины в событиях или длительности. Для интервалов обе границы выбираются внутри одной шкалы с добавлением нуля. |
| `aggregations` | `sequence` | `('mean', 'min', 'max', 'std', 'trend', 'count')` | Статистики числовых интервалов из каталога функций истории. |
| `pattern_features` | `sequence` | `('presence', 'count', 'recency')` | `presence`, `count`, `recency` для уже завершённых шаблонов. |
| `min_support` | `int` | `2` | Минимальное число наблюдений с выполненным условием, совпадением шаблона или конечным значением агрегата. |
| `top_k` | `int \| None` | `10` | Максимум выбранных признаков. None оставляет все уникальные допустимые с положительным score. |
| `budget` | `int` | `128` | Предельное число оцениваемых столбцов, общее для двух семейств, полей, окон и статистик. |
| `conditional` | `sequence \| None` | `None` | Условные поля для MI и MDL. Bias Scan проверяет переданный прогноз. Отдельно эти поля к нему не подгоняются. |
| `baseline` | `column \| array-like \| None` | `None` | Внешний прогноз для каждой строки, полученный без её метки. Для Bias Scan нужны откалиброванные вероятности или их логиты. Передайте вектор в fit или имя колонки в конструкторе. |
| `baseline_kind` | `str` | `'logit'` | Шкала переданного вектора. `logit` означает необработанный логарифм шансов, `probability` — вероятность от 0 до 1 с ограничением краёв перед логитом. |
| `score` | `str` | `'auto'` | `mi` оценивает связь с целью с поправкой на случайность, `mdl` вычитает стоимость описания, `bias_scan` ищет недооценку риска. `auto` выбирает Bias Scan при наличии прогноза, иначе MI. |
| `device` | `str` | `'auto'` | `auto` выбирает доступное устройство поддерживаемой операции. Явно доступны `cpu`, `cuda`, `cuda:0`, список вида `cuda:0,2` и `mps` для совместимых путей PyTorch. |
| `positive_label` | `Hashable \| None` | `None` | Метка события при двух классах. По умолчанию второй класс в порядке кодирования. Указывайте явно, если событие обозначено нулём или строкой. |
| `random_state` | `int` | `42` | Начальное состояние генераторов для подвыборок, разбиений и стохастических методов. Один и тот же seed не гарантирует идентичности между устройствами. |
| `config` | `Config \| None` | `None` | Общие настройки дискретизации, категорий, вычислений и моделей. `None` создаёт `Config()`. |

### Результат

`PatternSelector` — Оценщик с полями `report_` и `selected_features_`. На новых данных вызовите `transform`.

### Проверка на будущем

`report_` относится к периоду поиска. Передайте обученный объект через `discovery` в `select`, `quick_select` или `recommend` на других строках. Для отчёта используйте `ms.visualize(fs)` и графики `ranking`, `support`, `observed`.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.PatternSelector(entity="client", time="at", events="channel",
                        values="amount", windows=[1, 3, 5], budget=32, device="cpu")
fs.fit(X, y)
print(fs.report_.head(3))
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[PatternSelector.fit](#PatternSelector.fit) · [PatternSelector.fit_transform](#PatternSelector.fit_transform) · [PatternSelector.transform](#PatternSelector.transform) · [PatternSelector.get_params](#PatternSelector.get_params) · [PatternSelector.set_params](#PatternSelector.set_params) · [PatternSelector.set_fit_request](#PatternSelector.set_fit_request) · [PatternSelector.get_feature_names_out](#PatternSelector.get_feature_names_out) · [PatternSelector.set_output](#PatternSelector.set_output) · [PatternSelector.get_metadata_routing](#PatternSelector.get_metadata_routing) · [PatternSelector.set_transform_request](#PatternSelector.set_transform_request) · [discover_sequences](#discover_sequences) · [recommend](#recommend) · [select](#select) · [visualize](#visualize)

<a id="PatternSelector.fit"></a>

## PatternSelector.fit

[К оглавлению](#contents)

**Обучение генератора**

Отбирает определения по тренировочным строкам. Для массива прогнозов используйте `baseline` в fit.

```python
PatternSelector.fit(X, y, *, baseline=None, as_of=None, label_available_at=None,
    label_delay=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame` | обязательный | События с доступными на момент решения полями. Клиент и время обязательны. |
| `y` | `array-like` | обязательный | Метки классификации для строк X. Обязательны при обучении, в том числе в `fit_transform`. |
| `baseline` | `column \| array-like \| None` | `None` | Внешний прогноз для каждой строки, полученный без её метки. Для Bias Scan нужны откалиброванные вероятности или их логиты. Передайте вектор в fit или имя колонки в конструкторе. |
| `as_of` | `datetime \| str \| None` | `None` | Время обучения. При указанной дате нужны строго более ранние операция и доступность её метки. |
| `label_available_at` | `str \| None` | `None` | Колонка даты получения метки. Используйте вместе с as_of вместо label_delay. |
| `label_delay` | `duration \| None` | `None` | Постоянная задержка разметки с as_of. Для разных сроков используйте label_available_at. |

### Результат

`PatternSelector` — Оценщик с полями `report_` и `selected_features_`. На новых данных вызовите `transform`.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.PatternSelector(entity="client", time="at", events="channel",
                        values="amount", windows=[1, 3, 5], budget=32, device="cpu")
fs.fit(X, y)
print(fs.selected_features_)
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[PatternSelector](#PatternSelector) · [discover_sequences](#discover_sequences)

<a id="PatternSelector.fit_transform"></a>

## PatternSelector.fit_transform

[К оглавлению](#contents)

**Получение обучающей матрицы**

Обучение и вычисление на тех же строках. Для проверки оставьте отдельный период.

```python
PatternSelector.fit_transform(X, y=None, **fit_params)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Двумерная матрица признаков без цели. Для DataFrame используйте исходные имена, для плотного NumPy-массива — позиции от нуля. |
| `y` | `array-like` | `None` | Метки классификации для строк X. Обязательны при обучении, в том числе в `fit_transform`. |
| `**fit_params` | `keyword arguments` | `—` | Именованные аргументы `fit`, например `groups` или `baseline`, с длиной текущей обучающей части. |

### Результат

`DataFrame` — Колонки в порядке рейтинга.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.PatternSelector(entity="client", time="at", events="channel",
                        values="amount", windows=[1, 3, 5], budget=32, device="cpu")
print(fs.fit_transform(X, y).head())
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[PatternSelector](#PatternSelector) · [discover_sequences](#discover_sequences)

<a id="PatternSelector.transform"></a>

## PatternSelector.transform

[К оглавлению](#contents)

**Применение формул**

Используются только уже отобранные определения. Цель не нужна.

```python
PatternSelector.transform(X, context=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame` | обязательный | Новая порция журнала. Индекс и порядок сохраняются, цель не требуется. |
| `context` | `DataFrame \| None` | `None` | Прошлые события до первого момента анализируемой выборки. Для обученных генераторов по журналу. Метки не нужны. |

### Результат

`DataFrame` — Те же индексы, что у X. При пустом выборе нет столбцов.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.PatternSelector(entity="client", time="at", events="channel",
                        values="amount", windows=[1, 3, 5], budget=32, device="cpu")
fs.fit(X.iloc[:1600], y.iloc[:1600])
print(fs.transform(X.iloc[1600:], context=X.iloc[:1600]).head())
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[PatternSelector](#PatternSelector) · [discover_sequences](#discover_sequences)

<a id="PatternSelector.get_params"></a>

## PatternSelector.get_params

[К оглавлению](#contents)

**Параметры конструктора**

Прочитайте настройки без обученных формул.

```python
PatternSelector.get_params(deep=True)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `deep` | `bool` | `True` | Включить также параметры вложенных оценщиков, если они присутствуют. |

### Результат

`dict` — Имена параметров и их значения.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.PatternSelector(entity="client", time="at", events="channel",
                        values="amount", windows=[1, 3, 5], budget=32, device="cpu")
print(fs.get_params()['budget'])
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[PatternSelector](#PatternSelector) · [discover_sequences](#discover_sequences)

<a id="PatternSelector.set_params"></a>

## PatternSelector.set_params

[К оглавлению](#contents)

**Изменить параметры**

После изменения заново вызовите fit.

```python
PatternSelector.set_params(**params)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `**params` | `keyword arguments` | `—` | Имена и новые значения параметров конструктора. Изменения учитываются при следующем обучении. |

### Результат

`PatternSelector` — Оценщик с новыми настройками.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.PatternSelector(entity="client", time="at", events="channel",
                        values="amount", windows=[1, 3, 5], budget=32, device="cpu")
print(fs.set_params(top_k=2).fit_transform(X, y).shape)
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[PatternSelector](#PatternSelector) · [discover_sequences](#discover_sequences)

<a id="PatternSelector.set_fit_request"></a>

## PatternSelector.set_fit_request

[К оглавлению](#contents)

**Передача скора**

Маршрутизация метаданных scikit-learn.

```python
PatternSelector.set_fit_request(*, as_of='$UNCHANGED$', baseline='$UNCHANGED$',
    label_available_at='$UNCHANGED$', label_delay='$UNCHANGED$')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `as_of` | `bool \| str \| None` | `'$UNCHANGED$'` | Запрос метаданных scikit-learn при включённой маршрутизации. True запрашивает параметр, строка задаёт псевдоним. |
| `baseline` | `bool \| str \| None` | `'$UNCHANGED$'` | Запрос метаданных scikit-learn при включённой маршрутизации. True запрашивает параметр, строка задаёт псевдоним. |
| `label_available_at` | `bool \| str \| None` | `'$UNCHANGED$'` | Запрос метаданных scikit-learn при включённой маршрутизации. True запрашивает параметр, строка задаёт псевдоним. |
| `label_delay` | `bool \| str \| None` | `'$UNCHANGED$'` | Запрос метаданных scikit-learn при включённой маршрутизации. True запрашивает параметр, строка задаёт псевдоним. |

### Результат

`PatternSelector` — Обновлённые запросы.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.PatternSelector(entity="client", time="at", events="channel",
                        values="amount", windows=[1, 3, 5], budget=32, device="cpu")
from sklearn import config_context
with config_context(enable_metadata_routing=True):
    fs.set_fit_request(baseline=True)
    print(fs.get_metadata_routing())
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[PatternSelector](#PatternSelector) · [discover_sequences](#discover_sequences)

<a id="PatternSelector.get_feature_names_out"></a>

## PatternSelector.get_feature_names_out

[К оглавлению](#contents)

**Имена полученных признаков**

Имена вычисляемых признаков в порядке выходной матрицы. Одному исходному столбцу могут соответствовать несколько имён.

```python
PatternSelector.get_feature_names_out(input_features=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `input_features` | `array-like \| None` | `None` | Имена исходных столбцов в порядке обучения. При наличии `feature_names_in_` должны совпадать с ним. Для массива без имён формируются `x0`, `x1` и далее. |

### Результат

`ndarray` — Имена столбцов результата `transform`.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.PatternSelector(entity="client", time="at", events="channel",
                        values="amount", windows=[1, 3, 5], budget=32, device="cpu")
fs.fit(X, y)
print(fs.get_feature_names_out())
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[PatternSelector](#PatternSelector) · [discover_sequences](#discover_sequences)

<a id="PatternSelector.set_output"></a>

## PatternSelector.set_output

[К оглавлению](#contents)

**Формат выхода трансформера**

Унаследованная настройка упаковки выходных данных scikit-learn.

```python
PatternSelector.set_output(*, transform=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `transform` | `str \| None` | `None` | `default` сохраняет стандартный вывод, `pandas` запрашивает DataFrame. `None` оставляет прежнюю настройку. Для `polars` нужна поддержка соответствующей версии scikit-learn и установленный Polars. |

### Результат

`PatternSelector` — Оценщик с выбранным форматом преобразования.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.PatternSelector(entity="client", time="at", events="channel",
                        values="amount", windows=[1, 3, 5], budget=32, device="cpu")
fs.set_output(transform='pandas')
print(fs.fit_transform(X, y).columns)
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[PatternSelector](#PatternSelector) · [discover_sequences](#discover_sequences)

<a id="PatternSelector.get_metadata_routing"></a>

## PatternSelector.get_metadata_routing

[К оглавлению](#contents)

**Правила передачи контекста**

Описывает, какие дополнительные параметры запрашивает оценщик у конвейера scikit-learn.

```python
PatternSelector.get_metadata_routing()
```

### Результат

`MetadataRequest` — Метаданные маршрутизации без самих строк истории.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.PatternSelector(entity="client", time="at", events="channel",
                        values="amount", windows=[1, 3, 5], budget=32, device="cpu")
print(fs.get_metadata_routing())
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[PatternSelector](#PatternSelector) · [discover_sequences](#discover_sequences)

<a id="PatternSelector.set_transform_request"></a>

## PatternSelector.set_transform_request

[К оглавлению](#contents)

**Запрос предыстории через маршрутизацию**

Настраивает передачу `context` внешним оценщиком. Для вызова `fs.transform(X, context=...)` напрямую маршрутизация не требуется.

```python
PatternSelector.set_transform_request(*, context='$UNCHANGED$')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `context` | `bool \| str \| None` | `'$UNCHANGED$'` | Запрос метаданных scikit-learn при включённой маршрутизации. True запрашивает параметр, строка задаёт псевдоним. |

### Результат

`PatternSelector` — Объект с обновлёнными запросами метаданных.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events.drop(columns="fraud")
y = events["fraud"]
fs = ms.PatternSelector(entity="client", time="at", events="channel",
                        values="amount", windows=[1, 3, 5], budget=32, device="cpu")
from sklearn import config_context
with config_context(enable_metadata_routing=True):
    fs.set_transform_request(context=True)
    print(fs.get_metadata_routing())
```

### См. также

[Правила](../RULES.md) · [Цепочки и интервалы](../PATTERNS.md)

[PatternSelector](#PatternSelector) · [discover_sequences](#discover_sequences)

<a id="discover_graphs"></a>

## discover_graphs

[К оглавлению](#contents)

**Поиск графовых признаков**

Проверьте, связаны ли с целью прошлые контакты клиента с объектом, общие соседи или риск по уже известным исходам.

```python
mifsift.discover_graphs(data, target, *, baseline=None, as_of=None, **kwargs)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `data` | `pandas.DataFrame` | обязательный | Журнал с одной строкой на операцию. В момент решения должны быть известны идентификатор клиента, время и значения текущих связей. |
| `target` | `column \| array-like` | обязательный | Имя колонки или вектор бинарных меток в порядке строк. В оцениваемой части нужны оба класса. Индекс Series должен совпадать с индексом таблицы. |
| `baseline` | `column \| array-like \| None` | `None` | Внешний прогноз для каждой строки, полученный без её метки. Для Bias Scan нужны откалиброванные вероятности или их логиты. Передайте вектор в fit или имя колонки в конструкторе. |
| `as_of` | `datetime \| str \| None` | `None` | Время обучения. При указанной дате нужны строго более ранние операция и доступность её метки. |
| `**kwargs` | `keyword arguments` | `—` | Параметры GraphSelector. Обязательны `entity`, `time`, `links`. Для риска по известным исходам передайте также `risk_label` и `label_available_at`. |

### Результат

`GraphSelector` — Обученный объект с рейтингом `report_` и выходными именами `selected_features_`.

### Какие связи учитываются

Для текущей пары A–Q учитываются только более ранние операции. `pair_count` считает прошлые обращения A к Q. Степени вершин считают разных соседей. `shared_neighbors` считает других пользователей Q, которые встречались с A на ином объекте P. Для `temporal_paths` требуется последовательность A–P → B–P → B–Q со строго возрастающим временем. Каждый B засчитывается один раз.

### Риск и доступность меток

`link_risk` оценивает долю положительных исходов на Q. `neighbor_risk` считает эту долю на других объектах у соседей Q, исключая A. В обоих случаях нужны исходы с известным временем раскрытия строго до текущего решения. Без известных исходов результат равен NaN.

### Как читать поддержку

`support` считает строки с конечным значением, `active_rows` — строки со значением больше нуля, `positives` — положительные метки среди строк с конечным значением.

### Оценка на будущем периоде

Рейтинг в `report_` получен при обучении. Для проверки отложите следующий период и передайте обученный объект как `discovery` в `select`, `quick_select` или `recommend`. Для журнала передайте также `context`. Для обзора оценок вызовите `ms.visualize(fs)`.

### Пример

Используется [таблица из примера](#sequence_data).

```python
past = events.iloc[:1600].copy()
past["known"] = past["at"] + pd.Timedelta("2h")
future = events.iloc[1600:][["client", "at", "channel"]]
graph = ms.discover_graphs(
    past, "fraud", entity="client", time="at", links="channel",
    risk_label="fraud", label_available_at="known", as_of=future["at"].min(),
    windows=["1d"], top_k=3, device="cpu",
)
print(graph.report_[["feature", "support", "active_rows", "selected"]])
print(graph.transform(future, context=past).head())
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[GraphSelector](#GraphSelector) · [select](#select) · [recommend](#recommend) · [visualize](#visualize) · [PatternSelector](#PatternSelector) · [SequenceSelector](#SequenceSelector)

<a id="GraphSelector"></a>

## GraphSelector

[К оглавлению](#contents)

**Поиск графовых признаков в конвейере**

Проверьте, связаны ли с целью прошлые контакты клиента с объектом, общие соседи или риск по уже известным исходам.

```python
mifsift.GraphSelector(*, entity, time, links, windows=('1d', '7d'),
    aggregations='auto', max_neighbors=32, min_support=2, top_k=6,
    risk_label=None, label_available_at=None, conditional=None, baseline=None,
    baseline_kind='logit', score='auto', device='auto', positive_label=None,
    random_state=42, config=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `entity` | `str` | обязательный | Колонка идентификатора клиента или другого субъекта. Пропуски недопустимы. |
| `time` | `str` | обязательный | Колонка времени решения в формате datetime или ISO. События с одинаковым временем не видят друг друга. |
| `links` | `str \| Sequence[str]` | обязательный | Например, `['device', 'merchant']`. Каждый столбец задаёт отдельный двудольный граф. Пропущенный ключ даёт NaN и не создаёт ребро. |
| `windows` | `str \| None \| Sequence` | `('1d', '7d')` | От 1 до 32 разных длительностей. Окно `'6h'` охватывает [t − 6 часов, t). `None` использует всё доступное прошлое. `'auto'` задаёт одни и семь суток. Количество операций здесь не применяется. |
| `aggregations` | `str \| Sequence[str]` | `'auto'` | `pair_count`, `entity_degree`, `link_degree`, `shared_neighbors`, `temporal_paths`. При наличии двух полей разметки доступны также `link_risk` и `neighbor_risk`. Режим `'auto'` включает все доступные варианты. |
| `max_neighbors` | `int` | `32` | Сколько последних различных соседей обходить с каждой стороны при поиске косвенных связей. Лимит может уменьшить число найденных совпадений. Прямые счётчики и `link_risk` точны независимо от него. |
| `min_support` | `int` | `2` | Минимум обучающих строк с конечным значением признака. Нули учитываются. Условие не ограничивает число положительных меток. |
| `top_k` | `int \| None` | `6` | Максимум выбранных признаков. None оставляет все уникальные допустимые с положительным score. |
| `risk_label` | `str \| None` | `None` | Колонка исходов для распространения риска. На оцениваемых строках значения должны совпадать с исходными метками цели. Требует `label_available_at`. |
| `label_available_at` | `str \| None` | `None` | Колонка с моментом появления результата. Для графового риска учитываются только результаты, ставшие известными строго до прогноза. NaT означает неизвестный исход. С `as_of` можно ограничить обучение по дате разметки и без `risk_label`. |
| `conditional` | `sequence \| None` | `None` | Условные поля для MI и MDL. Bias Scan проверяет переданный прогноз. Отдельно эти поля к нему не подгоняются. |
| `baseline` | `column \| array-like \| None` | `None` | Внешний прогноз для каждой строки, полученный без её метки. Для Bias Scan нужны откалиброванные вероятности или их логиты. Передайте вектор в fit или имя колонки в конструкторе. |
| `baseline_kind` | `str` | `'logit'` | Шкала переданного вектора. `logit` означает необработанный логарифм шансов, `probability` — вероятность от 0 до 1 с ограничением краёв перед логитом. |
| `score` | `str` | `'auto'` | `mi` оценивает связь с целью с поправкой на случайность, `mdl` вычитает стоимость описания, `bias_scan` ищет недооценку риска. `auto` выбирает Bias Scan при наличии прогноза, иначе MI. |
| `device` | `str` | `'auto'` | Доступный ускоритель для поддерживаемых операций MI. По умолчанию `'auto'`. Сами признаки рассчитываются на CPU. |
| `positive_label` | `Hashable \| None` | `None` | Метка события при двух классах. По умолчанию второй класс в порядке кодирования. Указывайте явно, если событие обозначено нулём или строкой. |
| `random_state` | `int` | `42` | Начальное состояние генераторов для подвыборок, разбиений и стохастических методов. Один и тот же seed не гарантирует идентичности между устройствами. |
| `config` | `Config \| None` | `None` | Параметры оценки кандидатов, включая разбиение чисел на группы, учёт условий и нормировку MI. |

### Результат

`GraphSelector` — Оценщик с заданными параметрами. Вызовите `fit` до расчёта на новых строках.

### Какие связи учитываются

Для текущей пары A–Q учитываются только более ранние операции. `pair_count` считает прошлые обращения A к Q. Степени вершин считают разных соседей. `shared_neighbors` считает других пользователей Q, которые встречались с A на ином объекте P. Для `temporal_paths` требуется последовательность A–P → B–P → B–Q со строго возрастающим временем. Каждый B засчитывается один раз.

### Риск и доступность меток

`link_risk` оценивает долю положительных исходов на Q. `neighbor_risk` считает эту долю на других объектах у соседей Q, исключая A. В обоих случаях нужны исходы с известным временем раскрытия строго до текущего решения. Без известных исходов результат равен NaN.

### Как читать поддержку

`support` считает строки с конечным значением, `active_rows` — строки со значением больше нуля, `positives` — положительные метки среди строк с конечным значением.

### Оценка на будущем периоде

Рейтинг в `report_` получен при обучении. Для проверки отложите следующий период и передайте обученный объект как `discovery` в `select`, `quick_select` или `recommend`. Для журнала передайте также `context`. Для обзора оценок вызовите `ms.visualize(fs)`.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel"]]
y = events["fraud"]
fs = ms.GraphSelector(
    entity="client", time="at", links="channel", windows=["6h", "1d"],
    top_k=3, device="cpu",
)
fs.fit(X, y)
print(fs.report_.head(3))
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[GraphSelector.fit](#GraphSelector.fit) · [GraphSelector.fit_transform](#GraphSelector.fit_transform) · [GraphSelector.transform](#GraphSelector.transform) · [GraphSelector.set_fit_request](#GraphSelector.set_fit_request) · [GraphSelector.set_params](#GraphSelector.set_params) · [GraphSelector.get_feature_names_out](#GraphSelector.get_feature_names_out) · [GraphSelector.get_metadata_routing](#GraphSelector.get_metadata_routing) · [GraphSelector.get_params](#GraphSelector.get_params) · [GraphSelector.set_output](#GraphSelector.set_output) · [GraphSelector.set_transform_request](#GraphSelector.set_transform_request) · [discover_graphs](#discover_graphs) · [select](#select) · [recommend](#recommend) · [visualize](#visualize) · [PatternSelector](#PatternSelector) · [SequenceSelector](#SequenceSelector)

<a id="GraphSelector.fit"></a>

## GraphSelector.fit

[К оглавлению](#contents)

**Обучение по доступным меткам**

Оценивает кандидаты по обучающей части. Передайте момент отсечения через `as_of`. Сведения о доступности меток нужны при задержке разметки.

```python
GraphSelector.fit(X, y, *, baseline=None, as_of=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `pandas.DataFrame` | обязательный | Журнал с одной строкой на операцию. В момент решения должны быть известны идентификатор клиента, время и значения текущих связей. |
| `y` | `column \| array-like` | обязательный | Имя колонки или вектор бинарных меток в порядке строк. В оцениваемой части нужны оба класса. Индекс Series должен совпадать с индексом таблицы. |
| `baseline` | `column \| array-like \| None` | `None` | Внешний прогноз для каждой строки, полученный без её метки. Для Bias Scan нужны откалиброванные вероятности или их логиты. Передайте вектор в fit или имя колонки в конструкторе. |
| `as_of` | `datetime \| str \| None` | `None` | Время обучения. При указанной дате нужны строго более ранние операция и доступность её метки. |

### Результат

`GraphSelector` — Обученный объект с рейтингом `report_` и выходными именами `selected_features_`.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel"]]
y = events["fraud"]
fs = ms.GraphSelector(
    entity="client", time="at", links="channel", windows=["6h", "1d"],
    top_k=3, device="cpu",
)
cutoff = X["at"].iloc[1600]
fs.fit(X, y, as_of=cutoff)
print(fs.selected_features_)
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[GraphSelector](#GraphSelector) · [discover_graphs](#discover_graphs)

<a id="GraphSelector.fit_transform"></a>

## GraphSelector.fit_transform

[К оглавлению](#contents)

**Обучение и расчёт на тех же строках**

Вызывает `fit`, затем преобразует весь переданный X. Для независимой оценки оставьте следующий период отдельно.

```python
GraphSelector.fit_transform(X, y=None, **fit_params)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `pandas.DataFrame` | обязательный | Журнал с одной строкой на операцию. В момент решения должны быть известны идентификатор клиента, время и значения текущих связей. |
| `y` | `column \| array-like` | `None` | Имя колонки или вектор бинарных меток в порядке строк. В оцениваемой части нужны оба класса. Индекс Series должен совпадать с индексом таблицы. |
| `**fit_params` | `keyword arguments` | `—` | Параметры `fit` для текущей части данных. Допустимы `baseline`, `as_of`. |

### Результат

`pandas.DataFrame` — Значения выбранных признаков в исходном порядке строк.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel"]]
y = events["fraud"]
fs = ms.GraphSelector(
    entity="client", time="at", links="channel", windows=["6h", "1d"],
    top_k=3, device="cpu",
)
print(fs.fit_transform(X, y).head())
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[GraphSelector](#GraphSelector) · [discover_graphs](#discover_graphs)

<a id="GraphSelector.transform"></a>

## GraphSelector.transform

[К оглавлению](#contents)

**Применение к новым событиям**

Использует зафиксированные определения. Предыстория не сохраняется в оценщике. Обновляйте её при переходе к следующей порции журнала.

```python
GraphSelector.transform(X, context=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `pandas.DataFrame` | обязательный | Новые события с ключами графа и временем. Если меток нет, для риска используются только раскрытые исходы из `context`. Для обновления риска в новой порции нужны обе колонки разметки. |
| `context` | `pandas.DataFrame \| None` | `None` | Более ранний журнал. Максимальное время контекста должно быть строго меньше минимального времени X. Без контекста расчёт начинается с пустого графа. |

### Результат

`pandas.DataFrame` — Только выбранные столбцы с индексом X. При пустом выборе результат имеет ноль столбцов.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel"]]
y = events["fraud"]
fs = ms.GraphSelector(
    entity="client", time="at", links="channel", windows=["6h", "1d"],
    top_k=3, device="cpu",
)
fs.fit(X.iloc[:1600], y.iloc[:1600])
future = X.iloc[1600:]
generated = fs.transform(future, context=X.iloc[:1600])
assert generated.index.equals(future.index)
print(generated.head())
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[GraphSelector](#GraphSelector) · [discover_graphs](#discover_graphs)

<a id="GraphSelector.set_fit_request"></a>

## GraphSelector.set_fit_request

[К оглавлению](#contents)

**Передача прогноза и времени отсечения**

Настройте запросы метаданных `fit` у внешнего оценщика scikit-learn. Для прямого вызова `fit` маршрутизация не требуется.

```python
GraphSelector.set_fit_request(*, as_of='$UNCHANGED$', baseline='$UNCHANGED$')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `as_of` | `bool \| str \| None` | `'$UNCHANGED$'` | Запрос метаданных scikit-learn при включённой маршрутизации. True запрашивает параметр, строка задаёт псевдоним. |
| `baseline` | `bool \| str \| None` | `'$UNCHANGED$'` | Запрос метаданных scikit-learn при включённой маршрутизации. True запрашивает параметр, строка задаёт псевдоним. |

### Результат

`GraphSelector` — Оценщик с обновлёнными запросами.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel"]]
y = events["fraud"]
fs = ms.GraphSelector(
    entity="client", time="at", links="channel", windows=["6h", "1d"],
    top_k=3, device="cpu",
)
from sklearn import config_context
with config_context(enable_metadata_routing=True):
    fs.set_fit_request(baseline=True, as_of=True)
    print(fs.get_metadata_routing())
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[GraphSelector](#GraphSelector) · [discover_graphs](#discover_graphs)

<a id="GraphSelector.set_params"></a>

## GraphSelector.set_params

[К оглавлению](#contents)

**Изменение параметров**

После изменения настроек повторите обучение.

```python
GraphSelector.set_params(**params)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `**params` | `keyword arguments` | `—` | Имена и новые значения параметров конструктора. Изменения учитываются при следующем обучении. |

### Результат

`GraphSelector` — Тот же оценщик с новыми настройками.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel"]]
y = events["fraud"]
fs = ms.GraphSelector(
    entity="client", time="at", links="channel", windows=["6h", "1d"],
    top_k=3, device="cpu",
)
fs.set_params(top_k=2).fit(X, y)
print(fs.get_feature_names_out())
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[GraphSelector](#GraphSelector) · [discover_graphs](#discover_graphs)

<a id="GraphSelector.get_feature_names_out"></a>

## GraphSelector.get_feature_names_out

[К оглавлению](#contents)

**Имена полученных признаков**

Имена вычисляемых признаков в порядке выходной матрицы. Одному исходному столбцу могут соответствовать несколько имён.

```python
GraphSelector.get_feature_names_out(input_features=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `input_features` | `array-like \| None` | `None` | Если переданы имена исходных колонок, они должны совпасть с именами и порядком входа при обучении. |

### Результат

`ndarray` — Имена столбцов результата `transform`.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel"]]
y = events["fraud"]
fs = ms.GraphSelector(
    entity="client", time="at", links="channel", windows=["6h", "1d"],
    top_k=3, device="cpu",
)
fs.fit(X, y)
print(fs.get_feature_names_out())
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[GraphSelector](#GraphSelector) · [discover_graphs](#discover_graphs)

<a id="GraphSelector.get_metadata_routing"></a>

## GraphSelector.get_metadata_routing

[К оглавлению](#contents)

**Правила передачи контекста**

Описывает, какие дополнительные параметры запрашивает оценщик у конвейера scikit-learn.

```python
GraphSelector.get_metadata_routing()
```

### Результат

`MetadataRequest` — Метаданные маршрутизации без самих строк истории.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel"]]
y = events["fraud"]
fs = ms.GraphSelector(
    entity="client", time="at", links="channel", windows=["6h", "1d"],
    top_k=3, device="cpu",
)
print(fs.get_metadata_routing())
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[GraphSelector](#GraphSelector) · [discover_graphs](#discover_graphs)

<a id="GraphSelector.get_params"></a>

## GraphSelector.get_params

[К оглавлению](#contents)

**Параметры трансформера**

Возвращает параметры конструктора для клонирования и подбора настроек.

```python
GraphSelector.get_params(deep=True)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `deep` | `bool` | `True` | Включить также параметры вложенных оценщиков, если они присутствуют. |

### Результат

`dict` — Словарь параметров без обученного состояния.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel"]]
y = events["fraud"]
fs = ms.GraphSelector(
    entity="client", time="at", links="channel", windows=["6h", "1d"],
    top_k=3, device="cpu",
)
print(fs.get_params()['windows'])
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[GraphSelector](#GraphSelector) · [discover_graphs](#discover_graphs)

<a id="GraphSelector.set_output"></a>

## GraphSelector.set_output

[К оглавлению](#contents)

**Формат выхода трансформера**

Унаследованная настройка упаковки выходных данных scikit-learn.

```python
GraphSelector.set_output(*, transform=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `transform` | `str \| None` | `None` | `default` сохраняет стандартный вывод, `pandas` запрашивает DataFrame. `None` оставляет прежнюю настройку. Для `polars` нужна поддержка соответствующей версии scikit-learn и установленный Polars. |

### Результат

`GraphSelector` — Оценщик с выбранным форматом преобразования.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel"]]
y = events["fraud"]
fs = ms.GraphSelector(
    entity="client", time="at", links="channel", windows=["6h", "1d"],
    top_k=3, device="cpu",
)
fs.set_output(transform='pandas')
print(fs.fit_transform(X, y).columns)
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[GraphSelector](#GraphSelector) · [discover_graphs](#discover_graphs)

<a id="GraphSelector.set_transform_request"></a>

## GraphSelector.set_transform_request

[К оглавлению](#contents)

**Запрос предыстории через маршрутизацию**

Настраивает передачу `context` внешним оценщиком. Для вызова `fs.transform(X, context=...)` напрямую маршрутизация не требуется.

```python
GraphSelector.set_transform_request(*, context='$UNCHANGED$')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `context` | `bool \| str \| None` | `'$UNCHANGED$'` | Запрос метаданных scikit-learn при включённой маршрутизации. True запрашивает параметр, строка задаёт псевдоним. |

### Результат

`GraphSelector` — Объект с обновлёнными запросами метаданных.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel"]]
y = events["fraud"]
fs = ms.GraphSelector(
    entity="client", time="at", links="channel", windows=["6h", "1d"],
    top_k=3, device="cpu",
)
from sklearn import config_context
with config_context(enable_metadata_routing=True):
    fs.set_transform_request(context=True)
    print(fs.get_metadata_routing())
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[GraphSelector](#GraphSelector) · [discover_graphs](#discover_graphs)

<a id="discover_states"></a>

## discover_states

[К оглавлению](#contents)

**Поиск переходов, скрытых состояний и формы сигнала**

Сравните марковскую цепь, скрытую марковскую модель и расстояния до коротких шаблонов в истории.

```python
mifsift.discover_states(data, target, *, as_of=None, label_available_at=None,
    label_delay=None, baseline=None, **kwargs)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `data` | `pandas.DataFrame` | обязательный | События в длинной таблице с ключами `entity` и `time` или уже прошлые наблюдения в массивах по строкам. Задайте хотя бы один источник из `events` или `values`. |
| `target` | `column \| array-like` | обязательный | Имя колонки или вектор бинарных меток в порядке строк. В оцениваемой части нужны оба класса. Индекс Series должен совпадать с индексом таблицы. |
| `as_of` | `datetime \| str \| None` | `None` | Время обучения. При указанной дате нужны строго более ранние операция и доступность её метки. |
| `label_available_at` | `str \| None` | `None` | Колонка даты получения метки. Используйте вместе с as_of вместо label_delay. |
| `label_delay` | `duration \| None` | `None` | Постоянная задержка разметки с as_of. Для разных сроков используйте label_available_at. |
| `baseline` | `column \| array-like \| None` | `None` | Внешний прогноз для каждой строки, полученный без её метки. Для Bias Scan нужны откалиброванные вероятности или их логиты. Передайте вектор в fit или имя колонки в конструкторе. |
| `**kwargs` | `keyword arguments` | `—` | Параметры StateSelector. Для журнала задайте `entity` и `time`, для готовых массивов оставьте `entity=None`. В обоих случаях укажите `values` или `events`. |

### Результат

`StateSelector` — Обученный объект с рейтингом `report_` и выходными именами `selected_features_`.

### Вероятности переходов и состояний

`markov` оценивает неожиданность перехода как отрицательный логарифм вероятности, долю смен символа и энтропию следующего символа. Для `hmm` в каждом окне выполняется прямая фильтрация от левой границы. Признаки `state_0`, `state_1` и далее дают вероятности состояний в конце окна.

### Сходство формы

Из прошлых наблюдений обоих классов выбираются короткие числовые фрагменты. Для каждого образца в `template` ищется минимальное среднеквадратическое расстояние после раздельной стандартизации образца и фрагментов окна. Чем ближе к нулю, тем больше сходство. Если нет подходящего фрагмента, результат равен NaN.

### Какие наблюдения доступны

В журнале используются только более ранние операции клиента. Для массивов лучше передать времена элементов через `timestamps`, чтобы проверить отсутствие будущих значений. Без меток времени вход должен уже содержать только прошлые данные.

### Оценка на будущем периоде

Рейтинг в `report_` получен при обучении. Для проверки отложите следующий период и передайте обученный объект как `discovery` в `select`, `quick_select` или `recommend`. Для журнала передайте также `context`. Для обзора оценок вызовите `ms.visualize(fs)`.

### Пример

Используется [таблица из примера](#sequence_data).

```python
states = ms.discover_states(
    cells.iloc[:1600], "fraud", events="channels", values="past",
    time="at", timestamps="when", windows=[5, "3h"],
    method=["markov", "hmm", "shapelets"], top_k=3, device="cpu",
)
future = cells.iloc[1600:][["at", "when", "channels", "past"]]
print(states.report_[["feature", "kind", "score", "selected"]].head())
print(states.transform(future).head())
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[StateSelector](#StateSelector) · [select](#select) · [recommend](#recommend) · [visualize](#visualize) · [PatternSelector](#PatternSelector) · [SequenceSelector](#SequenceSelector)

<a id="StateSelector"></a>

## StateSelector

[К оглавлению](#contents)

**Поиск переходов, скрытых состояний и формы сигнала в конвейере**

Сравните марковскую цепь, скрытую марковскую модель и расстояния до коротких шаблонов в истории.

```python
mifsift.StateSelector(*, entity=None, time=None, events=None, values=None,
    method='auto', windows=(5, 10, 20), budget=32, top_k=5, random_state=42,
    timestamps=None, order='oldest_first', n_states=3, n_iter=8, max_symbols=32,
    max_train_events=50000, max_history=128, shapelet_lengths=(3, 5),
    min_support=2, score='auto', baseline=None, baseline_kind='logit',
    conditional=None, positive_label=None, config=None, device='auto')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `entity` | `str \| None` | `None` | Имя столбца с идентификатором объекта. При заданном `entity` одна строка соответствует событию, `time` обязателен. Без `entity` каждая ячейка источника содержит историю своей строки. |
| `time` | `str \| None` | `None` | Столбец текущего времени события. Нужен для длинной таблицы, датированных массивов и проверки доступности прошлых меток. |
| `events` | `str \| Sequence[str] \| None` | `None` | Категориальные источники для марковских моделей. Каждая колонка задаёт свой поток символов. Пропуск и категории вне обученного словаря получают разные коды. |
| `values` | `str \| Sequence[str] \| None` | `None` | Числовые источники. Для марковских моделей отдельное значение кодируется по обучающим границам, для shapelets используются последовательные числовые фрагменты. Не повторяйте имена из `events`. |
| `method` | `str \| Sequence[str]` | `'auto'` | `'markov'` оценивает переходы, `'hmm'` моделирует скрытые состояния, `'shapelets'` ищет близкие по форме фрагменты в `values`. Допустим список. `'auto'` включает все подходящие методы. |
| `windows` | `int \| str \| None \| Sequence` | `(5, 10, 20)` | До 64 разных окон. Целое число задаёт последние N событий, длительность требует дат. `None` берёт доступную историю в пределах `max_history`. `'auto'` задаёт 5, 10 и 20 событий. |
| `budget` | `int` | `32` | Общий предел оцениваемых колонок. Распределяется между методами и источниками. При малом бюджете часть сочетаний может не попасть в поиск. |
| `top_k` | `int \| None` | `5` | Максимум выбранных признаков. None оставляет все уникальные допустимые с положительным score. |
| `random_state` | `int` | `42` | Начальное состояние генераторов для подвыборок, разбиений и стохастических методов. Один и тот же seed не гарантирует идентичности между устройствами. |
| `timestamps` | `str \| Mapping[str, str] \| None` | `None` | Для массивов — колонка дат прошлых событий или соответствие источников колонкам дат, например `{'past': 'when'}`. Длины дат и значений в строке должны совпадать. |
| `order` | `str` | `'oldest_first'` | Порядок элементов в массивах. `oldest_first` означает от старого к новому, `newest_first` — от нового к старому. Поддерживайте одинаковый порядок значений и временных отметок. |
| `n_states` | `int` | `3` | Количество скрытых состояний HMM от 2 до 12. Номера состояний не задают порядок риска и могут измениться при переобучении. |
| `n_iter` | `int` | `8` | Число итераций алгоритма Баума — Велша от 1 до 100. Модель обучается по наблюдаемым символам. |
| `max_symbols` | `int` | `32` | Размер словаря марковской модели от 3 до 256, включая служебные коды. Для чисел используются до восьми групп плюс пропуск. |
| `max_train_events` | `int` | `50000` | Предел числа прошлых наблюдений для обучения каждой марковской модели. Истории разделяются на независимые блоки до 64 событий. При превышении лимита берётся случайная выборка блоков. |
| `max_history` | `int` | `128` | Предел длины каждого окна от 1 до 4096 наблюдений. Сохраняются последние позиции. Ограничение действует также для длительности и `None`. |
| `shapelet_lengths` | `tuple[int, ...] \| list[int]` | `(3, 5)` | Уникальные длины числовых шаблонов от 3 до 64. Фрагмент должен целиком помещаться в окно. Пропуски и постоянные значения внутри фрагмента исключают его из сравнения. |
| `min_support` | `int` | `2` | Минимум обучающих строк с конечным значением признака. Нули учитываются. Условие не ограничивает число положительных меток. |
| `score` | `str` | `'auto'` | `mi` оценивает связь с целью с поправкой на случайность, `mdl` вычитает стоимость описания, `bias_scan` ищет недооценку риска. `auto` выбирает Bias Scan при наличии прогноза, иначе MI. |
| `baseline` | `column \| array-like \| None` | `None` | Внешний прогноз для каждой строки, полученный без её метки. Для Bias Scan нужны откалиброванные вероятности или их логиты. Передайте вектор в fit или имя колонки в конструкторе. |
| `baseline_kind` | `str` | `'logit'` | Шкала переданного вектора. `logit` означает необработанный логарифм шансов, `probability` — вероятность от 0 до 1 с ограничением краёв перед логитом. |
| `conditional` | `sequence \| None` | `None` | Условные поля для MI и MDL. Bias Scan проверяет переданный прогноз. Отдельно эти поля к нему не подгоняются. |
| `positive_label` | `Hashable \| None` | `None` | Метка события при двух классах. По умолчанию второй класс в порядке кодирования. Указывайте явно, если событие обозначено нулём или строкой. |
| `config` | `Config \| None` | `None` | Параметры оценки кандидатов, включая разбиение чисел на группы, учёт условий и нормировку MI. |
| `device` | `str` | `'auto'` | Доступный ускоритель для поддерживаемых операций MI. По умолчанию `'auto'`. Сами признаки рассчитываются на CPU. |

### Результат

`StateSelector` — Оценщик с заданными параметрами. Вызовите `fit` до расчёта на новых строках.

### Вероятности переходов и состояний

`markov` оценивает неожиданность перехода как отрицательный логарифм вероятности, долю смен символа и энтропию следующего символа. Для `hmm` в каждом окне выполняется прямая фильтрация от левой границы. Признаки `state_0`, `state_1` и далее дают вероятности состояний в конце окна.

### Сходство формы

Из прошлых наблюдений обоих классов выбираются короткие числовые фрагменты. Для каждого образца в `template` ищется минимальное среднеквадратическое расстояние после раздельной стандартизации образца и фрагментов окна. Чем ближе к нулю, тем больше сходство. Если нет подходящего фрагмента, результат равен NaN.

### Какие наблюдения доступны

В журнале используются только более ранние операции клиента. Для массивов лучше передать времена элементов через `timestamps`, чтобы проверить отсутствие будущих значений. Без меток времени вход должен уже содержать только прошлые данные.

### Оценка на будущем периоде

Рейтинг в `report_` получен при обучении. Для проверки отложите следующий период и передайте обученный объект как `discovery` в `select`, `quick_select` или `recommend`. Для журнала передайте также `context`. Для обзора оценок вызовите `ms.visualize(fs)`.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel", "amount"]]
y = events["fraud"]
fs = ms.StateSelector(
    entity="client", time="at", events="channel", values="amount",
    windows=[5, 10], budget=20, top_k=3, device="cpu",
)
fs.fit(X, y)
print(fs.report_.head(3))
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[StateSelector.fit](#StateSelector.fit) · [StateSelector.fit_transform](#StateSelector.fit_transform) · [StateSelector.transform](#StateSelector.transform) · [StateSelector.set_fit_request](#StateSelector.set_fit_request) · [StateSelector.set_params](#StateSelector.set_params) · [StateSelector.get_feature_names_out](#StateSelector.get_feature_names_out) · [StateSelector.get_metadata_routing](#StateSelector.get_metadata_routing) · [StateSelector.get_params](#StateSelector.get_params) · [StateSelector.set_output](#StateSelector.set_output) · [StateSelector.set_transform_request](#StateSelector.set_transform_request) · [discover_states](#discover_states) · [select](#select) · [recommend](#recommend) · [visualize](#visualize) · [PatternSelector](#PatternSelector) · [SequenceSelector](#SequenceSelector)

<a id="StateSelector.fit"></a>

## StateSelector.fit

[К оглавлению](#contents)

**Обучение по доступным меткам**

Оценивает кандидаты по обучающей части. Передайте момент отсечения через `as_of`. Сведения о доступности меток нужны при задержке разметки.

```python
StateSelector.fit(X, y, *, baseline=None, as_of=None, label_available_at=None,
    label_delay=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `pandas.DataFrame` | обязательный | События в длинной таблице с ключами `entity` и `time` или уже прошлые наблюдения в массивах по строкам. Задайте хотя бы один источник из `events` или `values`. |
| `y` | `column \| array-like` | обязательный | Имя колонки или вектор бинарных меток в порядке строк. В оцениваемой части нужны оба класса. Индекс Series должен совпадать с индексом таблицы. |
| `baseline` | `column \| array-like \| None` | `None` | Внешний прогноз для каждой строки, полученный без её метки. Для Bias Scan нужны откалиброванные вероятности или их логиты. Передайте вектор в fit или имя колонки в конструкторе. |
| `as_of` | `datetime \| str \| None` | `None` | Время обучения. При указанной дате нужны строго более ранние операция и доступность её метки. |
| `label_available_at` | `str \| None` | `None` | Колонка даты получения метки. Используйте вместе с as_of вместо label_delay. |
| `label_delay` | `duration \| None` | `None` | Постоянная задержка разметки с as_of. Для разных сроков используйте label_available_at. |

### Результат

`StateSelector` — Обученный объект с рейтингом `report_` и выходными именами `selected_features_`.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel", "amount"]]
y = events["fraud"]
fs = ms.StateSelector(
    entity="client", time="at", events="channel", values="amount",
    windows=[5, 10], budget=20, top_k=3, device="cpu",
)
cutoff = X["at"].iloc[1600]
fs.fit(X, y, as_of=cutoff)
print(fs.selected_features_)
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[StateSelector](#StateSelector) · [discover_states](#discover_states)

<a id="StateSelector.fit_transform"></a>

## StateSelector.fit_transform

[К оглавлению](#contents)

**Обучение и расчёт на тех же строках**

Вызывает `fit`, затем преобразует весь переданный X. Для независимой оценки оставьте следующий период отдельно.

```python
StateSelector.fit_transform(X, y=None, **fit_params)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `pandas.DataFrame` | обязательный | События в длинной таблице с ключами `entity` и `time` или уже прошлые наблюдения в массивах по строкам. Задайте хотя бы один источник из `events` или `values`. |
| `y` | `column \| array-like` | `None` | Имя колонки или вектор бинарных меток в порядке строк. В оцениваемой части нужны оба класса. Индекс Series должен совпадать с индексом таблицы. |
| `**fit_params` | `keyword arguments` | `—` | Параметры `fit` для текущей части данных. Допустимы `baseline`, `as_of`, `label_available_at`, `label_delay`. |

### Результат

`pandas.DataFrame` — Значения выбранных признаков в исходном порядке строк.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel", "amount"]]
y = events["fraud"]
fs = ms.StateSelector(
    entity="client", time="at", events="channel", values="amount",
    windows=[5, 10], budget=20, top_k=3, device="cpu",
)
print(fs.fit_transform(X, y).head())
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[StateSelector](#StateSelector) · [discover_states](#discover_states)

<a id="StateSelector.transform"></a>

## StateSelector.transform

[К оглавлению](#contents)

**Применение к новым событиям**

Использует зафиксированные определения. Предыстория не сохраняется в оценщике. Обновляйте её при переходе к следующей порции журнала.

```python
StateSelector.transform(X, context=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `pandas.DataFrame` | обязательный | Новый журнал или массивы в том же формате и порядке элементов, что при обучении. Нужны ключи, даты и источники выбранных колонок. Цель не требуется. |
| `context` | `pandas.DataFrame \| None` | `None` | Предшествующие события для восстановления истории в длинном формате. Последнее время `context` должно быть строго меньше первого времени `X` даже у разных клиентов. Для массивов оставьте `None`. |

### Результат

`pandas.DataFrame` — Только выбранные столбцы с индексом X. При пустом выборе результат имеет ноль столбцов.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel", "amount"]]
y = events["fraud"]
fs = ms.StateSelector(
    entity="client", time="at", events="channel", values="amount",
    windows=[5, 10], budget=20, top_k=3, device="cpu",
)
fs.fit(X.iloc[:1600], y.iloc[:1600])
future = X.iloc[1600:]
generated = fs.transform(future, context=X.iloc[:1600])
assert generated.index.equals(future.index)
print(generated.head())
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[StateSelector](#StateSelector) · [discover_states](#discover_states)

<a id="StateSelector.set_fit_request"></a>

## StateSelector.set_fit_request

[К оглавлению](#contents)

**Передача прогноза и времени отсечения**

Настройте запросы метаданных `fit` у внешнего оценщика scikit-learn. Для прямого вызова `fit` маршрутизация не требуется.

```python
StateSelector.set_fit_request(*, as_of='$UNCHANGED$', baseline='$UNCHANGED$',
    label_available_at='$UNCHANGED$', label_delay='$UNCHANGED$')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `as_of` | `bool \| str \| None` | `'$UNCHANGED$'` | Запрос метаданных scikit-learn при включённой маршрутизации. True запрашивает параметр, строка задаёт псевдоним. |
| `baseline` | `bool \| str \| None` | `'$UNCHANGED$'` | Запрос метаданных scikit-learn при включённой маршрутизации. True запрашивает параметр, строка задаёт псевдоним. |
| `label_available_at` | `bool \| str \| None` | `'$UNCHANGED$'` | Запрос метаданных scikit-learn при включённой маршрутизации. True запрашивает параметр, строка задаёт псевдоним. |
| `label_delay` | `bool \| str \| None` | `'$UNCHANGED$'` | Запрос метаданных scikit-learn при включённой маршрутизации. True запрашивает параметр, строка задаёт псевдоним. |

### Результат

`StateSelector` — Оценщик с обновлёнными запросами.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel", "amount"]]
y = events["fraud"]
fs = ms.StateSelector(
    entity="client", time="at", events="channel", values="amount",
    windows=[5, 10], budget=20, top_k=3, device="cpu",
)
from sklearn import config_context
with config_context(enable_metadata_routing=True):
    fs.set_fit_request(baseline=True, as_of=True)
    print(fs.get_metadata_routing())
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[StateSelector](#StateSelector) · [discover_states](#discover_states)

<a id="StateSelector.set_params"></a>

## StateSelector.set_params

[К оглавлению](#contents)

**Изменение параметров**

После изменения настроек повторите обучение.

```python
StateSelector.set_params(**params)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `**params` | `keyword arguments` | `—` | Имена и новые значения параметров конструктора. Изменения учитываются при следующем обучении. |

### Результат

`StateSelector` — Тот же оценщик с новыми настройками.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel", "amount"]]
y = events["fraud"]
fs = ms.StateSelector(
    entity="client", time="at", events="channel", values="amount",
    windows=[5, 10], budget=20, top_k=3, device="cpu",
)
fs.set_params(top_k=2).fit(X, y)
print(fs.get_feature_names_out())
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[StateSelector](#StateSelector) · [discover_states](#discover_states)

<a id="StateSelector.get_feature_names_out"></a>

## StateSelector.get_feature_names_out

[К оглавлению](#contents)

**Имена полученных признаков**

Имена вычисляемых признаков в порядке выходной матрицы. Одному исходному столбцу могут соответствовать несколько имён.

```python
StateSelector.get_feature_names_out(input_features=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `input_features` | `array-like \| None` | `None` | Если переданы имена исходных колонок, они должны совпасть с именами и порядком входа при обучении. |

### Результат

`ndarray` — Имена столбцов результата `transform`.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel", "amount"]]
y = events["fraud"]
fs = ms.StateSelector(
    entity="client", time="at", events="channel", values="amount",
    windows=[5, 10], budget=20, top_k=3, device="cpu",
)
fs.fit(X, y)
print(fs.get_feature_names_out())
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[StateSelector](#StateSelector) · [discover_states](#discover_states)

<a id="StateSelector.get_metadata_routing"></a>

## StateSelector.get_metadata_routing

[К оглавлению](#contents)

**Правила передачи контекста**

Описывает, какие дополнительные параметры запрашивает оценщик у конвейера scikit-learn.

```python
StateSelector.get_metadata_routing()
```

### Результат

`MetadataRequest` — Метаданные маршрутизации без самих строк истории.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel", "amount"]]
y = events["fraud"]
fs = ms.StateSelector(
    entity="client", time="at", events="channel", values="amount",
    windows=[5, 10], budget=20, top_k=3, device="cpu",
)
print(fs.get_metadata_routing())
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[StateSelector](#StateSelector) · [discover_states](#discover_states)

<a id="StateSelector.get_params"></a>

## StateSelector.get_params

[К оглавлению](#contents)

**Параметры трансформера**

Возвращает параметры конструктора для клонирования и подбора настроек.

```python
StateSelector.get_params(deep=True)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `deep` | `bool` | `True` | Включить также параметры вложенных оценщиков, если они присутствуют. |

### Результат

`dict` — Словарь параметров без обученного состояния.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel", "amount"]]
y = events["fraud"]
fs = ms.StateSelector(
    entity="client", time="at", events="channel", values="amount",
    windows=[5, 10], budget=20, top_k=3, device="cpu",
)
print(fs.get_params()['windows'])
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[StateSelector](#StateSelector) · [discover_states](#discover_states)

<a id="StateSelector.set_output"></a>

## StateSelector.set_output

[К оглавлению](#contents)

**Формат выхода трансформера**

Унаследованная настройка упаковки выходных данных scikit-learn.

```python
StateSelector.set_output(*, transform=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `transform` | `str \| None` | `None` | `default` сохраняет стандартный вывод, `pandas` запрашивает DataFrame. `None` оставляет прежнюю настройку. Для `polars` нужна поддержка соответствующей версии scikit-learn и установленный Polars. |

### Результат

`StateSelector` — Оценщик с выбранным форматом преобразования.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel", "amount"]]
y = events["fraud"]
fs = ms.StateSelector(
    entity="client", time="at", events="channel", values="amount",
    windows=[5, 10], budget=20, top_k=3, device="cpu",
)
fs.set_output(transform='pandas')
print(fs.fit_transform(X, y).columns)
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[StateSelector](#StateSelector) · [discover_states](#discover_states)

<a id="StateSelector.set_transform_request"></a>

## StateSelector.set_transform_request

[К оглавлению](#contents)

**Запрос предыстории через маршрутизацию**

Настраивает передачу `context` внешним оценщиком. Для вызова `fs.transform(X, context=...)` напрямую маршрутизация не требуется.

```python
StateSelector.set_transform_request(*, context='$UNCHANGED$')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `context` | `bool \| str \| None` | `'$UNCHANGED$'` | Запрос метаданных scikit-learn при включённой маршрутизации. True запрашивает параметр, строка задаёт псевдоним. |

### Результат

`StateSelector` — Объект с обновлёнными запросами метаданных.

### Пример

Используется [таблица из примера](#sequence_data).

```python
X = events[["client", "at", "channel", "amount"]]
y = events["fraud"]
fs = ms.StateSelector(
    entity="client", time="at", events="channel", values="amount",
    windows=[5, 10], budget=20, top_k=3, device="cpu",
)
from sklearn import config_context
with config_context(enable_metadata_routing=True):
    fs.set_transform_request(context=True)
    print(fs.get_metadata_routing())
```

### См. также

[Состояния](../STATES.md) · [Графы](../GRAPHS.md)

[StateSelector](#StateSelector) · [discover_states](#discover_states)

<a id="METHODS"></a>

## METHODS

[К оглавлению](#contents)

**Методы отбора скалярных признаков**

Кортеж строк `mifsift.METHODS` содержит основные имена для `select` и `recommend`. Для одного метода укажите строку, для нескольких — последовательность имён без повторений. Откройте метод для описания шкалы, проверки гипотезы и ограничений. Для массивов и длинных таблиц событий используйте отдельный интерфейс `select_sequences`.

### Информация и взаимодействия

[`mi`](#mi) · Нормированная взаимная информация · классов 2–128

[`stats`](#stats) · Информация и описательная статистика · классов 2

[`entropy`](#entropy) · Энтропия признака · классов 2–128

[`sklearn_mi`](#sklearn_mi) · Взаимная информация scikit-learn · классов 2–128

[`pair_mi`](#pair_mi) · Информация, появляющаяся в паре · классов 2–128

[`unique_mi`](#unique_mi) · Уникальный вклад в совместную информацию · классов 2–128

[`shapley_mi`](#shapley_mi) · Распределение взаимной информации по Шепли · классов 2–128

[`mrmr`](#mrmr) · Релевантность с учётом избыточности · классов 2–128

[`jmi`](#jmi) · Средний дополнительный сигнал · классов 2–128

[`cmim`](#cmim) · Минимальный дополнительный сигнал · классов 2–128

### Распределения и связи

[`chi2`](#chi2) · χ² Пирсона и V Крамера · классов 2–128

[`g_test`](#g_test) · Отношение правдоподобий · классов 2–128

[`hellinger`](#hellinger) · Расстояние Хеллингера · классов 2

[`balanced_js`](#balanced_js) · Дивергенция Йенсена — Шеннона при равных долях классов · классов 2

[`iv`](#iv) · Information Value с поправкой на нулевые частоты · классов 2

[`cvm`](#cvm) · Интегральное различие распределений · классов 2

[`xi`](#xi) · Ранговый коэффициент Чаттерджи · классов 2

[`ks`](#ks) · Двухвыборочное расстояние Колмогорова–Смирнова · классов 2

[`anova`](#anova) · Межклассовые различия средних · классов 2–128

[`pearson`](#pearson) · Пирсон · классов 2

[`spearman`](#spearman) · Спирмен · классов 2

[`kendall`](#kendall) · Кендалл · классов 2

[`partial_pearson`](#partial_pearson) · Частная корреляция Пирсона · классов 2

[`partial_spearman`](#partial_spearman) · Частная ранговая корреляция Спирмена · классов 2

### Метрики прироста

[`oof_bins`](#oof_bins) · Прирост по сглаженным частотам на отложенных частях · классов 2–128

[`roc_auc`](#roc_auc) · Прирост ROC-AUC · классов 2

[`ap`](#ap) · Прирост Average Precision · классов 2

[`pr_auc`](#pr_auc) · Прирост площади под PR-кривой · классов 2

[`precision_at_k`](#precision_at_k) · Точность при бюджете проверок · классов 2

[`recall_at_fpr`](#recall_at_fpr) · Полнота при ограничении ложных тревог · классов 2

### Прямое ранжирование

[`raw_roc_auc`](#raw_roc_auc) · Прямой ROC-AUC · классов 2

[`raw_ap`](#raw_ap) · Average Precision по значению входа · классов 2

[`raw_pr_auc`](#raw_pr_auc) · Площадь под PR-кривой по значению входа · классов 2

### Деревья и бустинг

[`extra_trees`](#extra_trees) · Важность ExtraTrees · классов 2–128

[`tree`](#tree) · Прирост от одного дерева · классов 2–128*

[`boost`](#boost) · Прирост от малого бустинга · классов 2–128*

[`newton`](#newton) · Поправка Ньютона · классов 2

[`permutation`](#permutation) · Перестановочная важность на проверке · классов 2–128*

[`loco`](#loco) · LOCO с переобучением без одного входа · классов 2–128*

[`catboost`](#catboost) · Достройка CatBoost по кандидату · классов 2

[`catboost_batch`](#catboost_batch) · Достройка CatBoost одной пачкой · классов 2

Для tree, boost, permutation и loco при числе классов больше двух доступны logloss и пользовательская метрика на матрице вероятностей.

### Нейронные критерии

[`mine`](#mine) · Нейронная оценка MINE · классов 2–128

[`masked_mine`](#masked_mine) · MINE с обучением на маскированных входах · классов 2–128

[`minerva`](#minerva) · MINERVA с весами входов · классов 2–128

### Пример

Используется [таблица из примера](#data).

```python
print(ms.METHODS)
r = ms.select(df, "fraud", method=["mi", "ks", "pair_mi"])
print(r[["method", "feature", "score", "combined_rank"]])
```

### См. также

[select](#select) · [Config](#Config) · [ranking](#ranking) · [select_sequences](#select_sequences)

<a id="mi"></a>

## mi

[К оглавлению](#contents)

**Нормированная взаимная информация**

Первичная проверка нелинейной связи числа или категории с целью. Удобна для большого списка разнородных входов.

2–128 классов · CPU · таблицы на ускорителе · information

### Как вычисляется score

По умолчанию `(I(X;Y|Z) − E₀I) / H(Y|Z)`. Ожидание при случайной связи учитывает размеры таблицы. После поправки возможны отрицательные значения. `mi_normalization` выбирает знаменатель. В режиме `none` сохраняется размерность в натах.

### Роль условных признаков

Обозначим через Z совместные группы фиксированных признаков либо группы риска. При пустой базе Z имеет один уровень. Смотрите `conditioning`, `strata` и фактическое `n_scored`.

### Что проверяет p-value

Нулевая гипотеза — независимость X и Y внутри Z. Для единственной информативной таблицы 2×2 доступен точный тест Фишера, для плотных таблиц — асимптотика G, иначе моделирование при независимости. Явные перестановки задаёт `n_permutations`.

### Как интерпретировать

`mi` — исходная информация, `nmi` — её доля от энтропии цели без вычитания ожидания при любом выборе шкалы. В режиме `target` балл 0,03 соответствует примерно 3% остаточной энтропии цели в этой дискретизации с учётом выбранной поправки. Из этого не следует прирост AP на 0,03.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="mi", device="cpu",
    config=ms.Config(bins=12, bias_correction=True),
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `conditioning` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `max_strata` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |
| `bias_correction` | Вычитать оценку случайной связи в поддерживающих поправку информационных критериях. При `mi_normalization='none'` поправка по-прежнему действует. Для исходной MI в натах без поправки задайте также `bias_correction=False`. Коррекция p-value на множественные проверки задаётся отдельно. |
| `mi_normalization` | Шкала `score` для `mi`, `stats`, `pair_mi`, `unique_mi` и `shapley_mi`. `target` использует энтропию цели, `feature` — энтропию входа или вектора, `geometric` и `arithmetic` — геометрическое и арифметическое среднее двух энтропий, `min` и `max` — меньшую и большую из них. `none` оставляет результат в натах. |
| `mi_report_all` | Показать в полном отчёте семь столбцов `score_<режим>` для сравнения шкал на одном расчёте. Ранг, решение, тест и интервал по-прежнему относятся к основному критерию. Для `pair_mi` во всех столбцах оценивается один выбранный партнёр. |
| `feature_batch_size` | Положительное число признаков в вычислительном пакете. Уменьшите при нехватке памяти устройства. Не ограничивает общее число оцениваемых колонок. |
| `row_batch_size` | Положительное число строк в пакете вычислительных ядер. Не переводит хранение исходной таблицы в потоковый режим. |

### См. также

[select](#select) · [Как нормировать MI](#normalization) · [report](#report) · [Значимость и интервалы](#inference) · [stats](#stats) · [sklearn_mi](#sklearn_mi) · [pair_mi](#pair_mi) · [unique_mi](#unique_mi) · [shapley_mi](#shapley_mi) · [Config](#Config)

<a id="stats"></a>

## stats

[К оглавлению](#contents)

**Информация и описательная статистика**

Первичный обзор бинарной задачи в одной таблице. Дополняет взаимную информацию коэффициентами связи и прямыми метриками для применимых колонок.

2 класса · CPU · таблицы на ускорителе · information

### Как вычисляется score

Ранг определяется тем же `score`, что в `mi`. Дополнительные поля `pearson`, `spearman`, `kendall`, `eta` и `raw_*` помогают различать форму и направление связи.

### Роль условных признаков

Обозначим через Z совместные группы фиксированных признаков либо группы риска. При пустой базе Z имеет один уровень. Смотрите `conditioning`, `strata` и фактическое `n_scored`.

### Что проверяет p-value

Нулевая гипотеза — независимость X и Y внутри Z. Для единственной информативной таблицы 2×2 доступен точный тест Фишера, для плотных таблиц — асимптотика G, иначе моделирование при независимости. Явные перестановки задаёт `n_permutations`.

### Как интерпретировать

Результаты проверки относятся к основной MI. Для проверки конкретной корреляции или выбора лучшего направления вызовите соответствующий селектор отдельно.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="stats", device="cpu",
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `conditioning` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `max_strata` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |
| `bias_correction` | Вычитать оценку случайной связи в поддерживающих поправку информационных критериях. При `mi_normalization='none'` поправка по-прежнему действует. Для исходной MI в натах без поправки задайте также `bias_correction=False`. Коррекция p-value на множественные проверки задаётся отдельно. |
| `mi_normalization` | Шкала `score` для `mi`, `stats`, `pair_mi`, `unique_mi` и `shapley_mi`. `target` использует энтропию цели, `feature` — энтропию входа или вектора, `geometric` и `arithmetic` — геометрическое и арифметическое среднее двух энтропий, `min` и `max` — меньшую и большую из них. `none` оставляет результат в натах. |
| `mi_report_all` | Показать в полном отчёте семь столбцов `score_<режим>` для сравнения шкал на одном расчёте. Ранг, решение, тест и интервал по-прежнему относятся к основному критерию. Для `pair_mi` во всех столбцах оценивается один выбранный партнёр. |

### См. также

[select](#select) · [Как нормировать MI](#normalization) · [report](#report) · [Значимость и интервалы](#inference) · [mi](#mi) · [pearson](#pearson) · [raw_ap](#raw_ap) · [Config](#Config)

<a id="entropy"></a>

## entropy

[К оглавлению](#contents)

**Энтропия признака**

Диагностика разнообразия и констант после дискретизации.

2–128 классов · CPU · таблицы на ускорителе · диагностика

### Как вычисляется score

`H(X|Z)` в натах. Высокое разнообразие встречается и у случайного шума. При одном состоянии энтропия равна нулю.

### Роль условных признаков

Обозначим через Z совместные группы фиксированных признаков либо группы риска. При пустой базе Z имеет один уровень. Смотрите `conditioning`, `strata` и фактическое `n_scored`.

### Что проверяет p-value

Равновероятность наблюдаемых уровней X внутри групп. Применяется G-тест равномерности либо параметрический бутстреп. Это проверка распределения входа.

### Как интерпретировать

По этому критерию признаки автоматически не добавляются. При `selected_only=True` диагностические строки исчезнут.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="entropy", device="cpu",
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `conditioning` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `max_strata` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [mi](#mi) · [stats](#stats) · [Config](#Config)

<a id="sklearn_mi"></a>

## sklearn_mi

[К оглавлению](#contents)

**Взаимная информация scikit-learn**

Оценка связи непрерывного признака без жёстких границ квантилей.

2–128 классов · CPU · information

### Как вычисляется score

Оценка MI через ближайших соседей для чисел и таблицы частот для категорий, нормированная на энтропию цели. Внутри страт вклады учитываются с весом по числу наблюдений.

### Роль условных признаков

Обозначим через Z совместные группы фиксированных признаков либо группы риска. При пустой базе Z имеет один уровень. Смотрите `conditioning`, `strata` и фактическое `n_scored`.

### Что проверяет p-value

Независимость внутри групп проверяется перестановками меток. Для чисел интервал оценивается по подвыборкам без возвращения.

### Как интерпретировать

Редкие классы и малые группы ухудшают оценку по соседям. Проверьте `mi_fallback_strata`. Метод использует другой оцениватель, чем `mi`. Не считайте их голоса независимыми.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="sklearn_mi", device="cpu",
    config=ms.Config(classic_max_rows=8000),
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `classic_max_rows` | Не менее двух строк и хотя бы по одной на класс либо `None` без ограничения. Только `sklearn_mi` и `extra_trees` получают стратифицированную подвыборку после построения условия. В `quick_select` отдельный аргумент ограничивает их по умолчанию. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `conditioning` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `max_strata` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |
| `threads` | Положительный лимит потоков для вычислителей, принимающих эту настройку. Не задаёт количество устройств. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [mi](#mi) · [anova](#anova) · [extra_trees](#extra_trees) · [Config](#Config)

<a id="pair_mi"></a>

## pair_mi

[К оглавлению](#contents)

**Информация, появляющаяся в паре**

Поиск взаимодействий наподобие XOR, у которых по отдельности оба входа могут быть бесполезны.

2–128 классов · CPU · interaction

### Как вычисляется score

Для X и W берётся `I((X,W);Y|Z) − I(X;Y|Z) − I(W;Y|Z)`. При включённой поправке вычитается положительная часть ожидаемого случайного вклада. Результат ограничивается снизу нулём и делится на выбранный знаменатель. По умолчанию это `H(Y|Z)`. В режиме `feature` используется совместная энтропия пары `H((X,W)|Z)`.

### Роль условных признаков

Обозначим через Z совместные группы фиксированных признаков либо группы риска. При пустой базе Z имеет один уровень. Смотрите `conditioning`, `strata` и фактическое `n_scored`.

### Что проверяет p-value

Для каждой пары проверяется вклад обоих входов при известном другом. Берётся максимум двух p-value, затем поправка Бонферрони за выбор партнёра и обычная коррекция по кандидатам. Бутстреп-интервал тоже учитывает поиск партнёра. При нехватке повторов интервал может покрывать весь допустимый диапазон.

### Как интерпретировать

Вычислительная цена растёт как p(p−1)/2. `top_k` может оставить только один конец пары. Проверьте `pair_partner` и сравните оба входа вместе на отдельном отрезке. При `mi_report_all=True` дополнительные оценки относятся к тому же партнёру. Повторите вызов с другой основной нормировкой, если хотите заново выбрать лучшую пару.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="pair_mi", device="cpu",
    top_k=2, config=ms.Config(bins=6, pair_max_pairs=64),
)
print(table[['feature', 'score', 'pair_partner', 'pair_gain']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `conditioning` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `max_strata` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |
| `bias_correction` | Вычитать оценку случайной связи в поддерживающих поправку информационных критериях. При `mi_normalization='none'` поправка по-прежнему действует. Для исходной MI в натах без поправки задайте также `bias_correction=False`. Коррекция p-value на множественные проверки задаётся отдельно. |
| `mi_normalization` | Шкала `score` для `mi`, `stats`, `pair_mi`, `unique_mi` и `shapley_mi`. `target` использует энтропию цели, `feature` — энтропию входа или вектора, `geometric` и `arithmetic` — геометрическое и арифметическое среднее двух энтропий, `min` и `max` — меньшую и большую из них. `none` оставляет результат в натах. |
| `mi_report_all` | Показать в полном отчёте семь столбцов `score_<режим>` для сравнения шкал на одном расчёте. Ранг, решение, тест и интервал по-прежнему относятся к основному критерию. Для `pair_mi` во всех столбцах оценивается один выбранный партнёр. |
| `pair_max_pairs` | Положительный предел числа проверяемых неупорядоченных пар в `pair_mi`. Для p колонок потребуется p(p−1)/2. При превышении сократите список или явно увеличьте предел. |
| `pair_memory_mb` | Положительный бюджет памяти в мегабайтах для расчёта `pair_mi`. Он относится к этому алгоритму, а не ко всей памяти процесса. |

### См. также

[select](#select) · [Как нормировать MI](#normalization) · [report](#report) · [Значимость и интервалы](#inference) · [mi](#mi) · [jmi](#jmi) · [mrmr](#mrmr) · [unique_mi](#unique_mi) · [shapley_mi](#shapley_mi) · [Config](#Config)

<a id="mrmr"></a>

## mrmr

[К оглавлению](#contents)

**Релевантность с учётом избыточности**

Последовательный выбор компактного набора с ограничением повторяющегося сигнала.

2–128 классов · CPU · таблицы на ускорителе · sequential

### Как вычисляется score

При `normalized` релевантность `(I(X;Y) − E₀I) / H(Y)` ограничивается диапазоном [0, 1] и умножается на `1 − meanₛ I(X;S) / H(X)`. Вариант `mid` использует `(I(X;Y) − meanₛ I(X;S)) / H(Y)`. Детерминированное повторение одной опоры отсеивается.

### Роль условных признаков

Сначала опорные признаки S берутся из `conditional`, затем к ним по одному присоединяются победители. При пустой опоре стартовая оценка основана на связи с целью. Эта попарная конструкция не равна условию по всему совместному вектору.

### Что проверяет p-value

Проверка фиксирует опоры текущего шага. При сведении к MI или CMI действует соответствующий тест независимости, иначе применяется бутстреп критерия. Интервал не покрывает неопределённость всего адаптивного пути.

### Как интерпретировать

Сравните `mid_nats` и `mean_cmi`. Их разность `omitted_term` соответствует средней информации X и S при фиксированном Y. Большая разность указывает, что вычитание избыточности заметно меняет критерий.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="mrmr", device="cpu",
    top_k=2, config=ms.Config(mrmr_trace=True),
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `bias_correction` | Вычитать оценку случайной связи в поддерживающих поправку информационных критериях. При `mi_normalization='none'` поправка по-прежнему действует. Для исходной MI в натах без поправки задайте также `bias_correction=False`. Коррекция p-value на множественные проверки задаётся отдельно. |
| `mrmr_variant` | `normalized` умножает релевантность на остаток после нормированной избыточности. `mid` использует разность релевантности и средней взаимной информации с уже принятыми признаками. |
| `mrmr_trace` | Сохранять дополнительные сведения о составляющих критерия mRMR. Используйте при разборе причин отклонения и приближений. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [jmi](#jmi) · [cmim](#cmim) · [pair_mi](#pair_mi) · [Config](#Config)

<a id="jmi"></a>

## jmi

[К оглавлению](#contents)

**Средний дополнительный сигнал**

Последовательный критерий для кандидатов, полезных рядом с разными опорами.

2–128 классов · CPU · таблицы на ускорителе · sequential

### Как вычисляется score

Среднее `I(X;Y|S)` по отдельным опорам S, делённое на `H(Y)`. При фиксированной опоре это даёт тот же порядок, что и сравнение средней совместной информации пары с Y.

### Роль условных признаков

Сначала опорные признаки S берутся из `conditional`, затем к ним по одному присоединяются победители. При пустой опоре стартовая оценка основана на связи с целью. Эта попарная конструкция не равна условию по всему совместному вектору.

### Что проверяет p-value

Проверка фиксирует опоры текущего шага. При сведении к MI или CMI действует соответствующий тест независимости, иначе применяется бутстреп критерия. Интервал не покрывает неопределённость всего адаптивного пути.

### Как интерпретировать

Сильное перекрытие с одной опорой может скрыться в среднем. Если нужна защита от этого случая, сравните с `cmim`.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="jmi", device="cpu",
    top_k=2,
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `feature_batch_size` | Положительное число признаков в вычислительном пакете. Уменьшите при нехватке памяти устройства. Не ограничивает общее число оцениваемых колонок. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [mrmr](#mrmr) · [cmim](#cmim) · [mi](#mi) · [Config](#Config)

<a id="cmim"></a>

## cmim

[К оглавлению](#contents)

**Минимальный дополнительный сигнал**

Консервативный последовательный критерий для защиты от дублирования сигнала хотя бы одного имеющегося входа.

2–128 классов · CPU · таблицы на ускорителе · sequential

### Как вычисляется score

Минимум `I(X;Y|S)` по отдельным опорам S, делённый на `H(Y)`. Высокий ранг получают кандидаты, сохраняющие сигнал при каждой проверке.

### Роль условных признаков

Сначала опорные признаки S берутся из `conditional`, затем к ним по одному присоединяются победители. При пустой опоре стартовая оценка основана на связи с целью. Эта попарная конструкция не равна условию по всему совместному вектору.

### Что проверяет p-value

Проверка фиксирует опоры текущего шага. При сведении к MI или CMI действует соответствующий тест независимости, иначе применяется бутстреп критерия. Интервал не покрывает неопределённость всего адаптивного пути.

### Как интерпретировать

Одна слабая оценка на редкой опоре может снизить балл целиком. Сопоставьте с `jmi` и проверкой набора на будущих строках.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="cmim", device="cpu",
    top_k=2,
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `feature_batch_size` | Положительное число признаков в вычислительном пакете. Уменьшите при нехватке памяти устройства. Не ограничивает общее число оцениваемых колонок. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [mrmr](#mrmr) · [jmi](#jmi) · [mi](#mi) · [Config](#Config)

<a id="unique_mi"></a>

## unique_mi

[К оглавлению](#contents)

**Уникальный вклад в совместную информацию**

Оценка потери информации о цели, если удалить один кандидат, оставив все остальные известными. Подходит для проверки необходимости каждого входа в коротком фиксированном списке.

2–128 классов · CPU · interaction

### Как вычисляется score

Для всего набора X и j-го входа берётся `unique_mi = I(Xⱼ;Y|Z,X₋ⱼ) = joint_mi − without_mi`. Поправка за случайную связь оценивается при фиксированных (Z, X₋ⱼ). Разность `unique_mi − null_mi` в натах записывается в `criterion_nats` и делится на `mi_denominator` для получения `score`.

### Роль условных признаков

Z — группы по `conditional` или по риску. Внутри них учитывается совместное состояние всех остальных кандидатов. Для шкалы `feature` знаменатель равен `H(Xⱼ|Z)`. Для шкалы `target` это `H(Y|Z)`. Поэтому все кандидаты оцениваются относительно общей базы до добавления остальных.

### Что проверяет p-value

Нулевая гипотеза — условная независимость Xⱼ и Y при заданных (Z, X₋ⱼ). Используется G-тест или моделирование при фиксированных полях разреженных таблиц. Для интервала строки повторно выбираются внутри (Z, Y), числовая поправка фиксируется, энтропия кандидата пересчитывается.

### Как интерпретировать

У двух эквивалентных входов оба уникальных вклада равны нулю и оба получают `redundant=True`. Достаточно взаимно однозначной замены кодов внутри каждой группы Z. При удалении обоих сигнал может исчезнуть. Взаимодействие XOR делает каждый из двух входов необходимым. Сумма уникальных вкладов не обязана равняться совместной MI. Проверьте `singleton_fraction` и состав кандидатов.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="unique_mi", device="cpu",
    config=ms.Config(bins=2, mi_report_all=True),
)
print(table[['feature', 'score', 'unique_mi', 'without_mi', 'joint_mi']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `conditioning` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `max_strata` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |
| `bias_correction` | Вычитать оценку случайной связи в поддерживающих поправку информационных критериях. При `mi_normalization='none'` поправка по-прежнему действует. Для исходной MI в натах без поправки задайте также `bias_correction=False`. Коррекция p-value на множественные проверки задаётся отдельно. |
| `mi_normalization` | Шкала `score` для `mi`, `stats`, `pair_mi`, `unique_mi` и `shapley_mi`. `target` использует энтропию цели, `feature` — энтропию входа или вектора, `geometric` и `arithmetic` — геометрическое и арифметическое среднее двух энтропий, `min` и `max` — меньшую и большую из них. `none` оставляет результат в натах. |
| `mi_report_all` | Показать в полном отчёте семь столбцов `score_<режим>` для сравнения шкал на одном расчёте. Ранг, решение, тест и интервал по-прежнему относятся к основному критерию. Для `pair_mi` во всех столбцах оценивается один выбранный партнёр. |
| `joint_max_states` | Положительное целое ограничение на число наблюдаемых совместных состояний (Z, X) для `unique_mi` и `shapley_mi`. При превышении сократите список входов, уменьшите `bins` или объедините редкие категории. Повышение лимита разрешает более дорогую оценку и не устраняет разреженность. |

### См. также

[Многомерная взаимная информация](../MULTIVARIATE_MI.md)

[select](#select) · [Как нормировать MI](#normalization) · [report](#report) · [Значимость и интервалы](#inference) · [Информация набора и вклад каждого входа](#vector_mi) · [shapley_mi](#shapley_mi) · [pair_mi](#pair_mi) · [mi](#mi) · [Config](#Config)

<a id="shapley_mi"></a>

## shapley_mi

[К оглавлению](#contents)

**Распределение взаимной информации по Шепли**

Как распределить совместный сигнал между входами, если результат добавления каждого зависит от уже известного поднабора. Подходит для небольшой пачки взаимозаменяемых или взаимодействующих признаков.

2–128 классов · CPU · interaction

### Как вычисляется score

Для каждого поднабора A оценивается `V(A) = I(X_A;Y|Z)`. Вклад Xⱼ — среднее приращение `V(A ∪ {j}) − V(A)`, где A предшествует j в равновероятном порядке добавления. Поле `shapley_mi` содержит исходный вклад. При включённой поправке для каждой коалиции отдельно вычитается ожидаемая случайная MI внутри Z. Исправленный вклад в натах находится в `criterion_nats`.

### Роль условных признаков

Условные признаки образуют фиксированную базу Z и не участвуют в распределении. Для каждого кандидата `score` использует энтропии `H(Xⱼ|Z)` и `H(Y|Z)`, а `joint_score` — `H(X|Z)` и `H(Y|Z)`. Сумма вкладов в натах равна скорректированной совместной MI. Аддитивность нормированных оценок гарантирована в режимах `target` и `none`.

### Что проверяет p-value

При нулевом исходном вкладе Шепли кандидат не даёт информации ни первым, ни последним среди кандидатов. Эти два необходимых условия проверяются по отдельности G-тестом или при фиксированных полях. Итоговый p-value равен меньшему p-value, умноженному на два и ограниченному единицей. Для одного кандидата достаточно одного теста. Проверка может пропустить эффект, проявляющийся лишь на промежуточных коалициях. Интервал строится бутстрепом внутри (Z, Y) при фиксированных поправке и порядках с пересчётом энтропии входа.

### Как интерпретировать

До `shapley_exact_max` включительно используются все подмножества. Выше порога усредняются `shapley_permutations` порядков. `shapley_se` измеряет ошибку этой аппроксимации в натах. У точного расчёта она нулевая даже при статистической неопределённости. Дубли с взаимно однозначной перекодировкой внутри каждой группы Z делят приращение поровну даже при одном порядке. Для отбора остаётся первый представитель.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="shapley_mi", device="cpu",
    config=ms.Config(bins=2, mi_normalization='none'),
)
print(table[['feature', 'score', 'shapley_mi', 'shapley_se', 'joint_score']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `conditioning` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `max_strata` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |
| `bias_correction` | Вычитать оценку случайной связи в поддерживающих поправку информационных критериях. При `mi_normalization='none'` поправка по-прежнему действует. Для исходной MI в натах без поправки задайте также `bias_correction=False`. Коррекция p-value на множественные проверки задаётся отдельно. |
| `mi_normalization` | Шкала `score` для `mi`, `stats`, `pair_mi`, `unique_mi` и `shapley_mi`. `target` использует энтропию цели, `feature` — энтропию входа или вектора, `geometric` и `arithmetic` — геометрическое и арифметическое среднее двух энтропий, `min` и `max` — меньшую и большую из них. `none` оставляет результат в натах. |
| `mi_report_all` | Показать в полном отчёте семь столбцов `score_<режим>` для сравнения шкал на одном расчёте. Ранг, решение, тест и интервал по-прежнему относятся к основному критерию. Для `pair_mi` во всех столбцах оценивается один выбранный партнёр. |
| `joint_max_states` | Положительное целое ограничение на число наблюдаемых совместных состояний (Z, X) для `unique_mi` и `shapley_mi`. При превышении сократите список входов, уменьшите `bins` или объедините редкие категории. Повышение лимита разрешает более дорогую оценку и не устраняет разреженность. |
| `shapley_exact_max` | Максимальное число кандидатов для точной оценки Шепли по всем подмножествам, от 0 до 12 включительно. При большем числе используется выборка порядков. Ноль всегда включает приближение. Условные колонки фиксированы и не участвуют в распределении вклада. |
| `shapley_permutations` | Положительное целое число порядков добавления кандидатов при приближённой оценке Шепли. Увеличение обычно снижает разброс приближения и повышает стоимость расчёта. Это отдельный параметр от `n_permutations` для проверки гипотез и `n_bootstrap` для моделирования. |

### См. также

[Многомерная взаимная информация](../MULTIVARIATE_MI.md)

[select](#select) · [Как нормировать MI](#normalization) · [report](#report) · [Значимость и интервалы](#inference) · [Информация набора и вклад каждого входа](#vector_mi) · [unique_mi](#unique_mi) · [pair_mi](#pair_mi) · [mrmr](#mrmr) · [Config](#Config)

<a id="pearson"></a>

## pearson

[К оглавлению](#contents)

**Пирсон**

Разница средних, выраженная на общей шкале. Выбросы могут заметно сдвигать оценку.

2 класса · CPU · таблицы на ускорителе · correlation

### Как вычисляется score

Модуль линейной корреляции числа с бинарной меткой после центрирования внутри групп. Для номинальных входов вместо произвольного порядка уровней используется корреляционное отношение η.

### Роль условных признаков

Обозначим через Z совместные группы фиксированных признаков либо группы риска. При пустой базе Z имеет один уровень. Смотрите `conditioning`, `strata` и фактическое `n_scored`.

### Что проверяет p-value

Двусторонний тест коэффициента. Для условных и малых ранговых выборок доступно моделирование при независимости. Для категории применяется проверка таблицы сопряжённости.

### Как интерпретировать

Знак для чисел сохранён в поле `pearson`. Пропуски в числах заменяются медианой. Направление связи с уровнем категории из η определить нельзя.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="pearson", device="cpu",
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `conditioning` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `max_strata` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [stats](#stats) · [anova](#anova) · [chi2](#chi2) · [Config](#Config)

<a id="spearman"></a>

## spearman

[К оглавлению](#contents)

**Спирмен**

Монотонная связь, в том числе при длинном хвосте. Нулевой коэффициент возможен для U-образного сигнала.

2 класса · CPU · таблицы на ускорителе · correlation

### Как вычисляется score

Модуль корреляции глобальных средних рангов X с меткой, центрированных внутри групп. Для номинальных входов вместо произвольного порядка уровней используется корреляционное отношение η.

### Роль условных признаков

Обозначим через Z совместные группы фиксированных признаков либо группы риска. При пустой базе Z имеет один уровень. Смотрите `conditioning`, `strata` и фактическое `n_scored`.

### Что проверяет p-value

Двусторонний тест коэффициента. Для условных и малых ранговых выборок доступно моделирование при независимости. Для категории применяется проверка таблицы сопряжённости.

### Как интерпретировать

Знак для чисел сохранён в поле `spearman`. Пропуски в числах заменяются медианой. Направление связи с уровнем категории из η определить нельзя.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="spearman", device="cpu",
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `conditioning` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `max_strata` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [stats](#stats) · [anova](#anova) · [chi2](#chi2) · [Config](#Config)

<a id="kendall"></a>

## kendall

[К оглавлению](#contents)

**Кендалл**

Согласованность пар с учётом совпадений. При разных направлениях внутри групп среднее может оказаться близко к нулю.

2 класса · CPU · таблицы на ускорителе · correlation

### Как вычисляется score

Модуль τ-b. При наличии условия коэффициенты информативных групп взвешены числом пар внутри них. Для номинальных входов вместо произвольного порядка уровней используется корреляционное отношение η.

### Роль условных признаков

Обозначим через Z совместные группы фиксированных признаков либо группы риска. При пустой базе Z имеет один уровень. Смотрите `conditioning`, `strata` и фактическое `n_scored`.

### Что проверяет p-value

Двусторонний тест коэффициента. Для условных и малых ранговых выборок доступно моделирование при независимости. Для категории применяется проверка таблицы сопряжённости.

### Как интерпретировать

Знак для чисел сохранён в поле `kendall`. Пропуски в числах заменяются медианой. Направление связи с уровнем категории из η определить нельзя.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="kendall", device="cpu",
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `conditioning` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `max_strata` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [stats](#stats) · [anova](#anova) · [chi2](#chi2) · [Config](#Config)

<a id="chi2"></a>

## chi2

[К оглавлению](#contents)

**χ² Пирсона и V Крамера**

Связь категорий с классом без искусственного упорядочивания. Числа предварительно группируются.

2–128 классов · CPU · таблицы на ускорителе · association

### Как вычисляется score

Рейтинг по V Крамера с локальной поправкой Бергсмы. Для нескольких страт берётся корень из взвешенного среднего квадратов. Исходная статистика Пирсона остаётся в `chi2`.

### Роль условных признаков

Обозначим через Z совместные группы фиксированных признаков либо группы риска. При пустой базе Z имеет один уровень. Смотрите `conditioning`, `strata` и фактическое `n_scored`.

### Что проверяет p-value

Нулевая гипотеза — независимость в стратах. Используется тест Фишера для одной информативной таблицы 2×2, χ²-аппроксимация для плотных таблиц Пирсона и G либо моделирование при фиксированных полях.

### Как интерпретировать

Смотрите `sparse_table`. В разреженных таблицах размер эффекта и p-value требуют разной интерпретации. Псевдонимы метода — `cramers_v` и `chi_square`.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="chi2", device="cpu",
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `conditioning` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `max_strata` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [g_test](#g_test) · [hellinger](#hellinger) · [mi](#mi) · [Config](#Config)

<a id="g_test"></a>

## g_test

[К оглавлению](#contents)

**Отношение правдоподобий**

Независимость в дискретных таблицах через логарифм отношения правдоподобий.

2–128 классов · CPU · таблицы на ускорителе · information

### Как вычисляется score

`G / (2 n H(Y|Z))` соответствует нормированной эмпирической MI без вычитания случайного вклада. Статистика G находится в `g_statistic`.

### Роль условных признаков

Обозначим через Z совместные группы фиксированных признаков либо группы риска. При пустой базе Z имеет один уровень. Смотрите `conditioning`, `strata` и фактическое `n_scored`.

### Что проверяет p-value

Нулевая гипотеза — независимость в стратах. Используется тест Фишера для одной информативной таблицы 2×2, χ²-аппроксимация для плотных таблиц Пирсона и G либо моделирование при фиксированных полях.

### Как интерпретировать

Для сравнения колонок с разной мощностью словаря полезно сопоставить результат со скорректированной `mi`.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="g_test", device="cpu",
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `conditioning` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `max_strata` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [chi2](#chi2) · [mi](#mi) · [Config](#Config)

<a id="hellinger"></a>

## hellinger

[К оглавлению](#contents)

**Расстояние Хеллингера**

Различия распределений входа в двух классах. Полезно, если доли классов сильно различаются.

2 класса · CPU · таблицы на ускорителе · association

### Как вычисляется score

В каждой страте вычисляется `H² = ½ Σᵢ(√pᵢ − √qᵢ)²` для распределений по состояниям X в двух классах. Итог — корень из взвешенного среднего H², в пределах [0, 1].

### Роль условных признаков

Обозначим через Z совместные группы фиксированных признаков либо группы риска. При пустой базе Z имеет один уровень. Смотрите `conditioning`, `strata` и фактическое `n_scored`.

### Что проверяет p-value

Нулевая гипотеза — независимость в стратах. Используется тест Фишера для одной информативной таблицы 2×2, χ²-аппроксимация для плотных таблиц Пирсона и G либо моделирование при фиксированных полях.

### Как интерпретировать

Раздельная нормировка классов не компенсирует малое число положительных событий. Проверьте интервалы и чувствительность к числу интервалов.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="hellinger", device="cpu",
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `conditioning` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `max_strata` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [chi2](#chi2) · [ks](#ks) · [raw_ap](#raw_ap) · [Config](#Config)

<a id="iv"></a>

## iv

[К оглавлению](#contents)

**Information Value с поправкой на нулевые частоты**

Измеряет различия долей классов в корзинах числового или категориального признака.

2 класса · CPU · таблицы на ускорителе · association

### Как вычисляется score

Добавляем ½ к частоте каждого класса на каждом наблюдаемом уровне. Нормируем отдельно по классам. Для частот p и q вычисляем Σ(p−q) ln(p/q). Это симметричная сумма двух KL в натах без фиксированного верхнего предела.

### Роль условных признаков

Обозначим через Z совместные группы фиксированных признаков либо группы риска. При пустой базе Z имеет один уровень. Смотрите `conditioning`, `strata` и фактическое `n_scored`. Оценки усредняются с весами долей страт. При одном классе вклад равен нулю.

### Что проверяет p-value

Нулевая гипотеза — независимость в стратах. Используется тест Фишера для одной информативной таблицы 2×2, χ²-аппроксимация для плотных таблиц Пирсона и G либо моделирование при фиксированных полях.

### Как интерпретировать

Пустые уровни не участвуют. Результат зависит от дробления на корзины и малого числа событий. Сравнивайте на одной схеме и проверяйте повторяемость на следующих периодах.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="iv", device="cpu",
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `conditioning` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `max_strata` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [balanced_js](#balanced_js) · [chi2](#chi2) · [hellinger](#hellinger) · [Config](#Config)

<a id="balanced_js"></a>

## balanced_js

[К оглавлению](#contents)

**Дивергенция Йенсена — Шеннона при равных долях классов**

Сравнивает частоты состояний признака в двух классах с весами ½ и ½. Помогает увидеть различия при редком событии.

2 класса · CPU · таблицы на ускорителе · association

### Как вычисляется score

Для распределений P и Q по уровням X в двух классах задаём M = (P+Q)/2. Оценка равна половине суммы KL(P‖M) и KL(Q‖M) в битах. От 0 для одинаковых распределений до 1 для непересекающихся. Корень не берётся.

### Роль условных признаков

Обозначим через Z совместные группы фиксированных признаков либо группы риска. При пустой базе Z имеет один уровень. Смотрите `conditioning`, `strata` и фактическое `n_scored`. Вес страты равен её доле во всей выборке. Чистые страты дают нулевой вклад.

### Что проверяет p-value

Нулевая гипотеза — независимость в стратах. Используется тест Фишера для одной информативной таблицы 2×2, χ²-аппроксимация для плотных таблиц Пирсона и G либо моделирование при фиксированных полях.

### Как интерпретировать

Это MI при фиксированной доле ½ внутри каждой смешанной страты. Для другого заданного приора используйте prior_information. Редкий класс по-прежнему может быть оценён неточно.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="balanced_js", device="cpu",
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `conditioning` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `max_strata` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [mi](#mi) · [iv](#iv) · [hellinger](#hellinger) · [prior_information](#prior_information) · [Config](#Config)

<a id="anova"></a>

## anova

[К оглавлению](#contents)

**Межклассовые различия средних**

Быстрый скрининг различий средних в нескольких классах.

2–128 классов · CPU · correlation

### Как вычисляется score

Частная доля объяснённой дисперсии η². Для категории берётся лучший индикатор уровня. F-статистика и степени свободы вынесены в отдельные колонки.

### Роль условных признаков

Обозначим через Z совместные группы фиксированных признаков либо группы риска. При пустой базе Z имеет один уровень. Смотрите `conditioning`, `strata` и фактическое `n_scored`.

### Что проверяет p-value

Для чисел применяется F-тест равенства средних. Для категорий — перестановка с повторным выбором лучшего индикатора. Интервал относится к размеру эффекта.

### Как интерпретировать

Даже существенное изменение дисперсии может почти не менять среднее. Проверьте `ks` или `mi` для распределений с разными хвостами.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="anova", device="cpu",
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `conditioning` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `max_strata` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [pearson](#pearson) · [ks](#ks) · [sklearn_mi](#sklearn_mi) · [Config](#Config)

<a id="ks"></a>

## ks

[К оглавлению](#contents)

**Двухвыборочное расстояние Колмогорова–Смирнова**

Поиск порогового разделения двух классов по числу или упорядоченной категории.

2 класса · CPU · association

### Как вычисляется score

`maxₜ |F₁(t) − F₀(t)|`. Для нескольких групп это взвешенное по размерам среднее расстояний только в стратах с обоими классами. Пропуски образуют состояние перед числовой шкалой.

### Роль условных признаков

Обозначим через Z совместные группы фиксированных признаков либо группы риска. При пустой базе Z имеет один уровень. Смотрите `conditioning`, `strata` и фактическое `n_scored`.

### Что проверяет p-value

В одной информативной группе без совпадений при D = 1 вероятность равна 2 / C(n, n₁). Иначе точный тест доступен при n₀ × n₁ ≤ 25 млн, выше этой границы асимптотика применяется при min(n₀, n₁) ≥ 100. В остальных случаях метки переставляются внутри страт. Интервал строится по одновременным границам Дворецкого–Кифера–Вольфовица.

### Как интерпретировать

Подходит для различий распределения, в том числе немонотонных. При отсутствии смешанных страт сравнение невозможно. Для номинальных колонок используйте `chi2`.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="ks", device="cpu",
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `conditioning` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `max_strata` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [raw_roc_auc](#raw_roc_auc) · [hellinger](#hellinger) · [chi2](#chi2) · [Config](#Config)

<a id="cvm"></a>

## cvm

[К оглавлению](#contents)

**Интегральное различие распределений**

Симметричная адаптация критерия Крамера — фон Мизеса для упорядоченных признаков. Учитывает отличия вдоль всей шкалы.

2 класса · CPU · association

### Как вычисляется score

В каждой точке берутся квадраты разностей эмпирических функций распределения двух классов перед скачком и после него. Их полусумма взвешивается долей строк с этим значением. Переворот порядка сохраняет оценку.

### Роль условных признаков

Обозначим через Z совместные группы фиксированных признаков либо группы риска. При пустой базе Z имеет один уровень. Смотрите `conditioning`, `strata` и фактическое `n_scored`. Веса смешанных страт нормированы до единицы. Пропуски предшествуют всем значениям.

### Что проверяет p-value

При обменности внутри групп выполняются перестановки меток. Интервал использует одновременные границы Дворецкого — Кифера — Вольфовица и может быть широким.

### Как интерпретировать

Значение от 0 до 1. Учитываются полные группы совпадений. При отсутствии естественного порядка используйте balanced_js.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="cvm", device="cpu",
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `conditioning` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `max_strata` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [ks](#ks) · [xi](#xi) · [balanced_js](#balanced_js) · [Config](#Config)

<a id="xi"></a>

## xi

[К оглавлению](#contents)

**Ранговый коэффициент Чаттерджи**

Выявляет немонотонную зависимость бинарного отклика от упорядоченного признака.

2 класса · CPU · association

### Как вычисляется score

После сортировки по X считаем ожидаемое число соседних смен класса D при равномерных перестановках внутри совпадений. Для n объектов с n₁ событиями и n₀ отрицательными ответами ξ = 1 − nD/(2n₁n₀). Совпадения усредняются аналитически.

### Роль условных признаков

Обозначим через Z совместные группы фиксированных признаков либо группы риска. При пустой базе Z имеет один уровень. Смотрите `conditioning`, `strata` и фактическое `n_scored`. Только смешанные страты с весами их долей среди сравнимых строк. Пропуски идут первыми.

### Что проверяет p-value

Перестановки проверяют независимость внутри групп. При независимых наблюдениях в ячейках и фиксированных числах классов граница Макдиармида относится к математическому ожиданию конечновыборочной оценки.

### Как интерпретировать

Оценка может быть отрицательной на конечной выборке. Большие значения указывают на предсказуемость класса по X, в том числе при чередовании нескольких зон риска. Для номинальных категорий порядок не определён.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="xi", device="cpu",
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `conditioning` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `max_strata` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [cvm](#cvm) · [mi](#mi) · [raw_ap](#raw_ap) · [Config](#Config)

<a id="partial_pearson"></a>

## partial_pearson

[К оглавлению](#contents)

**Частная корреляция Пирсона**

Оценить связь числа с бинарной целью после линейной поправки на существующие поля. Числа остаются в исходной шкале.

2 класса · CPU · correlation

### Как вычисляется score

Модуль корреляции остатков X и Y после отдельных регрессий на одну матрицу контролей с константой. Поле `partial_pearson` хранит знак. При пустом `conditional` контролем служит логит внешних скоров, если они переданы. Без контролей получаем обычную корреляцию в выбранной шкале.

### Роль условных признаков

Числовые пропуски заменяются медианой. Номинальные контроли входят через индикаторы ограниченного числа уровней с отдельным уровнем для пропусков. Столбцы без собственного направления исключаются из базиса QR с перестановками. `partial_rank` показывает ранг контролей без константы.

### Что проверяет p-value

При наличии контролей используется двусторонняя t-проверка с `partial_df` степенями свободы. Для точного теста нужна линейная модель X по контролям и метке с независимыми нормальными ошибками одинаковой дисперсии. Интервал строится бутстрепом внутри классов с повторной подгонкой проекций. При пустой базе используется проверка соответствующей обычной корреляции.

### Как интерпретировать

Нулевой результат допускает нелинейные зависимости. У категориального кандидата, при отсутствии остаточной вариации и при нехватке степеней свободы условный коэффициент не определён. Если нужен коэффициент для булева признака, передайте его как числовой индикатор 0/1.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="partial_pearson", device="cpu",
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `threads` | Положительный лимит потоков для вычислителей, принимающих эту настройку. Не задаёт количество устройств. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [partial_spearman](#partial_spearman) · [spearman](#spearman) · [pearson](#pearson) · [Config](#Config)

<a id="partial_spearman"></a>

## partial_spearman

[К оглавлению](#contents)

**Частная ранговая корреляция Спирмена**

Оценить связь числа с бинарной целью после линейной поправки на существующие поля. Перед регрессией числовые поля, в том числе контролируемые, заменяются их средними рангами по всей выборке.

2 класса · CPU · correlation

### Как вычисляется score

Модуль корреляции остатков X и Y после отдельных регрессий на одну матрицу контролей с константой. Поле `partial_spearman` хранит знак. При пустом `conditional` контролем служит логит внешних скоров, если они переданы. Без контролей получаем обычную корреляцию в выбранной шкале.

### Роль условных признаков

Числовые пропуски заменяются медианой. Номинальные контроли входят через индикаторы ограниченного числа уровней с отдельным уровнем для пропусков. Столбцы без собственного направления исключаются из базиса QR с перестановками. `partial_rank` показывает ранг контролей без константы.

### Что проверяет p-value

При наличии контролей нулевой коэффициент проверяется двусторонним центрированным бутстрепом с пересчётом рангов. Интервал строится бутстрепом внутри классов с повторной подгонкой проекций. При пустой базе используется проверка соответствующей обычной корреляции.

### Как интерпретировать

Нулевой результат допускает нелинейные зависимости. У категориального кандидата, при отсутствии остаточной вариации и при нехватке степеней свободы условный коэффициент не определён. Если нужен коэффициент для булева признака, передайте его как числовой индикатор 0/1.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="partial_spearman", device="cpu",
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `threads` | Положительный лимит потоков для вычислителей, принимающих эту настройку. Не задаёт количество устройств. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [partial_pearson](#partial_pearson) · [pearson](#pearson) · [spearman](#spearman) · [Config](#Config)

<a id="roc_auc"></a>

## roc_auc

[К оглавлению](#contents)

**Прирост ROC-AUC**

Изменение общей вероятности верного порядка положительного и отрицательного наблюдения.

2 класса · CPU · таблицы на ускорителе · newton

### Как вычисляется score

Для каждого кандидата обучается поправка `newton`. Итог — среднее разностей `roc_auc − base_roc_auc` на проверочных частях. Смена `metric` не переопределяет этот именованный критерий.

### Роль условных признаков

При пустой базе используется оценка класса на обучающей части. Если заданы условные входы, строится базовая модель. Внешний прогноз задаёт готовую базу. Подробный режим смотрите в `conditioning` и `comparison`.

### Что проверяет p-value

Односторонняя проверка неположительного прироста по парным прогнозам. Для независимых наблюдений при log-loss обычно используется t-аппроксимация, при ROC-AUC доступен метод DeLong. Остальные критерии используют центрированный бутстреп. При наличии групп или повторной проверке одних и тех же строк применяется кластерный бутстреп. Обученные модели фиксированы.

### Как интерпретировать

Для прямой оценки признака без модели выберите `raw_roc_auc`. Сравнение приростов имеет смысл на одинаковых разбиениях.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="roc_auc", device="cpu",
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `l2` | Положительная квадратичная регуляризация оценок листьев и поправок. В oof_bins задаёт число псевдонаблюдений из родительского распределения на каждом уровне. |
| `feature_batch_size` | Положительное число признаков в вычислительном пакете. Уменьшите при нехватке памяти устройства. Не ограничивает общее число оцениваемых колонок. |
| `row_batch_size` | Положительное число строк в пакете вычислительных ядер. Не переводит хранение исходной таблицы в потоковый режим. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [newton](#newton) · [raw_roc_auc](#raw_roc_auc) · [Config](#Config)

<a id="ap"></a>

## ap

[К оглавлению](#contents)

**Прирост Average Precision**

Изменение суммы точностей с весами по приращениям полноты. Допустимы псевдонимы `apr` и `average_precision`.

2 класса · CPU · таблицы на ускорителе · newton

### Как вычисляется score

Для каждого кандидата обучается поправка `newton`. Итог — среднее разностей `ap − base_ap` на проверочных частях. Смена `metric` не переопределяет этот именованный критерий.

### Роль условных признаков

При пустой базе используется оценка класса на обучающей части. Если заданы условные входы, строится базовая модель. Внешний прогноз задаёт готовую базу. Подробный режим смотрите в `conditioning` и `comparison`.

### Что проверяет p-value

Односторонняя проверка неположительного прироста по парным прогнозам. Для независимых наблюдений при log-loss обычно используется t-аппроксимация, при ROC-AUC доступен метод DeLong. Остальные критерии используют центрированный бутстреп. При наличии групп или повторной проверке одних и тех же строк применяется кластерный бутстреп. Обученные модели фиксированы.

### Как интерпретировать

Для прямой оценки признака без модели выберите `raw_ap`. Сравнение приростов имеет смысл на одинаковых разбиениях.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="ap", device="cpu",
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `l2` | Положительная квадратичная регуляризация оценок листьев и поправок. В oof_bins задаёт число псевдонаблюдений из родительского распределения на каждом уровне. |
| `feature_batch_size` | Положительное число признаков в вычислительном пакете. Уменьшите при нехватке памяти устройства. Не ограничивает общее число оцениваемых колонок. |
| `row_batch_size` | Положительное число строк в пакете вычислительных ядер. Не переводит хранение исходной таблицы в потоковый режим. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [newton](#newton) · [raw_ap](#raw_ap) · [Config](#Config)

<a id="pr_auc"></a>

## pr_auc

[К оглавлению](#contents)

**Прирост площади под PR-кривой**

Изменение площади трапеций под кривой точность–полнота. Между порогами используется линейная интерполяция.

2 класса · CPU · таблицы на ускорителе · newton

### Как вычисляется score

Для каждого кандидата обучается поправка `newton`. Итог — среднее разностей `pr_auc − base_pr_auc` на проверочных частях. Смена `metric` не переопределяет этот именованный критерий.

### Роль условных признаков

При пустой базе используется оценка класса на обучающей части. Если заданы условные входы, строится базовая модель. Внешний прогноз задаёт готовую базу. Подробный режим смотрите в `conditioning` и `comparison`.

### Что проверяет p-value

Односторонняя проверка неположительного прироста по парным прогнозам. Для независимых наблюдений при log-loss обычно используется t-аппроксимация, при ROC-AUC доступен метод DeLong. Остальные критерии используют центрированный бутстреп. При наличии групп или повторной проверке одних и тех же строк применяется кластерный бутстреп. Обученные модели фиксированы.

### Как интерпретировать

Для прямой оценки признака без модели выберите `raw_pr_auc`. Сравнение приростов имеет смысл на одинаковых разбиениях.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="pr_auc", device="cpu",
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `l2` | Положительная квадратичная регуляризация оценок листьев и поправок. В oof_bins задаёт число псевдонаблюдений из родительского распределения на каждом уровне. |
| `feature_batch_size` | Положительное число признаков в вычислительном пакете. Уменьшите при нехватке памяти устройства. Не ограничивает общее число оцениваемых колонок. |
| `row_batch_size` | Положительное число строк в пакете вычислительных ядер. Не переводит хранение исходной таблицы в потоковый режим. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [newton](#newton) · [raw_pr_auc](#raw_pr_auc) · [Config](#Config)

<a id="precision_at_k"></a>

## precision_at_k

[К оглавлению](#contents)

**Точность при бюджете проверок**

Изменение доли событий в первых `ceil(alert_fraction × n)` строках. Если граница попадает внутрь группы равных скоров, используется ожидаемая доля положительных в ней.

2 класса · CPU · таблицы на ускорителе · newton

### Как вычисляется score

Для каждого кандидата обучается поправка `newton`. Итог — среднее разностей `precision_at_k − base_precision_at_k` на проверочных частях. Смена `metric` не переопределяет этот именованный критерий.

### Роль условных признаков

При пустой базе используется оценка класса на обучающей части. Если заданы условные входы, строится базовая модель. Внешний прогноз задаёт готовую базу. Подробный режим смотрите в `conditioning` и `comparison`.

### Что проверяет p-value

Односторонняя проверка неположительного прироста по парным прогнозам. Для независимых наблюдений при log-loss обычно используется t-аппроксимация, при ROC-AUC доступен метод DeLong. Остальные критерии используют центрированный бутстреп. При наличии групп или повторной проверке одних и тех же строк применяется кластерный бутстреп. Обученные модели фиксированы.

### Как интерпретировать

Бюджет операций задаётся в `Config`. Параметр `top_k` ограничивает число признаков и не влияет на порог принятия операционного решения.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="precision_at_k", device="cpu",
    config=ms.Config(alert_fraction=0.02),
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `l2` | Положительная квадратичная регуляризация оценок листьев и поправок. В oof_bins задаёт число псевдонаблюдений из родительского распределения на каждом уровне. |
| `feature_batch_size` | Положительное число признаков в вычислительном пакете. Уменьшите при нехватке памяти устройства. Не ограничивает общее число оцениваемых колонок. |
| `row_batch_size` | Положительное число строк в пакете вычислительных ядер. Не переводит хранение исходной таблицы в потоковый режим. |
| `alert_fraction` | Доля наблюдений с самыми высокими оценками риска для `precision_at_k`, больше 0 и не больше 1. Например, `0.005` задаёт бюджет 0,5% строк. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [newton](#newton) · [ap](#ap) · [Config](#Config)

<a id="recall_at_fpr"></a>

## recall_at_fpr

[К оглавлению](#contents)

**Полнота при ограничении ложных тревог**

Изменение полноты при последнем достижимом пороге с FPR не выше `max_fpr`. Малые проверочные выборки дают грубую сетку порогов.

2 класса · CPU · таблицы на ускорителе · newton

### Как вычисляется score

Для каждого кандидата обучается поправка `newton`. Итог — среднее разностей `recall_at_fpr − base_recall_at_fpr` на проверочных частях. Смена `metric` не переопределяет этот именованный критерий.

### Роль условных признаков

При пустой базе используется оценка класса на обучающей части. Если заданы условные входы, строится базовая модель. Внешний прогноз задаёт готовую базу. Подробный режим смотрите в `conditioning` и `comparison`.

### Что проверяет p-value

Односторонняя проверка неположительного прироста по парным прогнозам. Для независимых наблюдений при log-loss обычно используется t-аппроксимация, при ROC-AUC доступен метод DeLong. Остальные критерии используют центрированный бутстреп. При наличии групп или повторной проверке одних и тех же строк применяется кластерный бутстреп. Обученные модели фиксированы.

### Как интерпретировать

Бюджет операций задаётся в `Config`. Параметр `top_k` ограничивает число признаков и не влияет на порог принятия операционного решения.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="recall_at_fpr", device="cpu",
    config=ms.Config(max_fpr=0.02),
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `l2` | Положительная квадратичная регуляризация оценок листьев и поправок. В oof_bins задаёт число псевдонаблюдений из родительского распределения на каждом уровне. |
| `feature_batch_size` | Положительное число признаков в вычислительном пакете. Уменьшите при нехватке памяти устройства. Не ограничивает общее число оцениваемых колонок. |
| `row_batch_size` | Положительное число строк в пакете вычислительных ядер. Не переводит хранение исходной таблицы в потоковый режим. |
| `max_fpr` | Максимальная доля ложноположительных срабатываний для `recall_at_fpr`, больше 0 и не больше 1. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [newton](#newton) · [ap](#ap) · [Config](#Config)

<a id="oof_bins"></a>

## oof_bins

[К оглавлению](#contents)

**Прирост по сглаженным частотам на отложенных частях**

Оценивает пользу признака с помощью частотной модели. Для каждого разбиения заново обучает корзины, словари и базовый риск.

2–128 классов · CPU · таблицы на ускорителе · newton

### Как вычисляется score

Средний проверочный прирост по частям `cv`. Для log-loss это потеря базы минус новая потеря. Для метрик качества — значение после добавления минус исходное. Положительный знак означает улучшение. Вероятности в ячейке X,Z сглаживаются к распределению своей группы Z с силой l2. Сама группа сглаживается к долям классов обучающей части. При неизвестной группе используется общий приор.

### Роль условных признаков

Без базы оценивается прирост к обучающим долям классов. С базой используются совместные корзины или группы по прогнозу риска. Внешний прогноз задаёт корзины риска. Сравнение идёт с базой этих же корзин.

### Что проверяет p-value

Односторонняя проверка неположительного прироста по парным прогнозам. Для независимых наблюдений при log-loss обычно используется t-аппроксимация, при ROC-AUC доступен метод DeLong. Остальные критерии используют центрированный бутстреп. При наличии групп или повторной проверке одних и тех же строк применяется кластерный бутстреп. Обученные модели фиксированы.

### Как интерпретировать

active_fraction показывает долю строк, где новая ячейка встречалась при обучении и различала уровни внутри группы. У редких категорий полезно увеличивать l2. Для нескольких классов доступны logloss и функция. Модельные группы риска требуют двух классов.

### Собственная шкала

Задайте `metric=fn` и передайте дополнительные данные через `metric_data`. Для минимизации установите `greater_is_better=False`. Значение `score` совпадает с направленным выигрышем `delta_custom`. Для этой проверки доступен парный бутстреп.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="oof_bins", device="cpu",
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `conditioning` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `max_strata` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |
| `l2` | Положительная квадратичная регуляризация оценок листьев и поправок. В oof_bins задаёт число псевдонаблюдений из родительского распределения на каждом уровне. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [mi](#mi) · [tree](#tree) · [boost](#boost) · [Пользовательские метрики](#custom_metrics) · [Config](#Config)

<a id="raw_roc_auc"></a>

## raw_roc_auc

[К оглавлению](#contents)

**Прямой ROC-AUC**

Проверка глобального порядка наблюдений по одному входу.

2 класса · CPU · CUDA · direct

### Как вычисляется score

Вероятность того, что случайное событие стоит выше несобытия, плюс половина вероятности равенства. Случайный ориентир равен 0,5. `score` — большее из `score_up` и `score_down`. Равные значения образуют одну группу. Пропуски заменяются медианой.

### Роль условных признаков

Прямой порядок не обучается и не корректируется на базу. Условные колонки защищены от отбора. Для модельного прироста используйте `roc_auc`.

### Что проверяет p-value

Двусторонняя проверка Манна–Уитни учитывает выбор знака. Для малой выборки с совпадениями применяется бутстреп. Интервал учитывает преобразование AUC в лучшую из двух ориентаций.

### Как интерпретировать

Применим к числам, bool и упорядоченным категориям. Для остальных возвращается `unordered_category`. `null_score` учитывает совпадения для выбранного фиксированного знака. Поправка за поиск направления относится к p-value и интервалу.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new,
    method="raw_roc_auc", device="cpu",
)
print(table[['feature', 'score', 'score_up', 'score_down', 'direction']])
```

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [roc_auc](#roc_auc) · [raw_ap](#raw_ap) · [ks](#ks)

<a id="raw_ap"></a>

## raw_ap

[К оглавлению](#contents)

**Average Precision по значению входа**

Проверка качества верхней части списка при редких событиях.

2 класса · CPU · CUDA · direct

### Как вычисляется score

`AP = Σ ΔRecallᵢ × Precisionᵢ`. Для большого числа разных оценок случайный ориентир обычно близок к доле событий. Допустимы также `raw_apr` и `raw_average_precision`. `score` — большее из `score_up` и `score_down`. Равные значения образуют одну группу. Пропуски заменяются медианой.

### Роль условных признаков

Прямой порядок не обучается и не корректируется на базу. Условные колонки защищены от отбора. Для модельного прироста используйте `ap`.

### Что проверяет p-value

При нулевой гипотезе скоры обоих классов берутся из общего распределения. В каждой реплике заново выбирается лучшее направление. Для интервала используются отдельные выборки по классам и поправка за два направления.

### Как интерпретировать

Применим к числам, bool и упорядоченным категориям. Для остальных возвращается `unordered_category`. `null_score` учитывает совпадения для выбранного фиксированного знака. Поправка за поиск направления относится к p-value и интервалу.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new,
    method="raw_ap", device="cpu",
)
print(table[['feature', 'score', 'score_up', 'score_down', 'direction']])
```

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [ap](#ap) · [raw_pr_auc](#raw_pr_auc) · [ks](#ks)

<a id="raw_pr_auc"></a>

## raw_pr_auc

[К оглавлению](#contents)

**Площадь под PR-кривой по значению входа**

Прямая оценка площади кривой точность–полнота по одному признаку.

2 класса · CPU · CUDA · direct

### Как вычисляется score

Площадь трапеций между соседними точками. Начальная точка имеет полноту 0 и точность 1. При редких событиях и совпадениях может заметно отличаться от AP. `score` — большее из `score_up` и `score_down`. Равные значения образуют одну группу. Пропуски заменяются медианой.

### Роль условных признаков

Прямой порядок не обучается и не корректируется на базу. Условные колонки защищены от отбора. Для модельного прироста используйте `pr_auc`.

### Что проверяет p-value

При нулевой гипотезе скоры обоих классов берутся из общего распределения. В каждой реплике заново выбирается лучшее направление. Для интервала используются отдельные выборки по классам и поправка за два направления.

### Как интерпретировать

Применим к числам, bool и упорядоченным категориям. Для остальных возвращается `unordered_category`. `null_score` учитывает совпадения для выбранного фиксированного знака. Поправка за поиск направления относится к p-value и интервалу.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new,
    method="raw_pr_auc", device="cpu",
)
print(table[['feature', 'score', 'score_up', 'score_down', 'direction']])
```

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [pr_auc](#pr_auc) · [raw_ap](#raw_ap) · [ks](#ks)

<a id="extra_trees"></a>

## extra_trees

[К оглавлению](#contents)

**Важность ExtraTrees**

Быстрая совместная оценка нелинейных эффектов среди многих входов.

2–128 классов · CPU · trees

### Как вычисляется score

Среднее уменьшение неоднородности в ансамбле ExtraTreesClassifier. Важность индикаторов уровня суммируется до исходной колонки. Используется 64 дерева, минимум 5 строк в листе и балансировка классов.

### Роль условных признаков

Зафиксированные входы входят в общую матрицу вместе с кандидатами. Часть важности остаётся у них, поэтому сумма по кандидатам может быть меньше единицы.

### Что проверяет p-value

Перестановки меток и стратифицированный бутстреп с повторным обучением леса. Нулевая гипотеза относится к независимости цели от всех входов. Она не доказывает индивидуальную полезность признака.

### Как интерпретировать

Высокая размерность словаря может завышать важность. Коррелирующие признаки могут делить один сигнал. Сравните с потерей качества при перестановке на проверочных данных.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="extra_trees", device="cpu",
    config=ms.Config(classic_max_rows=8000),
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `classic_max_rows` | Не менее двух строк и хотя бы по одной на класс либо `None` без ограничения. Только `sklearn_mi` и `extra_trees` получают стратифицированную подвыборку после построения условия. В `quick_select` отдельный аргумент ограничивает их по умолчанию. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `threads` | Положительный лимит потоков для вычислителей, принимающих эту настройку. Не задаёт количество устройств. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [permutation](#permutation) · [anova](#anova) · [sklearn_mi](#sklearn_mi) · [Config](#Config)

<a id="tree"></a>

## tree

[К оглавлению](#contents)

**Прирост от одного дерева**

Проверка простых порогов и взаимодействий по одному добавляемому кандидату.

2–128 классов · при числе классов > 2 доступны logloss и функция · CPU · trees

### Как вычисляется score

Средний проверочный прирост по частям `cv`. Для log-loss это потеря базы минус новая потеря. Для метрик качества — значение после добавления минус исходное. Положительный знак означает улучшение.

### Роль условных признаков

При пустой базе используется оценка класса на обучающей части. Если заданы условные входы, строится базовая модель. Внешний прогноз задаёт готовую базу. Подробный режим смотрите в `conditioning` и `comparison`.

### Что проверяет p-value

Односторонняя проверка неположительного прироста по парным прогнозам. Для независимых наблюдений при log-loss обычно используется t-аппроксимация, при ROC-AUC доступен метод DeLong. Остальные критерии используют центрированный бутстреп. При наличии групп или повторной проверке одних и тех же строк применяется кластерный бутстреп. Обученные модели фиксированы.

### Как интерпретировать

Одна граница дерева может меняться от разбиения к разбиению. Проверьте `positive_folds`, `fold_std` и устойчивость выбора категории.

### Собственная шкала

Задайте `metric=fn` и передайте дополнительные данные через `metric_data`. Для минимизации установите `greater_is_better=False`. Значение `score` совпадает с направленным выигрышем `delta_custom`. Для этой проверки доступен парный бутстреп.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="tree", device="cpu",
    metric="ap", config=ms.Config(depth=2),
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `depth` | Положительная максимальная глубина деревьев. Ограничивает сложность взаимодействий и стоимость проверки. |
| `min_leaf` | Положительный минимум строк в листе в моделях, использующих этот порог. Большие значения ограничивают разбиения по редким категориям. |
| `cat_encoding` | `native` сохраняет стандартную обработку конкретного метода. `auto` сравнивает кодировки по колонкам на обучающей части. `ordered`, `frequency` и `onehot` фиксируют конкретную схему для совместимых моделей. |
| `cat_overrides` | Словарь индивидуальных настроек вида `{'channel': 'ordered'}`. Значения из того же набора, что и `cat_encoding`. Для нового экземпляра создаётся отдельный пустой словарь. |
| `cat_order` | `time` вычисляет накопительные статистики по предшествующим строкам. `random` использует случайные перестановки внутри обучения. Для временных данных сначала отсортируйте таблицу. |
| `threads` | Положительный лимит потоков для вычислителей, принимающих эту настройку. Не задаёт количество устройств. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [boost](#boost) · [newton](#newton) · [Пользовательские метрики](#custom_metrics) · [Config](#Config)

<a id="boost"></a>

## boost

[К оглавлению](#contents)

**Прирост от малого бустинга**

Сравнение моделей HistGradientBoosting с кандидатом и без него на одинаковых частях.

2–128 классов · при числе классов > 2 доступны logloss и функция · CPU · trees

### Как вычисляется score

Средний проверочный прирост по частям `cv`. Для log-loss это потеря базы минус новая потеря. Для метрик качества — значение после добавления минус исходное. Положительный знак означает улучшение.

### Роль условных признаков

При пустой базе используется оценка класса на обучающей части. Если заданы условные входы, строится базовая модель. Внешний прогноз задаёт готовую базу. Подробный режим смотрите в `conditioning` и `comparison`.

### Что проверяет p-value

Односторонняя проверка неположительного прироста по парным прогнозам. Для независимых наблюдений при log-loss обычно используется t-аппроксимация, при ROC-AUC доступен метод DeLong. Остальные критерии используют центрированный бутстреп. При наличии групп или повторной проверке одних и тех же строк применяется кластерный бутстреп. Обученные модели фиксированы.

### Как интерпретировать

Для каждой колонки требуется самостоятельная проверка. Предварительно сократите список при большом числе входов. Для общей модели со всеми кандидатами используйте `permutation`.

### Собственная шкала

Задайте `metric=fn` и передайте дополнительные данные через `metric_data`. Для минимизации установите `greater_is_better=False`. Значение `score` совпадает с направленным выигрышем `delta_custom`. Для этой проверки доступен парный бутстреп.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="boost", device="cpu",
    metric="ap", config=ms.Config(iterations=16),
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `iterations` | Положительное число деревьев или итераций бустинга для соответствующей модели. При расширении CatBoost задаёт размер новой части. |
| `learning_rate` | Положительный коэффициент шага бустинга. Сравнивайте его при фиксированном бюджете деревьев. |
| `l2` | Положительная квадратичная регуляризация оценок листьев и поправок. В oof_bins задаёт число псевдонаблюдений из родительского распределения на каждом уровне. |
| `depth` | Положительная максимальная глубина деревьев. Ограничивает сложность взаимодействий и стоимость проверки. |
| `min_leaf` | Положительный минимум строк в листе в моделях, использующих этот порог. Большие значения ограничивают разбиения по редким категориям. |
| `cat_encoding` | `native` сохраняет стандартную обработку конкретного метода. `auto` сравнивает кодировки по колонкам на обучающей части. `ordered`, `frequency` и `onehot` фиксируют конкретную схему для совместимых моделей. |
| `cat_overrides` | Словарь индивидуальных настроек вида `{'channel': 'ordered'}`. Значения из того же набора, что и `cat_encoding`. Для нового экземпляра создаётся отдельный пустой словарь. |
| `cat_order` | `time` вычисляет накопительные статистики по предшествующим строкам. `random` использует случайные перестановки внутри обучения. Для временных данных сначала отсортируйте таблицу. |
| `threads` | Положительный лимит потоков для вычислителей, принимающих эту настройку. Не задаёт количество устройств. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [tree](#tree) · [loco](#loco) · [permutation](#permutation) · [catboost](#catboost) · [Пользовательские метрики](#custom_metrics) · [Config](#Config)

<a id="newton"></a>

## newton

[К оглавлению](#contents)

**Поправка Ньютона**

Скрининг добавочного сигнала без переобучения полного бустинга для каждого кандидата.

2 класса · CPU · таблицы на ускорителе · newton

### Как вычисляется score

Один шаг по группам признака с использованием остатков базового прогноза и регуляризованной кривизны. Средний проверочный прирост по частям `cv`. Для log-loss это потеря базы минус новая потеря. Для метрик качества — значение после добавления минус исходное. Положительный знак означает улучшение.

### Роль условных признаков

При пустой базе используется оценка класса на обучающей части. Если заданы условные входы, строится базовая модель. Внешний прогноз задаёт готовую базу. Подробный режим смотрите в `conditioning` и `comparison`.

### Что проверяет p-value

Односторонняя проверка неположительного прироста по парным прогнозам. Для независимых наблюдений при log-loss обычно используется t-аппроксимация, при ROC-AUC доступен метод DeLong. Остальные критерии используют центрированный бутстреп. При наличии групп или повторной проверке одних и тех же строк применяется кластерный бутстреп. Обученные модели фиксированы.

### Как интерпретировать

Малый бюджет проверяет полезность простой поправки. Эффекты сложных взаимодействий могут остаться незамеченными. Для проверки конкретной метрики можно указать её именем метода.

### Собственная шкала

Задайте `metric=fn` и передайте дополнительные данные через `metric_data`. Для минимизации установите `greater_is_better=False`. Значение `score` совпадает с направленным выигрышем `delta_custom`. Для этой проверки доступен парный бутстреп.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="newton", device="cpu",
    metric="ap", cv=3,
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `bins` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `l2` | Положительная квадратичная регуляризация оценок листьев и поправок. В oof_bins задаёт число псевдонаблюдений из родительского распределения на каждом уровне. |
| `feature_batch_size` | Положительное число признаков в вычислительном пакете. Уменьшите при нехватке памяти устройства. Не ограничивает общее число оцениваемых колонок. |
| `row_batch_size` | Положительное число строк в пакете вычислительных ядер. Не переводит хранение исходной таблицы в потоковый режим. |
| `extra_metrics` | Считать дополнительные модельные метрики вместе с основной. Отключите для ускорения, если интересует только основной критерий. Явно запрошенные метрики сохраняются. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [ap](#ap) · [boost](#boost) · [catboost](#catboost) · [Пользовательские метрики](#custom_metrics) · [Config](#Config)

<a id="catboost"></a>

## catboost

[К оглавлению](#contents)

**Достройка CatBoost по кандидату**

Оценка каждого нового входа поверх известного прогноза с помощью небольшой добавки деревьев.

2 класса · CatBoost · CPU / CUDA · catboost

### Как вычисляется score

Средний проверочный прирост по частям `cv`. Для log-loss это потеря базы минус новая потеря. Для метрик качества — значение после добавления минус исходное. Положительный знак означает улучшение. Проверочный логит равен сумме исходного скора и выхода добавочных деревьев.

### Роль условных признаков

В начале обучения задаётся `Pool.baseline`. Доступны фиксированные скоры, сохранённая модель или обучение базы на условных входах в каждой части. Без условий используется базовая частота.

### Что проверяет p-value

Односторонняя проверка неположительного прироста по парным прогнозам. Для независимых наблюдений при log-loss обычно используется t-аппроксимация, при ROC-AUC доступен метод DeLong. Остальные критерии используют центрированный бутстреп. При наличии групп или повторной проверке одних и тех же строк применяется кластерный бутстреп. Обученные модели фиксированы.

### Как интерпретировать

Обновление не меняет переданный объект модели. Изменение калибровки может снижать log-loss само по себе, поэтому проверьте `calibrated_delta_logloss` и `reason`.

### Собственная шкала

Задайте `metric=fn` и передайте дополнительные данные через `metric_data`. Для минимизации установите `greater_is_better=False`. Значение `score` совпадает с направленным выигрышем `delta_custom`. Для этой проверки доступен парный бутстреп.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="catboost", device="cpu",
    metric="ap", config=ms.Config(iterations=12),
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `iterations` | Положительное число деревьев или итераций бустинга для соответствующей модели. При расширении CatBoost задаёт размер новой части. |
| `depth` | Положительная максимальная глубина деревьев. Ограничивает сложность взаимодействий и стоимость проверки. |
| `learning_rate` | Положительный коэффициент шага бустинга. Сравнивайте его при фиксированном бюджете деревьев. |
| `l2` | Положительная квадратичная регуляризация оценок листьев и поправок. В oof_bins задаёт число псевдонаблюдений из родительского распределения на каждом уровне. |
| `threads` | Положительный лимит потоков для вычислителей, принимающих эту настройку. Не задаёт количество устройств. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [catboost_batch](#catboost_batch) · [newton](#newton) · [Условный отбор](#baseline) · [Пользовательские метрики](#custom_metrics) · [Config](#Config)

<a id="catboost_batch"></a>

## catboost_batch

[К оглавлению](#contents)

**Достройка CatBoost одной пачкой**

Быстрая проверка совместной добавки, в том числе взаимодействий между кандидатами.

2 класса · CatBoost · CPU / CUDA · catboost

### Как вычисляется score

Сначала обучается общая добавка деревьев. Затем для каждой колонки измеряется среднее ухудшение проверочной метрики при её перестановке. Положительные значения означают зависимость прогноза от входа.

### Роль условных признаков

Принимает те же три варианта базы, что и `catboost`. Поля `batch_delta_*` показывают пользу всей добавки относительно исходного прогноза.

### Что проверяет p-value

Односторонняя проверка неположительного прироста по парным прогнозам. Для независимых наблюдений при log-loss обычно используется t-аппроксимация, при ROC-AUC доступен метод DeLong. Остальные критерии используют центрированный бутстреп. При наличии групп или повторной проверке одних и тех же строк применяется кластерный бутстреп. Обученные модели фиксированы.

### Как интерпретировать

`batch_no_gain` блокирует индивидуальный отбор при отсутствии общей пользы. Перестановочная важность отличается от выигрыша при добавлении одного входа.

### Собственная шкала

Задайте `metric=fn` и передайте дополнительные данные через `metric_data`. Для минимизации установите `greater_is_better=False`. Значение `score` совпадает с направленным выигрышем `delta_custom`. Для этой проверки доступен парный бутстреп.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="catboost_batch", device="cpu",
    metric="ap", config=ms.Config(iterations=12, repeats=2),
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `iterations` | Положительное число деревьев или итераций бустинга для соответствующей модели. При расширении CatBoost задаёт размер новой части. |
| `depth` | Положительная максимальная глубина деревьев. Ограничивает сложность взаимодействий и стоимость проверки. |
| `learning_rate` | Положительный коэффициент шага бустинга. Сравнивайте его при фиксированном бюджете деревьев. |
| `l2` | Положительная квадратичная регуляризация оценок листьев и поправок. В oof_bins задаёт число псевдонаблюдений из родительского распределения на каждом уровне. |
| `threads` | Положительный лимит потоков для вычислителей, принимающих эту настройку. Не задаёт количество устройств. |
| `repeats` | Положительное число перестановок входа на проверочных данных для оценки важности. Отдельно от числа повторов для доверительных интервалов. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [catboost](#catboost) · [permutation](#permutation) · [Условный отбор](#baseline) · [Пользовательские метрики](#custom_metrics) · [Config](#Config)

<a id="permutation"></a>

## permutation

[К оглавлению](#contents)

**Перестановочная важность на проверке**

Насколько совместный HistGradientBoosting зависит от входа на строках, которых модель не видела при обучении.

2–128 классов · при числе классов > 2 доступны logloss и функция · CPU · trees

### Как вычисляется score

Сравниваются исходный прогноз и прогноз после перестановки значений одного входа на проверочной части. Все столбцы кодировки сдвигаются одной перестановкой. Используется средний ущерб метрике по `repeats` и частям `cv`.

### Роль условных признаков

Модель обучается на всех кандидатах с фиксированной базой. Базовый прогноз без кандидатов нужен для отдельной оценки `batch_delta_*`. Поля `base_*` в сравнении перестановки относятся к нарушенному входу.

### Что проверяет p-value

Односторонняя проверка неположительного прироста по парным прогнозам. Для независимых наблюдений при log-loss обычно используется t-аппроксимация, при ROC-AUC доступен метод DeLong. Остальные критерии используют центрированный бутстреп. При наличии групп или повторной проверке одних и тех же строк применяется кластерный бутстреп. Обученные модели фиксированы.

### Как интерпретировать

При отсутствии выигрыша у всего блока кандидат не проходит. Взаимозаменяемые входы могут маскировать важность друг друга. Перестановка между строками не сохраняет временные и причинные зависимости.

### Собственная шкала

Задайте `metric=fn` и передайте дополнительные данные через `metric_data`. Для минимизации установите `greater_is_better=False`. Значение `score` совпадает с направленным выигрышем `delta_custom`. Для этой проверки доступен парный бутстреп.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="permutation", device="cpu",
    metric="ap", config=ms.Config(repeats=3),
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `iterations` | Положительное число деревьев или итераций бустинга для соответствующей модели. При расширении CatBoost задаёт размер новой части. |
| `learning_rate` | Положительный коэффициент шага бустинга. Сравнивайте его при фиксированном бюджете деревьев. |
| `l2` | Положительная квадратичная регуляризация оценок листьев и поправок. В oof_bins задаёт число псевдонаблюдений из родительского распределения на каждом уровне. |
| `depth` | Положительная максимальная глубина деревьев. Ограничивает сложность взаимодействий и стоимость проверки. |
| `min_leaf` | Положительный минимум строк в листе в моделях, использующих этот порог. Большие значения ограничивают разбиения по редким категориям. |
| `cat_encoding` | `native` сохраняет стандартную обработку конкретного метода. `auto` сравнивает кодировки по колонкам на обучающей части. `ordered`, `frequency` и `onehot` фиксируют конкретную схему для совместимых моделей. |
| `cat_overrides` | Словарь индивидуальных настроек вида `{'channel': 'ordered'}`. Значения из того же набора, что и `cat_encoding`. Для нового экземпляра создаётся отдельный пустой словарь. |
| `cat_order` | `time` вычисляет накопительные статистики по предшествующим строкам. `random` использует случайные перестановки внутри обучения. Для временных данных сначала отсортируйте таблицу. |
| `threads` | Положительный лимит потоков для вычислителей, принимающих эту настройку. Не задаёт количество устройств. |
| `repeats` | Положительное число перестановок входа на проверочных данных для оценки важности. Отдельно от числа повторов для доверительных интервалов. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [loco](#loco) · [extra_trees](#extra_trees) · [boost](#boost) · [catboost_batch](#catboost_batch) · [Пользовательские метрики](#custom_metrics) · [Config](#Config)

<a id="loco"></a>

## loco

[К оглавлению](#contents)

**LOCO с переобучением без одного входа**

Как изменится качество, если убрать один исходный признак, сохранить остальные и заново обучить модель? Leave-one-covariate-out (LOCO) отвечает на этот вопрос на одних и тех же проверочных строках. Подходит для оценки добавочной пользы при большом числе совместных состояний.

2–128 классов · при числе классов > 2 доступны logloss и функция · CPU · trees

### Как вычисляется score

По умолчанию `score = delta_logloss`. Для каждой части `cv` вычисляется разность кросс-энтропий `CE(без входа) − CE(все входы)` в натах на наблюдение. Затем разности усредняются. Для AP и других максимизируемых критериев используется обратный порядок вычитания. Положительное значение соответствует преимуществу полной модели.

### Роль условных признаков

В полном варианте доступны все кандидаты и защищённая база. Из сокращённого исключаются все компоненты кодировки только одной исходной колонки, включая её индикаторы. Если внешнего прогноза нет, базой служат условные входы или частоты классов обучения. При внешнем прогнозе используется его калибровка вместо защищённых колонок. Базовое качество до добавления всех кандидатов находится в `original_*`, качество сокращённой модели — в `base_*`.

### Что проверяет p-value

Односторонняя проверка неположительного прироста по парным прогнозам. Для независимых наблюдений при log-loss обычно используется t-аппроксимация, при ROC-AUC доступен метод DeLong. Остальные критерии используют центрированный бутстреп. При наличии групп или повторной проверке одних и тех же строк применяется кластерный бутстреп. Обученные модели фиксированы. Сравнение проводится между полной и заново обученной сокращённой моделью. Вариация самого процесса обучения в парном интервале не учитывается.

### Как интерпретировать

Если `base_logloss=0.130`, `logloss=0.123` и `original_logloss=0.170`, исключение входа стоит 0,007 ната на наблюдение. Весь набор выигрывает у базы 0,047 ната. Эти два эффекта относятся к разным сравнениям. Δ log-loss оценивает выигрыш данной модели. Приближение к условной MI требует хороших оценок обоих условных распределений. Значение может быть отрицательным.

### Собственная шкала

Задайте `metric=fn` и передайте дополнительные данные через `metric_data`. Для минимизации установите `greater_is_better=False`. Значение `score` совпадает с направленным выигрышем `delta_custom`. Для этой проверки доступен парный бутстреп.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="loco", device="cpu",
    metric="logloss", cv=2, config=ms.Config(loco_model="boost", iterations=12),
)
print(table[['feature', 'score', 'logloss', 'base_logloss', 'batch_delta_logloss']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `loco_model` | Какую модель переобучать при исключении каждого входа в `loco`. По умолчанию `boost` использует HistGradientBoostingClassifier. Для более дешёвой проверки задайте `tree`, чтобы использовать одно дерево решений. Параметр не меняет модель итогового контроля в `recommend`. |
| `iterations` | Положительное число деревьев или итераций бустинга для соответствующей модели. При расширении CatBoost задаёт размер новой части. |
| `learning_rate` | Положительный коэффициент шага бустинга. Сравнивайте его при фиксированном бюджете деревьев. |
| `l2` | Положительная квадратичная регуляризация оценок листьев и поправок. В oof_bins задаёт число псевдонаблюдений из родительского распределения на каждом уровне. |
| `depth` | Положительная максимальная глубина деревьев. Ограничивает сложность взаимодействий и стоимость проверки. |
| `min_leaf` | Положительный минимум строк в листе в моделях, использующих этот порог. Большие значения ограничивают разбиения по редким категориям. |
| `cat_encoding` | `native` сохраняет стандартную обработку конкретного метода. `auto` сравнивает кодировки по колонкам на обучающей части. `ordered`, `frequency` и `onehot` фиксируют конкретную схему для совместимых моделей. |
| `cat_overrides` | Словарь индивидуальных настроек вида `{'channel': 'ordered'}`. Значения из того же набора, что и `cat_encoding`. Для нового экземпляра создаётся отдельный пустой словарь. |
| `cat_order` | `time` вычисляет накопительные статистики по предшествующим строкам. `random` использует случайные перестановки внутри обучения. Для временных данных сначала отсортируйте таблицу. |
| `threads` | Положительный лимит потоков для вычислителей, принимающих эту настройку. Не задаёт количество устройств. |
| `extra_metrics` | Считать дополнительные модельные метрики вместе с основной. Отключите для ускорения, если интересует только основной критерий. Явно запрошенные метрики сохраняются. |

### См. также

[Вклад признаков в широких таблицах](../WIDE_MI.md)

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [Вклад признаков в широкой таблице](#wide_mi) · [permutation](#permutation) · [unique_mi](#unique_mi) · [masked_mine](#masked_mine) · [boost](#boost) · [Пользовательские метрики](#custom_metrics) · [Config](#Config)

<a id="mine"></a>

## mine

[К оглавлению](#contents)

**Нейронная оценка MINE**

Гибкая проверка нелинейной связи нейронным критиком на отдельной проверочной выборке.

2–128 классов · PyTorch · CPU / GPU · neural

### Как вычисляется score

Средняя по частям разность проверочных функционалов с X и без него, делённая на энтропию проверочной цели. Без условий сравнение идёт с нулём. Параметр `mine_loss` выбирает DV, NWJ или JS.

### Роль условных признаков

Критик на условных колонках служит общей точкой отсчёта для отдельных кандидатов. Разность двух оценок не гарантирует нижнюю границу истинной условной MI.

### Что проверяет p-value

Парный односторонний центрированный бутстреп проверочного функционала при фиксированных критиках. Разброс обучения оцените отдельными запусками с другими seed.

### Как интерпретировать

Результат может быть отрицательным. Зависит от архитектуры, числа шагов и начального состояния. Сравните с табличной MI и будущей метрикой модели.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="mine", device="cpu",
    cv=2, config=ms.Config(neural_steps=20, hidden=16),
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `mine_loss` | Функционал обучения критика. `dv` — Donsker–Varadhan, `nwj` — Nguyen–Wainwright–Jordan, `js` — контрастивный Jensen–Shannon. При обучении с `js` проверочная оценка вычисляется по формуле DV. Смена функционала влияет на шкалу и качество приближения MI. |
| `hidden` | Положительная ширина скрытых слоёв нейронного критика. |
| `neural_steps` | Число шагов обучения нейронного критика. Положительное целое. Малое значение полезно для проверки запуска, но оценка может быть нестабильной. |
| `neural_batch_size` | Положительный размер обучающего мини-пакета PyTorch. При редком событии контролируйте устойчивость по нескольким разбиениям. |
| `neural_lr` | Положительный шаг оптимизатора параметров нейронного критика. |
| `feature_batch_size` | Положительное число признаков в вычислительном пакете. Уменьшите при нехватке памяти устройства. Не ограничивает общее число оцениваемых колонок. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [masked_mine](#masked_mine) · [minerva](#minerva) · [mi](#mi) · [Config](#Config)

<a id="minerva"></a>

## minerva

[К оглавлению](#contents)

**MINERVA с весами входов**

Совместный нейронный отбор через обучение весов кандидатов и отключение каждого входа на проверке.

2–128 классов · PyTorch · CPU / GPU · neural

### Как вычисляется score

Вычитается результат того же критика с отключённым входом, делится на энтропию проверочной цели и усредняется по частям. Ранг определяется ущербом от отключения. `gate_abs` показывает величину веса отдельно.

### Роль условных признаков

Защищённые колонки остаются активными без обучаемых весов. Сначала обучается критик, затем критик и веса вместе. Настройки регуляризации действуют на втором этапе.

### Что проверяет p-value

Парный односторонний центрированный бутстреп проверочного функционала при фиксированных критиках. Разброс обучения оцените отдельными запусками с другими seed.

### Как интерпретировать

Мягкие штрафы допускают веса за пределами [0, 1]. Для принудительного ограничения включите `project_gates`. Проверяйте `gate_outside_fraction` и повторяемость на разных запусках.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="minerva", device="cpu",
    cv=2, config=ms.Config(neural_steps=20, gate_steps=10,
        gate_regularizer="interval_l1", project_gates=True),
)
print(table[['feature', 'score', 'selected', 'reason']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `mine_loss` | Функционал обучения критика. `dv` — Donsker–Varadhan, `nwj` — Nguyen–Wainwright–Jordan, `js` — контрастивный Jensen–Shannon. При обучении с `js` проверочная оценка вычисляется по формуле DV. Смена функционала влияет на шкалу и качество приближения MI. |
| `hidden` | Положительная ширина скрытых слоёв нейронного критика. |
| `neural_steps` | Число шагов обучения нейронного критика. Положительное целое. Малое значение полезно для проверки запуска, но оценка может быть нестабильной. |
| `neural_batch_size` | Положительный размер обучающего мини-пакета PyTorch. При редком событии контролируйте устойчивость по нескольким разбиениям. |
| `neural_lr` | Положительный шаг оптимизатора параметров нейронного критика. |
| `gate_steps` | Положительное число шагов обучения весов входов MINERVA. |
| `gate_lr` | Положительный шаг оптимизации весов входов в MINERVA. |
| `gate_regularizer` | Штраф MINERVA. `ratio` использует L1/L2 и радиус. `interval` штрафует выход за отрезок, `interval_l1` добавляет L1, `segment_l2` задаёт совместное ограничение через расстояния до концов отрезка. `none` отключает штраф. |
| `sparsity` | Неотрицательная сила разреживания в вариантах `ratio` и `interval_l1`. Ноль отключает соответствующий штраф. |
| `drift` | Неотрицательный вес штрафа за отклонение L2-нормы весов от `gate_radius` в варианте `ratio`. |
| `gate_radius` | Положительная целевая L2-норма в штрафе `ratio`. Это ограничение на совокупность весов. |
| `interval_strength` | Неотрицательная сила регуляризации для `interval`, `interval_l1` и `segment_l2`. Конечный штраф не гарантирует попадания всех весов в интервал. |
| `project_gates` | После шага оптимизации проецировать веса входов MINERVA на [0, 1]. Это отдельная операция, совместимая с выбором штрафа. |

### См. также

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [mine](#mine) · [masked_mine](#masked_mine) · [permutation](#permutation) · [Config](#Config)

<a id="masked_mine"></a>

## masked_mine

[К оглавлению](#contents)

**MINE с обучением на маскированных входах**

Оценка вклада каждого кандидата в общий нейронный критерий. На каждой обучающей части один критик видит и полные, и частично скрытые входы. На проверочной части его параметры фиксируются.

2–128 классов · PyTorch · CPU / GPU · neural

### Как вычисляется score

Для каждой части `cv` берётся `(T(все входы) − T(без Xⱼ)) / H(Y)`. Здесь T — значение проверочного функционала критика, H(Y) — энтропия меток на той же проверочной части. Итоговый `score` — среднее этих отношений. При разных энтропиях по частям деление средних значений может дать другой результат.

### Роль условных признаков

На проверке остальных кандидатов оставляют активными. Условные колонки защищены от маскирования. При переданном `baseline` их заменяет внешний логит. Скрытие отмечается общим обучаемым вектором. При этом исключается весь вклад входа, включая индикатор пропуска. У каждого кандидата своя оценка, хотя параметры критика общие для всех масок.

### Что проверяет p-value

Парный односторонний центрированный бутстреп проверочного функционала при фиксированных критиках. Разброс обучения оцените отдельными запусками с другими seed. Оценивается изменение функционала при скрытии входа у фиксированного критика. Обычная ошибка обучения сети в такой интервал не входит.

### Как интерпретировать

Положительный эффект означает, что при скрытии признака проверочный функционал снизился. Разность двух вариационных оценок может быть отрицательной и не даёт гарантированной нижней границы условной MI. Сравните с `loco` и качеством модели на последующем периоде. Настройки `mi_normalization` и штрафы MINERVA на этот критерий не действуют.

### Пример

Используется [таблица из примера](#data).

```python
table = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method="masked_mine", device="cpu",
    cv=2, config=ms.Config(mask_batch_size=2),
)
print(table[['feature', 'score', 'masked_delta_nats', 'single_mask_steps']])
```

### Параметры Config

| Имя | Интерпретация |
|---|---|
| `mine_loss` | Функционал обучения критика. `dv` — Donsker–Varadhan, `nwj` — Nguyen–Wainwright–Jordan, `js` — контрастивный Jensen–Shannon. При обучении с `js` проверочная оценка вычисляется по формуле DV. Смена функционала влияет на шкалу и качество приближения MI. |
| `hidden` | Положительная ширина скрытых слоёв нейронного критика. |
| `neural_steps` | Число шагов обучения нейронного критика. Положительное целое. Малое значение полезно для проверки запуска, но оценка может быть нестабильной. |
| `neural_batch_size` | Положительный размер обучающего мини-пакета PyTorch. При редком событии контролируйте устойчивость по нескольким разбиениям. |
| `neural_lr` | Положительный шаг оптимизатора параметров нейронного критика. |
| `mask_batch_size` | Положительное целое число, ограничивающее размер блока одиночных масок при обучении и оценке `masked_mine`. Если на шаг нужно больше масок, блоки обрабатываются последовательно с накоплением градиента. При нехватке памяти уменьшите этот параметр или число строк в `neural_batch_size`. Частоту показов каждой маски отражает `single_mask_steps`. |

### См. также

[Вклад признаков в широких таблицах](../WIDE_MI.md)

[select](#select) · [report](#report) · [Значимость и интервалы](#inference) · [Вклад признаков в широкой таблице](#wide_mi) · [mine](#mine) · [minerva](#minerva) · [loco](#loco) · [unique_mi](#unique_mi) · [Config](#Config)

<a id="Config"></a>

## Config

[К оглавлению](#contents)

**Параметры вычислений и моделей**

Неизменяемый dataclass. Создайте экземпляр и передайте его через `config` в `select` или `recommend`. Значения проверяются при создании. Встроенный быстрый режим использует собственную конфигурацию.

```python
mifsift.Config(bins=16, max_categories=64, bin_sample=200000, max_strata=128,
    conditioning='auto', feature_batch_size=16, row_batch_size=131072,
    bias_correction=True, extra_metrics=True, fdr='bh', depth=3, iterations=24,
    learning_rate=0.12, min_leaf=20, l2=5.0, repeats=3, threads=2,
    alert_fraction=0.01, max_fpr=0.01, neural_steps=150, gate_steps=150,
    neural_batch_size=2048, hidden=32, neural_lr=0.003, gate_lr=0.025,
    sparsity=0.01, drift=0.01, gate_radius=1.0, mine_loss='dv',
    cat_encoding='native', cat_overrides={}, cat_order='time',
    cat_smoothing=20.0, cat_prior=None, cat_permutations=3, cat_onehot_limit=12,
    cat_pilot_size=50000, cat_metric='ap', mrmr_variant='normalized',
    mrmr_trace=False, gate_regularizer='ratio', interval_strength=0.01,
    project_gates=False, pair_max_pairs=4096, pair_memory_mb=256,
    classic_max_rows=None, mi_normalization='target', mi_report_all=False,
    joint_max_states=65536, shapley_permutations=128, shapley_exact_max=8,
    loco_model='boost', mask_batch_size=8)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `bins` | `int` | `16` | Число квантильных групп для чисел, от 2 до 254. Совпадающие границы уменьшают фактическое число групп. Меньшее значение делает таблицы плотнее. |
| `max_categories` | `int` | `64` | Лимит категориальных состояний от 2 до 254. В дискретных фильтрах частые уровни сохраняются, длинный хвост объединяется. Пропуски кодируются отдельно. |
| `bin_sample` | `int \| None` | `200000` | Число наблюдений для оценки границ, не менее 2. `None` отключает ограничение. Частоты после назначения групп считаются на доступных строках оценки. |
| `max_strata` | `int` | `128` | Верхняя граница числа совместных страт условия. При превышении автоматический режим может перейти к группам риска. Более мелкое разбиение оставляет меньше событий в каждой группе. |
| `conditioning` | `str` | `'auto'` | `joint` сохраняет совместные состояния дискретизированной базы и проверяет лимит. `risk` группирует по риску для бинарной цели. `auto` начинает с совместного условия и при необходимости переходит к приближению. |
| `feature_batch_size` | `int` | `16` | Положительное число признаков в вычислительном пакете. Уменьшите при нехватке памяти устройства. Не ограничивает общее число оцениваемых колонок. |
| `row_batch_size` | `int` | `131072` | Положительное число строк в пакете вычислительных ядер. Не переводит хранение исходной таблицы в потоковый режим. |
| `bias_correction` | `bool` | `True` | Вычитать оценку случайной связи в поддерживающих поправку информационных критериях. При `mi_normalization='none'` поправка по-прежнему действует. Для исходной MI в натах без поправки задайте также `bias_correction=False`. Коррекция p-value на множественные проверки задаётся отдельно. |
| `extra_metrics` | `bool` | `True` | Считать дополнительные модельные метрики вместе с основной. Отключите для ускорения, если интересует только основной критерий. Явно запрошенные метрики сохраняются. |
| `fdr` | `str` | `'bh'` | Схема q-value. `bh` — Benjamini–Hochberg при подходящих предположениях о зависимости, `by` — более консервативная Benjamini–Yekutieli. Включение фильтра задаёт `filter_by_q`. |
| `depth` | `int` | `3` | Положительная максимальная глубина деревьев. Ограничивает сложность взаимодействий и стоимость проверки. |
| `iterations` | `int` | `24` | Положительное число деревьев или итераций бустинга для соответствующей модели. При расширении CatBoost задаёт размер новой части. |
| `learning_rate` | `float` | `0.12` | Положительный коэффициент шага бустинга. Сравнивайте его при фиксированном бюджете деревьев. |
| `min_leaf` | `int` | `20` | Положительный минимум строк в листе в моделях, использующих этот порог. Большие значения ограничивают разбиения по редким категориям. |
| `l2` | `float` | `5.0` | Положительная квадратичная регуляризация оценок листьев и поправок. В oof_bins задаёт число псевдонаблюдений из родительского распределения на каждом уровне. |
| `repeats` | `int` | `3` | Положительное число перестановок входа на проверочных данных для оценки важности. Отдельно от числа повторов для доверительных интервалов. |
| `threads` | `int` | `2` | Положительный лимит потоков для вычислителей, принимающих эту настройку. Не задаёт количество устройств. |
| `alert_fraction` | `float` | `0.01` | Доля наблюдений с самыми высокими оценками риска для `precision_at_k`, больше 0 и не больше 1. Например, `0.005` задаёт бюджет 0,5% строк. |
| `max_fpr` | `float` | `0.01` | Максимальная доля ложноположительных срабатываний для `recall_at_fpr`, больше 0 и не больше 1. |
| `neural_steps` | `int` | `150` | Число шагов обучения нейронного критика. Положительное целое. Малое значение полезно для проверки запуска, но оценка может быть нестабильной. |
| `gate_steps` | `int` | `150` | Положительное число шагов обучения весов входов MINERVA. |
| `neural_batch_size` | `int` | `2048` | Положительный размер обучающего мини-пакета PyTorch. При редком событии контролируйте устойчивость по нескольким разбиениям. |
| `hidden` | `int` | `32` | Положительная ширина скрытых слоёв нейронного критика. |
| `neural_lr` | `float` | `0.003` | Положительный шаг оптимизатора параметров нейронного критика. |
| `gate_lr` | `float` | `0.025` | Положительный шаг оптимизации весов входов в MINERVA. |
| `sparsity` | `float` | `0.01` | Неотрицательная сила разреживания в вариантах `ratio` и `interval_l1`. Ноль отключает соответствующий штраф. |
| `drift` | `float` | `0.01` | Неотрицательный вес штрафа за отклонение L2-нормы весов от `gate_radius` в варианте `ratio`. |
| `gate_radius` | `float` | `1.0` | Положительная целевая L2-норма в штрафе `ratio`. Это ограничение на совокупность весов. |
| `mine_loss` | `str` | `'dv'` | Функционал обучения критика. `dv` — Donsker–Varadhan, `nwj` — Nguyen–Wainwright–Jordan, `js` — контрастивный Jensen–Shannon. При обучении с `js` проверочная оценка вычисляется по формуле DV. Смена функционала влияет на шкалу и качество приближения MI. |
| `cat_encoding` | `str` | `'native'` | `native` сохраняет стандартную обработку конкретного метода. `auto` сравнивает кодировки по колонкам на обучающей части. `ordered`, `frequency` и `onehot` фиксируют конкретную схему для совместимых моделей. |
| `cat_overrides` | `Mapping` | `{}` | Словарь индивидуальных настроек вида `{'channel': 'ordered'}`. Значения из того же набора, что и `cat_encoding`. Для нового экземпляра создаётся отдельный пустой словарь. |
| `cat_order` | `str` | `'time'` | `time` вычисляет накопительные статистики по предшествующим строкам. `random` использует случайные перестановки внутри обучения. Для временных данных сначала отсортируйте таблицу. |
| `cat_smoothing` | `float` | `20.0` | Положительный вес априорного значения при сглаживании статистики категории. Чем он больше, тем сильнее сглажены редкие уровни. |
| `cat_prior` | `float \| None` | `None` | Начальная вероятность для сглаживания в диапазоне от 0 до 1. `None` включает внутреннее правило. При явном значении используйте только доступную заранее историю. |
| `cat_permutations` | `int` | `3` | Положительное число перестановок для усреднения кодировок при `cat_order='random'`. Не меняет порядок временной схемы. |
| `cat_onehot_limit` | `int` | `12` | Положительная верхняя граница размера словаря индикаторов, не более 254. Ограничивает расширение входа при one-hot. |
| `cat_pilot_size` | `int` | `50000` | Положительное ограничение размера обучающей части для пилотного сравнения кодировок в режиме `auto`. |
| `cat_metric` | `str \| Callable` | `'ap'` | Критерий сравнения кодировок при `cat_encoding='auto'`. Принимает `ap`, `logloss`, `roc_auc` или функцию. Дополнительные векторы и направление функции задаются через `metric_data` и `greater_is_better` на уровне вызова. Для итогового контроля критерий выбирается отдельно. |
| `mrmr_variant` | `str` | `'normalized'` | `normalized` умножает релевантность на остаток после нормированной избыточности. `mid` использует разность релевантности и средней взаимной информации с уже принятыми признаками. |
| `mrmr_trace` | `bool` | `False` | Сохранять дополнительные сведения о составляющих критерия mRMR. Используйте при разборе причин отклонения и приближений. |
| `gate_regularizer` | `str` | `'ratio'` | Штраф MINERVA. `ratio` использует L1/L2 и радиус. `interval` штрафует выход за отрезок, `interval_l1` добавляет L1, `segment_l2` задаёт совместное ограничение через расстояния до концов отрезка. `none` отключает штраф. |
| `interval_strength` | `float` | `0.01` | Неотрицательная сила регуляризации для `interval`, `interval_l1` и `segment_l2`. Конечный штраф не гарантирует попадания всех весов в интервал. |
| `project_gates` | `bool` | `False` | После шага оптимизации проецировать веса входов MINERVA на [0, 1]. Это отдельная операция, совместимая с выбором штрафа. |
| `pair_max_pairs` | `int` | `4096` | Положительный предел числа проверяемых неупорядоченных пар в `pair_mi`. Для p колонок потребуется p(p−1)/2. При превышении сократите список или явно увеличьте предел. |
| `pair_memory_mb` | `int` | `256` | Положительный бюджет памяти в мегабайтах для расчёта `pair_mi`. Он относится к этому алгоритму, а не ко всей памяти процесса. |
| `classic_max_rows` | `int \| None` | `None` | Не менее двух строк и хотя бы по одной на класс либо `None` без ограничения. Только `sklearn_mi` и `extra_trees` получают стратифицированную подвыборку после построения условия. В `quick_select` отдельный аргумент ограничивает их по умолчанию. |
| `mi_normalization` | `str` | `'target'` | Шкала `score` для `mi`, `stats`, `pair_mi`, `unique_mi` и `shapley_mi`. `target` использует энтропию цели, `feature` — энтропию входа или вектора, `geometric` и `arithmetic` — геометрическое и арифметическое среднее двух энтропий, `min` и `max` — меньшую и большую из них. `none` оставляет результат в натах. |
| `mi_report_all` | `bool` | `False` | Показать в полном отчёте семь столбцов `score_<режим>` для сравнения шкал на одном расчёте. Ранг, решение, тест и интервал по-прежнему относятся к основному критерию. Для `pair_mi` во всех столбцах оценивается один выбранный партнёр. |
| `joint_max_states` | `int` | `65536` | Положительное целое ограничение на число наблюдаемых совместных состояний (Z, X) для `unique_mi` и `shapley_mi`. При превышении сократите список входов, уменьшите `bins` или объедините редкие категории. Повышение лимита разрешает более дорогую оценку и не устраняет разреженность. |
| `shapley_permutations` | `int` | `128` | Положительное целое число порядков добавления кандидатов при приближённой оценке Шепли. Увеличение обычно снижает разброс приближения и повышает стоимость расчёта. Это отдельный параметр от `n_permutations` для проверки гипотез и `n_bootstrap` для моделирования. |
| `shapley_exact_max` | `int` | `8` | Максимальное число кандидатов для точной оценки Шепли по всем подмножествам, от 0 до 12 включительно. При большем числе используется выборка порядков. Ноль всегда включает приближение. Условные колонки фиксированы и не участвуют в распределении вклада. |
| `loco_model` | `str` | `'boost'` | Какую модель переобучать при исключении каждого входа в `loco`. По умолчанию `boost` использует HistGradientBoostingClassifier. Для более дешёвой проверки задайте `tree`, чтобы использовать одно дерево решений. Параметр не меняет модель итогового контроля в `recommend`. |
| `mask_batch_size` | `int` | `8` | Положительное целое число, ограничивающее размер блока одиночных масок при обучении и оценке `masked_mine`. Если на шаг нужно больше масок, блоки обрабатываются последовательно с накоплением градиента. При нехватке памяти уменьшите этот параметр или число строк в `neural_batch_size`. Частоту показов каждой маски отражает `single_mask_steps`. |

### Результат

`Config` — Общие настройки. На конкретный метод влияют только параметры активных этапов. Для варианта настроек используйте `dataclasses.replace`.

### Временной порядок

Свойство `temporal` истинно, когда `cat_order='time'` и в общих либо индивидуальных настройках есть `auto`, `ordered` или `frequency`. Наличие категорий и режим отбора тоже влияют на выбор разбиений.

### Область действия

Например, `bins` задаёт дискретизацию при отборе, а одноимённый аргумент `visualize` меняет только карточки. Граница `alert_fraction` задаёт бюджет операций для метрики, в отличие от количества отбираемых колонок `top_k`.

### Пример

Используется [таблица из примера](#data).

```python
from dataclasses import replace

cfg = ms.Config(bins=12, cat_encoding="auto", cat_order="time")
strict = replace(cfg, fdr="by")
report = ms.select(df, "fraud", method="mi", config=strict)
print(report[["feature", "mi", "score"]])
```

### См. также

[Как нормировать MI](#normalization) · [Информация набора и вклад каждого входа](#vector_mi) · [Вклад признаков в широкой таблице](#wide_mi) · [Пользовательские метрики](#custom_metrics) · [Config.temporal](#Config.temporal) · [Таблица и цель](#data) · [Устройства и ограничения](#compute) · [Значимость и интервалы](#inference) · [mi](#mi) · [minerva](#minerva)

<a id="Recommendation"></a>

## Recommendation

[К оглавлению](#contents)

**Результат проверки набора**

Контейнер для `recommend` и `quick_select(return_report=True)`. Обычно его получают из этих вызовов. Параметры конструктора соответствуют хранимым атрибутам.

```python
mifsift.Recommendation(selected_features, ranking, overview, report, audit,
    search, _screen=None, _n_rows=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `selected_features` | `list` | обязательный | Зафиксированное до контроля предложение новых признаков в порядке алгоритма. |
| `ranking` | `DataFrame` | обязательный | Общий рейтинг по признакам. Объединяет порядок и поддержку разных семейств. |
| `overview` | `DataFrame` | обязательный | Сравнение предложений и результатов на части подбора или временных окнах. |
| `report` | `DataFrame` | обязательный | Детали по всем показанным парам метода и кандидата. Состав зависит от `columns` и `selected_only`. |
| `audit` | `DataFrame` | обязательный | Одна запись с результатом контроля, причиной решения и размерами выборок. |
| `search` | `DataFrame` | обязательный | Пошаговая история сравнения наборов или участников турнира. |
| `_screen` | `ndarray \| None` | `None` | Служебные позиции исходных строк, на которых построен рейтинг. Используются при построении карточек. |
| `_n_rows` | `int \| None` | `None` | Служебная длина исходной таблицы для проверки совместимости отчёта с данными. |

### Результат

`Recommendation` — Читайте `confirmed_features` для строгого списка и `features_to_add` для ответа с учётом политики отказа. Оба свойства возвращают новый список.

### Три списка

`selected_features` — предложение до контроля. `confirmed_features` — оно же после успешной проверки, иначе пустой список. `features_to_add` может включать предварительное предложение при `fallback=True`.

### Что сохранять

Для воспроизведения запишите параметры, границы разбиений, версию библиотеки, `audit` и имена колонок. Контейнер не заменяет обученную производственную модель.

### Пример

Используется [таблица из примера](#data).

```python
r = ms.quick_select(df, "fraud", return_report=True)
print(r.selected_features, r.features_to_add, r.confirmed_features)
print(r.audit[["decision", "confirmed", "fallback", "gain"]])
```

### См. также

[Recommendation.features_to_add](#Recommendation.features_to_add) · [Recommendation.confirmed_features](#Recommendation.confirmed_features) · [audit](#audit) · [report](#report) · [ranking](#ranking) · [overview](#overview) · [search](#search)

<a id="FeatureReport"></a>

## FeatureReport

[К оглавлению](#contents)

**Графики и экспорт**

Контейнер визуального отчёта. Получайте его через `visualize`. Для отрисовки установите дополнительный пакет `mifsift[viz]`.

```python
mifsift.FeatureReport(report, ranking, overview, audit, profiles, title, masked,
    n_screen, prevalence)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `report` | `DataFrame` | обязательный | Детали по всем показанным парам метода и кандидата. Состав зависит от `columns` и `selected_only`. |
| `ranking` | `DataFrame` | обязательный | Общий рейтинг по признакам. Объединяет порядок и поддержку разных семейств. |
| `overview` | `DataFrame \| None` | обязательный | Сравнение предложений на этапе выбора. Отсутствует у визуализации простого отчёта. |
| `audit` | `DataFrame \| None` | обязательный | Единственная строка контроля всего предложения. У визуализации таблицы `select` отсутствует. |
| `profiles` | `dict` | обязательный | Словарь карточек по именам признаков с группировкой и, где доступно, кривыми. |
| `title` | `str` | обязательный | Заголовок визуального отчёта, включая экспорт HTML. |
| `masked` | `bool` | обязательный | Флаг маскирования подписей категорий в профилях. |
| `n_screen` | `int \| None` | обязательный | Число строк в области построения профилей, если известно. |
| `prevalence` | `float \| None` | обязательный | Доля положительного класса в области профилей для бинарной цели. |

### Результат

`FeatureReport` — Методы создают объект Matplotlib, файл PNG или SVG либо самодостаточный HTML.

### Тип цели

Карточки событий требуют двух классов. Для многоклассовой цели вызовите `visualize(result)` без таблицы и цели, чтобы получить обзор.

### Пример

Используется [таблица из примера](#data).

```python
r = ms.select(df, "fraud", method=["mi", "anova"])
view = ms.visualize(r, df, "fraud")
figure = view.plot("agreement")
print(view.profiles.keys())
```

### См. также

[FeatureReport.plot](#FeatureReport.plot) · [FeatureReport.save](#FeatureReport.save) · [FeatureReport.to_html](#FeatureReport.to_html) · [Карточка признака](#profile) · [visualize](#visualize)

<a id="UnconfirmedSelectionWarning"></a>

## UnconfirmedSelectionWarning

[К оглавлению](#contents)

**Предупреждение о предварительном наборе**

Подкласс `UserWarning`. Означает, что отбор с нуля вернул предварительный набор без подтверждённого улучшения. Это не сигнал об ошибке расчёта.

```python
mifsift.UnconfirmedSelectionWarning(*args)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `*args` | `object` | `—` | Текст и дополнительные данные предупреждения. Обычно библиотека создаёт экземпляр сама. |

### Результат

`UnconfirmedSelectionWarning` — Предупреждение можно перехватить через `warnings`. Для машинного разбора используйте также `audit.decision` и `audit.decision_reason`.

### Строгий режим

Передайте `on_failure='reject'`, чтобы при провале проверки получить пустой список. При условном отборе неподтверждённая добавка отклоняется и без этой настройки.

### Пример

Используется [таблица из примера](#data).

```python
import warnings

with warnings.catch_warnings(record=True) as events:
    warnings.simplefilter("always", ms.UnconfirmedSelectionWarning)
    r = ms.quick_select(df, "fraud", return_report=True)
print(r.audit.iloc[0].decision)
print([str(w.message) for w in events])
```

### См. также

[Recommendation](#Recommendation) · [audit](#audit) · [quick_select](#quick_select) · [recommend](#recommend)

<a id="FeatureReport.plot"></a>

## FeatureReport.plot

[К оглавлению](#contents)

**Отдельный график для Jupyter или Python**

Выберите график и при необходимости один признак или метод.

```python
FeatureReport.plot(chart='ranking', *, feature=None, method=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `chart` | `str` | `'ranking'` | Вид графика. `ranking`, `agreement`, `scores`, `methods`, `audit`, `profile` или `curves`. Наличие графика зависит от переданных данных. |
| `feature` | `Hashable \| None` | `None` | Имя подготовленного признака для `profile` или `curves`. Список доступен в `profiles`. |
| `method` | `str \| None` | `None` | Метод, оценки которого показать на графике `scores`. Указывайте явно, если сравниваете несколько методов. |

### Результат

`matplotlib.figure.Figure` — Возвращённую фигуру можно передать в `display` или доработать средствами Matplotlib.

### Обзор

`ranking` — итоговый порядок. `agreement` — матрица мест в методах. `scores` — значения одной метрики и интервалы, если они рассчитаны.

### Проверка набора

`methods` показывает результаты на этапе выбора предложения. `audit` показывает базу, итоговую метрику и прирост на контроле. Оба требуют `Recommendation`.

### Карточки

`profile` — размеры групп и частоты событий. `curves` — ROC и PR в двух направлениях для непостоянного упорядоченного признака. Карточка требует передачи данных в `visualize`.

### Пример

Используется [таблица из примера](#data).

```python
r = ms.select(df, "fraud", method=["mi", "anova"])
view = ms.visualize(r, df, "fraud", top_n=4)
fig = view.plot("profile", feature="amount")
fig
```

### См. также

[visualize](#visualize) · [Карточка признака](#profile) · [FeatureReport.save](#FeatureReport.save) · [audit](#audit)

<a id="FeatureReport.save"></a>

## FeatureReport.save

[К оглавлению](#contents)

**Экспорт фигуры в PNG или SVG**

Формат определяется расширением пути. Родительский каталог должен существовать.

```python
FeatureReport.save(path, chart='ranking', *, feature=None, method=None, dpi=160)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `path` | `str \| PathLike` | обязательный | Путь к файлу с расширением `.png` или `.svg`. |
| `chart` | `str` | `'ranking'` | Вид графика. `ranking`, `agreement`, `scores`, `methods`, `audit`, `profile` или `curves`. Наличие графика зависит от переданных данных. |
| `feature` | `Hashable \| None` | `None` | Имя подготовленного признака для `profile` или `curves`. Список доступен в `profiles`. |
| `method` | `str \| None` | `None` | Селектор для графика `scores`. Используйте его основное имя из отчёта. |
| `dpi` | `int` | `160` | Разрешение при сохранении растровой фигуры в точках на дюйм. |

### Результат

`pathlib.Path` — Путь записанного файла. Повторный вызов для того же пути перезаписывает его.

### Передача параметров

Выбор вида, признака и метода совпадает с `plot`. Для печати и редактирования в векторном редакторе используйте SVG.

### Пример

Используется [таблица из примера](#data).

```python
r = ms.select(df, "fraud", method=["mi", "anova"])
view = ms.visualize(r, df, "fraud", top_n=4)
view.save("ranking.svg")
view.save("amount.png", "profile", feature="amount", dpi=180)
```

### См. также

[FeatureReport.plot](#FeatureReport.plot) · [FeatureReport.to_html](#FeatureReport.to_html)

<a id="FeatureReport.to_html"></a>

## FeatureReport.to_html

[К оглавлению](#contents)

**Автономный HTML с переключателями**

Встраивает таблицы и графики в один документ. Сеть и Python для просмотра не требуются.

```python
FeatureReport.to_html(path=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `path` | `str \| PathLike \| None` | `None` | Путь для записи HTML. Если путь не задан, возвращается строка документа. |

### Результат

`str | pathlib.Path` — Без аргумента возвращает строку HTML. С путём записывает файл в UTF-8 и возвращает путь.

### Перед экспортом

При работе с чувствительными категориями задайте `mask_categories=True` на этапе `visualize`. Изменение режима требует заново построить карточки.

### Пример

Используется [таблица из примера](#data).

```python
r = ms.select(df, "fraud", method=["mi", "anova"])
view = ms.visualize(r, df, "fraud", top_n=4)
page = view.to_html()
view.to_html("selection.html")
```

### См. также

[FeatureReport.plot](#FeatureReport.plot) · [visualize](#visualize) · [Карточка признака](#profile)

<a id="Recommendation.features_to_add"></a>

## Recommendation.features_to_add

[К оглавлению](#contents)

**Ответ с учётом политики отказа**

При `audit.fallback=True` возвращает копию предложения. Иначе результат совпадает с `confirmed_features`.

```python
Recommendation.features_to_add
```

### Результат

`list` — Свойство читается без круглых скобок.

### Пример

Используется [таблица из примера](#data).

```python
r = ms.quick_select(df, 'fraud', return_report=True)
print(r.features_to_add)
```

### См. также

[Recommendation](#Recommendation)

<a id="Recommendation.confirmed_features"></a>

## Recommendation.confirmed_features

[К оглавлению](#contents)

**Только подтверждённые признаки**

Возвращает копию зафиксированного списка при `audit.confirmed=True` и пустой список в остальных случаях. Это строгий вариант даже при разрешённом предварительном ответе.

```python
Recommendation.confirmed_features
```

### Результат

`list` — Свойство читается без круглых скобок.

### Пример

Используется [таблица из примера](#data).

```python
r = ms.quick_select(df, 'fraud', return_report=True)
print(r.confirmed_features)
```

### См. также

[Recommendation](#Recommendation)

<a id="Config.temporal"></a>

## Config.temporal

[К оглавлению](#contents)

**Признак временного кодирования**

Истинно при временном порядке и наличии схемы `auto`, `ordered` или `frequency` в настройках. Это свойство конфигурации, а не фактическая проверка сортировки данных.

```python
Config.temporal
```

### Результат

`bool` — Свойство читается без круглых скобок.

### Пример

Используется [таблица из примера](#data).

```python
print(ms.Config(cat_encoding='ordered').temporal)
```

### См. также

[Config](#Config)

<a id="TemporalFeatures"></a>

## TemporalFeatures

[К оглавлению](#contents)

**Интервалы между доступными событиями**

Считает время с последнего события, последний разрыв, распределение и тренд длительностей, переходы между типами и циклические фазы.

```python
mifsift.TemporalFeatures(entity, time, *, available_at=None, event_id=None,
    version=None, decision_time=None, event_type=None, types=(), transitions=(),
    windows=(3, 10), short=60.0, quantiles=(0.1, 0.9), periods=('1d', '7d'))
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `entity` | `str \| None` | обязательный | Ключ сущности для накопления истории или отделения чужих опор. |
| `time` | `str` | обязательный | Столбец времени. В TemporalFeatures это время события, в других методах момент решения. |
| `available_at` | `str \| None` | `None` | Столбец времени публикации признака или версии. Неизвестная дата означает недоступность. |
| `event_id` | `str \| None` | `None` | Идентификатор события. Временная шкала связывает его версии внутри сущности. Банк соседей требует уникальные опоры. |
| `version` | `str \| None` | `None` | Столбец целочисленной версии. Без него версии упорядочены по публикации. |
| `decision_time` | `str \| None` | `None` | Момент запроса. По умолчанию совпадает со временем события. |
| `event_type` | `str \| None` | `None` | Поле типа события для отдельных временных шкал. |
| `types` | `sequence` | `()` | Типы, для которых нужны давность и последний разрыв. |
| `transitions` | `sequence of pairs` | `()` | Для каждой пары A,B берётся время от ближайшего A перед последним B до этого B. |
| `windows` | `sequence[int]` | `(3, 10)` | Числа последних разрывов. Неполные окна допустимы. |
| `short` | `float` | `60.0` | Разрыв длиной до этого числа секунд включительно считается коротким. |
| `quantiles` | `sequence[float]` | `(0.1, 0.9)` | Квантили от 0 до 1 с линейной интерполяцией. |
| `periods` | `sequence` | `('1d', '7d')` | Периоды синуса и косинуса, например `('12h','7D')`. Фаза от начала Unix-времени. |

### Результат

`TemporalFeatures` — `fit_transform(X)` возвращает DataFrame в порядке X. `transform(X)` начинает с сохранённой истории. `transform_batches(iterator)` ведёт единую историю. В `report_` указаны имена и единицы.

### Условия применения

Окно w содержит не более w интервалов между w+1 видимыми событиями. Нулевые разрывы сохраняются. События с моментом публикации, равным текущему времени, попадут только в следующие расчёты. Прошлые версии хранятся до замены, поэтому объём памяти растёт с числом идентификаторов.

### Пример

Используется [таблица из примера](#data).

```python
log = df.assign(at=pd.date_range("2025", periods=n, freq="min"),
                client=np.arange(n) % 12)
log["known"] = log["at"] + pd.Timedelta("3min")
op = ms.TemporalFeatures("client", "at", event_type="channel",
    types=("web",), transitions=(("app","web"),), windows=(2, 8))
print(op.fit_transform(log).tail(2))
print(op.report_.head())
```

### См. также

[as_of_split](#as_of_split) · [select_sequences](#select_sequences) · [auto_select](#auto_select)

<a id="VectorSpec"></a>

## VectorSpec

[К оглавлению](#contents)

**Контракт векторной колонки**

Объявляет геометрию вектора, пространство энкодера и правила видимости.

```python
mifsift.VectorSpec(dim, space, version, version_column=None, available_at=None,
    encoder_at=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `dim` | `int` | обязательный | Число координат каждого вектора. |
| `space` | `str` | обязательный | Имя пространства с общей геометрией и предобработкой. |
| `version` | `str` | обязательный | Версия энкодера, общая для сравниваемых колонок. |
| `version_column` | `str \| None` | `None` | Столбец фактической версии каждой строки. |
| `available_at` | `str \| None` | `None` | Столбец времени публикации признака или версии. Неизвестная дата означает недоступность. |
| `encoder_at` | `str \| None` | `None` | Столбец времени доступности энкодера. |

### Результат

`VectorSpec` — Неизменяемое описание для генератора и банка опор.

### Условия применения

Пары совместимы при совпадении размерности, пространства и версии. Код версии должен отражать также предобработку. Несовпадающая версия конкретной строки отключает её вектор.

### Пример

Используется [таблица из примера](#data).

```python
v = pd.DataFrame({"a": [[1., 0.], [0., 0.]], "b": [[0., 1.], [1., 0.]]})
spec = ms.VectorSpec(2, "space", "1")
print(spec.identity)
```

### См. также

[EmbeddingFeatures](#EmbeddingFeatures) · [HistoricalNeighbors](#HistoricalNeighbors)

<a id="EmbeddingFeatures"></a>

## EmbeddingFeatures

[К оглавлению](#contents)

**Геометрия эмбеддингов**

Вычисляет нормы и статистики, проекции, направление, угловые расстояния, cosine, L2, dot и сравнение норм.

```python
mifsift.EmbeddingFeatures(specs, *, pairs=(), anchors=None, time=None,
    entity=None, coordinates=False, angles=False)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `specs` | `mapping` | обязательный | Имя векторного столбца → VectorSpec. |
| `pairs` | `sequence of pairs` | `()` | Явно сравниваемые пары без предварительного фильтра по индивидуальной связи с целью. |
| `anchors` | `mapping \| None` | `None` | Столбец → словарь именованных ненулевых направлений в том же базисе. |
| `time` | `str` | `None` | Столбец времени. В TemporalFeatures это время события, в других методах момент решения. |
| `entity` | `str \| None` | `None` | Ключ сущности для накопления истории или отделения чужих опор. |
| `coordinates` | `bool` | `False` | Выдать исходные и единичные координаты и разности по парам. |
| `angles` | `bool` | `False` | Выдать сферические углы и sin/cos азимута. Полюса оставляют неопределённые углы пустыми. |

### Результат

`EmbeddingFeatures` — `fit_transform(X)` и `transform(X)` возвращают DataFrame. `get_feature_names_out()` перечисляет колонки. Для продолжения последовательности используйте `transform_batches(iterator)`.

### Условия применения

Векторы сохраняют исходную шкалу. При нулевой норме направление неопределённо. Абсолютные углы зависят от базиса. При указании entity и time добавляется угол с предыдущим видимым вектором. Опорные направления определите до проверки.

### Пример

Используется [таблица из примера](#data).

```python
v = pd.DataFrame({"a": [[1., 0.], [0., 0.]], "b": [[0., 1.], [1., 0.]]})
spec = ms.VectorSpec(2, "space", "1")
op = ms.EmbeddingFeatures({"a": spec, "b": spec}, pairs=[("a","b")],
    anchors={"a": {"axis": [1., 0.]}}, angles=True)
print(op.fit_transform(v).filter(regex="pair__"))
```

### См. также

[VectorSpec](#VectorSpec) · [HistoricalNeighbors](#HistoricalNeighbors) · [AutoSelector](#AutoSelector)

<a id="HistoricalNeighbors"></a>

## HistoricalNeighbors

[К оглавлению](#contents)

**Исторические соседи по классам**

Точный поиск в опубликованном банке. Используются только более ранние опоры с доступной меткой 0 или 1.

```python
mifsift.HistoricalNeighbors(features, time, *, label_available_at=None,
    index_at=None, available_at=None, vector_spec=None, entity=None,
    event_id=None, scope='all', strata=None, k=5, max_refs=None,
    exchangeable=False)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `features` | `str \| sequence` | обязательный | Поля для сравнения или числовые координаты банка. С vector_spec передайте одно имя. |
| `time` | `str` | обязательный | Столбец времени. В TemporalFeatures это время события, в других методах момент решения. |
| `label_available_at` | `str \| None` | `None` | Момент фактического получения метки. Пропущенная дата исключает её из обучения. |
| `index_at` | `str \| None` | `None` | Дата фактической публикации опоры в поисковом индексе. |
| `available_at` | `str \| None` | `None` | Столбец времени публикации признака или версии. Неизвестная дата означает недоступность. |
| `vector_spec` | `VectorSpec \| None` | `None` | Векторная колонка вместо перечня скалярных координат. |
| `entity` | `str \| None` | `None` | Ключ сущности для накопления истории или отделения чужих опор. |
| `event_id` | `str \| None` | `None` | Идентификатор события. Временная шкала связывает его версии внутри сущности. Банк соседей требует уникальные опоры. |
| `scope` | `str` | `'all'` | `all` объединяет, `personal` ограничивает историей самой сущности, `other` исключает её целиком, `both` формирует два блока. |
| `strata` | `str \| None` | `None` | Заранее определённая страта обменности. Для event_tests допустим список имён. |
| `k` | `int` | `5` | Число соседей. При меньшем размере пула берутся все допустимые. |
| `max_refs` | `int \| None` | `None` | Число последних по готовности опор до исключения события и сущности. |
| `exchangeable` | `bool` | `False` | Явное утверждение об обменности меток при заданном плане. По умолчанию хвост только диагностический. |

### Результат

`HistoricalNeighbors` — `fit_transform(X,y)` генерирует обучающие поля по предшествующим опорам. `transform(X)` запрашивает зафиксированный банк. `split_transform(X,y,plan,stage='audit')` возвращает два DataFrame обучения и проверки. Для stage='tune' обучение ограничено screen.

### Условия применения

Переобучайте банк внутри каждого внешнего разбиения. Для фиксированного независимого банка используйте fit(refs, y_refs). Предельная сложность растёт как число запросов × размер банка × размерность. Для объекта без положительных опор хвост недоступен.

### Пример

Используется [таблица из примера](#data).

```python
log = df.assign(at=pd.date_range("2025", periods=n, freq="min"),
                client=np.arange(n) % 12)
log["known"] = log["at"] + pd.Timedelta("3min")
plan = ms.as_of_split(log, "at", label_available_at="known")
op = ms.HistoricalNeighbors(["velocity", "noise"], "at", entity="client",
    label_available_at="known", scope="both", max_refs=256)
a, b = op.split_transform(log, log.fraud, plan)
print(b.filter(regex="nearest_1|rank_tail").head())
```

### См. также

[as_of_split](#as_of_split) · [VectorSpec](#VectorSpec) · [nearest_positive_tail](#nearest_positive_tail)

<a id="MIFSiftSelector"></a>

## MIFSiftSelector

[К оглавлению](#contents)

**Отбор внутри Pipeline**

Трансформер scikit-learn обучается на каждой обучающей части отдельно. Преобразование применяет зафиксированную маску к исходным колонкам, сохраняя их порядок и значения.

[Табличный отбор](#select) · [Признаки из истории](#SequenceSelector)

```python
mifsift.MIFSiftSelector(method=None, *, top_k=5, mode='select', features=None,
    conditional=None, keep_conditional=True, categorical=None,
    positive_label=None, device='auto', random_state=42, config=None,
    options=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `method` | `str \| Sequence[str] \| None` | `None` | В `select` значение `None` означает `mi`. Из нескольких методов берутся принятые кандидаты по `combined_rank` до общего лимита. В `recommend` действует набор стратегии. Для `quick` оставьте `None`. |
| `top_k` | `int` | `5` | Положительный верхний предел количества новых колонок в ответе. Отобранных признаков может оказаться меньше, вплоть до нуля. |
| `mode` | `str` | `'select'` | `select` выбирает по рейтингу. `recommend` и `quick` используют итоговый список `features_to_add` соответствующей процедуры. |
| `features` | `Sequence[Hashable] \| None` | `None` | Кандидаты без повторов и пересечения с `conditional`. При `None` берутся все допустимые признаки, за исключением цели и служебных колонок, переданных по имени. |
| `conditional` | `Sequence[Hashable] \| None` | `None` | Зафиксированные входы уже используемой модели. Их не добавляют в ответ как новые. Способ учёта зависит от метода. |
| `keep_conditional` | `bool` | `True` | Сохранить условные признаки в результате преобразования. Они не расходуют лимит `top_k` и не входят в `selected_features_`. |
| `categorical` | `Sequence[Hashable] \| None` | `None` | Дополнительно объявляет номинальные признаки, например целочисленные коды. Строки, pandas category и логические значения распознаются автоматически. |
| `positive_label` | `Hashable \| None` | `None` | Метка события при двух классах. По умолчанию второй класс в порядке кодирования. Указывайте явно, если событие обозначено нулём или строкой. |
| `device` | `str` | `'auto'` | `auto` выбирает доступное устройство поддерживаемой операции. Явно доступны `cpu`, `cuda`, `cuda:0`, список вида `cuda:0,2` и `mps` для совместимых путей PyTorch. |
| `random_state` | `int` | `42` | Начальное состояние генераторов для подвыборок, разбиений и стохастических методов. Один и тот же seed не гарантирует идентичности между устройствами. |
| `config` | `Config \| None` | `None` | Настройки для `select` и `recommend`. Для режима `quick` оставьте `None`, его дополнительные параметры задаются в `options`. |
| `options` | `Mapping \| None` | `None` | Дополнительные именованные параметры выбранного режима, например `{'strategy': 'auto', 'on_failure': 'reject'}` для `quick`. Не повторяйте параметры конструктора и не передавайте `data`, `target`, `groups`, `baseline`, `columns`, `selected_only`, `return_report`. |

### Результат

`MIFSiftSelector` — Необученный оценщик. Вызовите `fit`, `fit_transform` или включите объект в Pipeline.

### После обучения

`n_features_in_` — число входов. `feature_names_in_` — имена, если все они строки. `support_` — итоговая булева маска. `selected_features_` — новые признаки в порядке рейтинга. В результате `transform` порядок колонок исходный.

### Диагностика

`report_` хранит подробный DataFrame. В `recommendation_` находится объект `Recommendation` для двух режимов с контролем, в режиме `select` — `None`.

### Границы ответственности

Кодирование и заполнение пропусков для отбора не переносятся в следующую модель. Если модель не принимает исходные строки или пропуски, добавьте подходящий этап обработки после отбора.

### Пустой ответ

При пустой маске `transform` выдаёт предупреждение и матрицу нулевой ширины. Заранее предусмотрите базовую модель или фиксированные условные колонки.

### Построчные данные метрики

Передавайте `options={'metric': fn, 'metric_data': {'amount': 'amount'}, 'greater_is_better': False}` для модельного отбора или быстрого режима. Для контроля в `recommend` укажите `final_metric`. При внешней кросс-валидации указывайте столбцы X по имени, чтобы каждая обучающая часть содержала только свои строки. Сигнатура `fit` при этом не меняется.

### Пример

Используется [таблица из примера](#data).

```python
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier

X = df[["amount", "velocity", "noise"]]
y = df["fraud"]
pipe = make_pipeline(
    ms.MIFSiftSelector(method=["mi", "anova"], top_k=2),
    HistGradientBoostingClassifier(random_state=42),
)
pipe.fit(X.iloc[:1900], y.iloc[:1900])
print(pipe[0].get_feature_names_out())
print(pipe.predict_proba(X.iloc[1900:])[:3, 1])
```

### См. также

[Пользовательские метрики](#custom_metrics) · [MIFSiftSelector.fit](#MIFSiftSelector.fit) · [MIFSiftSelector.fit_transform](#MIFSiftSelector.fit_transform) · [MIFSiftSelector.transform](#MIFSiftSelector.transform) · [MIFSiftSelector.get_support](#MIFSiftSelector.get_support) · [MIFSiftSelector.get_feature_names_out](#MIFSiftSelector.get_feature_names_out) · [MIFSiftSelector.inverse_transform](#MIFSiftSelector.inverse_transform) · [MIFSiftSelector.get_params](#MIFSiftSelector.get_params) · [MIFSiftSelector.set_params](#MIFSiftSelector.set_params) · [MIFSiftSelector.set_output](#MIFSiftSelector.set_output) · [MIFSiftSelector.get_metadata_routing](#MIFSiftSelector.get_metadata_routing) · [MIFSiftSelector.set_fit_request](#MIFSiftSelector.set_fit_request) · [MIFSiftSelector.validate_input](#MIFSiftSelector.validate_input) · [MIFSiftSelector.input_schema_](#MIFSiftSelector.input_schema_) · [MIFSiftSelector.export_plan](#MIFSiftSelector.export_plan) · [select](#select) · [recommend](#recommend) · [quick_select](#quick_select) · [clean_features](#clean_features) · [generate_features](#generate_features) · [select_sequences](#select_sequences) · [discover_rules](#discover_rules) · [discover_sequences](#discover_sequences)

<a id="MIFSiftSelector.fit"></a>

## MIFSiftSelector.fit

[К оглавлению](#contents)

**Обучение на доступной истории**

Выполняет отбор с заданными параметрами и сохраняет маску. Передавайте группы и скоры текущей обучающей части. Повторный запуск заменяет предыдущее решение.

```python
MIFSiftSelector.fit(X, y, *, groups=None, baseline=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Двумерная матрица признаков без цели. Для DataFrame используйте исходные имена, для плотного NumPy-массива — позиции от нуля. |
| `y` | `array-like` | обязательный | Метки классификации для строк X. Обязательны при обучении, в том числе в `fit_transform`. |
| `groups` | `Hashable \| array-like \| None` | `None` | Идентификаторы групп без пропусков. Строки одной группы должны оставаться по одну сторону каждой границы. Для временных и групповых данных задайте совместимые разбиения. |
| `baseline` | `array-like \| model \| None` | `None` | Вектор внешних скоров в порядке строк или готовая модель на условных входах. При `None` база формируется внутри метода. Сохранённые прогнозы должны быть получены без доступа к меткам оцениваемых строк. |

### Результат

`MIFSiftSelector` — Тот же объект с заполненными атрибутами.

### Пример

Используется [таблица из примера](#data).

```python
X = df.drop(columns="fraud")
y = df["fraud"]
fs = ms.MIFSiftSelector(top_k=2)
fs.fit(X, y)
print(fs.selected_features_, fs.report_.shape)
```

### См. также

[MIFSiftSelector](#MIFSiftSelector) · [select](#select) · [recommend](#recommend)

<a id="MIFSiftSelector.fit_transform"></a>

## MIFSiftSelector.fit_transform

[К оглавлению](#contents)

**Обучение и преобразование**

Выполняет `fit`, затем `transform` на той же матрице. Унаследовано от scikit-learn. На последующих периодах используйте только `transform`.

```python
MIFSiftSelector.fit_transform(X, y=None, **fit_params)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Двумерная матрица признаков без цели. Для DataFrame используйте исходные имена, для плотного NumPy-массива — позиции от нуля. |
| `y` | `array-like` | `None` | Метки классификации для строк X. Обязательны при обучении, в том числе в `fit_transform`. |
| `**fit_params` | `keyword arguments` | `—` | Именованные аргументы `fit`, например `groups` или `baseline`, с длиной текущей обучающей части. |

### Результат

`DataFrame | ndarray` — Строки обучения и сохранённые исходные столбцы.

### Пример

Используется [таблица из примера](#data).

```python
X = df.drop(columns="fraud")
y = df["fraud"]
fs = ms.MIFSiftSelector(top_k=2)
out = fs.fit_transform(X, y)
print(out.shape)
```

### См. также

[MIFSiftSelector](#MIFSiftSelector) · [select](#select) · [recommend](#recommend)

<a id="MIFSiftSelector.transform"></a>

## MIFSiftSelector.transform

[К оглавлению](#contents)

**Применение готовой маски**

Принимает тот же тип входа и число колонок. Имена и порядок DataFrame проверяются. Метки и повторная оценка кандидатов не требуются.

```python
MIFSiftSelector.transform(X)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `DataFrame \| array-like` | обязательный | Двумерная матрица признаков без цели. Для DataFrame используйте исходные имена, для плотного NumPy-массива — позиции от нуля. |

### Результат

`DataFrame | ndarray` — Выбранные колонки в исходном порядке, в том числе защищённые при `keep_conditional=True`.

### Пример

Используется [таблица из примера](#data).

```python
X = df.drop(columns="fraud")
y = df["fraud"]
fs = ms.MIFSiftSelector(top_k=2)
fs.fit(X.iloc[:1900], y.iloc[:1900])
print(fs.transform(X.iloc[1900:]).head())
```

### См. также

[MIFSiftSelector](#MIFSiftSelector) · [select](#select) · [recommend](#recommend)

<a id="MIFSiftSelector.get_support"></a>

## MIFSiftSelector.get_support

[К оглавлению](#contents)

**Маска и позиции сохранённых входов**

Учитывает условные колонки, если они сохранены. Порядок соответствует входу.

```python
MIFSiftSelector.get_support(indices=False)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `indices` | `bool` | `False` | `True` возвращает позиции сохранённых столбцов вместо массива логических значений. |

### Результат

`ndarray` — Логическая маска длины `n_features_in_` или целочисленные позиции.

### Пример

Используется [таблица из примера](#data).

```python
X = df.drop(columns="fraud")
y = df["fraud"]
fs = ms.MIFSiftSelector(top_k=2)
fs.fit(X, y)
print(fs.get_support(), fs.get_support(indices=True))
```

### См. также

[MIFSiftSelector](#MIFSiftSelector) · [select](#select) · [recommend](#recommend)

<a id="MIFSiftSelector.get_feature_names_out"></a>

## MIFSiftSelector.get_feature_names_out

[К оглавлению](#contents)

**Имена после преобразования**

Унаследованный метод SelectorMixin. Применяет маску к именам входных колонок.

```python
MIFSiftSelector.get_feature_names_out(input_features=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `input_features` | `array-like \| None` | `None` | Имена исходных столбцов в порядке обучения. При наличии `feature_names_in_` должны совпадать с ним. Для массива без имён формируются `x0`, `x1` и далее. |

### Результат

`ndarray` — Массив выходных имён в порядке `transform`.

### Пример

Используется [таблица из примера](#data).

```python
X = df.drop(columns="fraud")
y = df["fraud"]
fs = ms.MIFSiftSelector(top_k=2)
fs.fit(X, y)
print(fs.get_feature_names_out())
```

### См. также

[MIFSiftSelector](#MIFSiftSelector) · [select](#select) · [recommend](#recommend)

<a id="MIFSiftSelector.inverse_transform"></a>

## MIFSiftSelector.inverse_transform

[К оглавлению](#contents)

**Восстановление ширины матрицы**

Унаследованная операция SelectorMixin для совместимых матриц. Добавляет нулевые столбцы на место отброшенных. Сами исходные значения восстановить нельзя.

```python
MIFSiftSelector.inverse_transform(X)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `X` | `array-like` | обязательный | Значения только выбранных колонок, обычно числовая матрица, полученная через `transform`. |

### Результат

`ndarray` — Матрица исходной ширины с нулями на месте отброшенных колонок.

### Пример

Используется [таблица из примера](#data).

```python
X = df.drop(columns="fraud")
y = df["fraud"]
fs = ms.MIFSiftSelector(top_k=2)
A = X[['velocity', 'noise']].to_numpy()
fs.set_params(top_k=1)
B = fs.fit_transform(A, y)
print(fs.inverse_transform(B).shape)
```

### См. также

[MIFSiftSelector](#MIFSiftSelector) · [select](#select) · [recommend](#recommend)

<a id="MIFSiftSelector.get_params"></a>

## MIFSiftSelector.get_params

[К оглавлению](#contents)

**Чтение параметров оценщика**

Используется механизмами клонирования и подбора параметров scikit-learn.

```python
MIFSiftSelector.get_params(deep=True)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `deep` | `bool` | `True` | Включить также параметры вложенных оценщиков, если они присутствуют. |

### Результат

`dict` — Значения параметров конструктора, без обученных атрибутов.

### Пример

Используется [таблица из примера](#data).

```python
X = df.drop(columns="fraud")
y = df["fraud"]
fs = ms.MIFSiftSelector(top_k=2)
print(fs.get_params()['top_k'])
```

### См. также

[MIFSiftSelector](#MIFSiftSelector) · [select](#select) · [recommend](#recommend)

<a id="MIFSiftSelector.set_params"></a>

## MIFSiftSelector.set_params

[К оглавлению](#contents)

**Обновление параметров оценщика**

После изменения параметров снова вызовите `fit`, чтобы получить соответствующую маску.

```python
MIFSiftSelector.set_params(**params)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `**params` | `keyword arguments` | `—` | Имена и новые значения параметров конструктора. Изменения учитываются при следующем обучении. |

### Результат

`MIFSiftSelector` — Тот же оценщик с обновлёнными параметрами.

### Пример

Используется [таблица из примера](#data).

```python
X = df.drop(columns="fraud")
y = df["fraud"]
fs = ms.MIFSiftSelector(top_k=2)
fs.set_params(top_k=1, method='anova').fit(X, y)
print(fs.selected_features_)
```

### См. также

[MIFSiftSelector](#MIFSiftSelector) · [select](#select) · [recommend](#recommend)

<a id="MIFSiftSelector.set_output"></a>

## MIFSiftSelector.set_output

[К оглавлению](#contents)

**Формат выхода scikit-learn**

Унаследованный механизм упаковки результата. Задайте его до включения трансформера в конвейер.

```python
MIFSiftSelector.set_output(*, transform=None)
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `transform` | `str \| None` | `None` | `default` сохраняет стандартный вывод, `pandas` запрашивает DataFrame. `None` оставляет прежнюю настройку. Для `polars` нужна поддержка соответствующей версии scikit-learn и установленный Polars. |

### Результат

`MIFSiftSelector` — Оценщик с выбранным форматом преобразования.

### Пример

Используется [таблица из примера](#data).

```python
X = df.drop(columns="fraud")
y = df["fraud"]
fs = ms.MIFSiftSelector(top_k=2)
fs.set_output(transform='pandas')
print(fs.fit_transform(X, y).columns)
```

### См. также

[MIFSiftSelector](#MIFSiftSelector) · [select](#select) · [recommend](#recommend)

<a id="MIFSiftSelector.get_metadata_routing"></a>

## MIFSiftSelector.get_metadata_routing

[К оглавлению](#contents)

**Правила передачи метаданных**

Сообщает внешнему оценщику, какие параметры передавать на этап обучения.

```python
MIFSiftSelector.get_metadata_routing()
```

### Результат

`MetadataRequest` — Описание правил scikit-learn, без самих массивов групп и скоров.

### Пример

Используется [таблица из примера](#data).

```python
X = df.drop(columns="fraud")
y = df["fraud"]
fs = ms.MIFSiftSelector(top_k=2)
print(fs.get_metadata_routing())
```

### См. также

[MIFSiftSelector](#MIFSiftSelector) · [select](#select) · [recommend](#recommend)

<a id="MIFSiftSelector.set_fit_request"></a>

## MIFSiftSelector.set_fit_request

[К оглавлению](#contents)

**Запрос метаданных для fit**

Доступен при включённой маршрутизации метаданных scikit-learn. Для прямого вызова `fit` достаточно указать нужные аргументы.

```python
MIFSiftSelector.set_fit_request(*, baseline='$UNCHANGED$', groups='$UNCHANGED$')
```

### Параметры

| Имя | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `baseline` | `bool \| str \| None` | `'$UNCHANGED$'` | Запрашивать внешний скор у внешнего оценщика. `True` запрашивает, `False` пропускает, `None` запрещает передачу, строка задаёт псевдоним. Специальный дефолт сохраняет настройку. |
| `groups` | `bool \| str \| None` | `'$UNCHANGED$'` | Маршрутизация групп. Используются те же варианты, что для `baseline`. Параметр управляет передачей метаданных в `fit`, он не содержит сами идентификаторы. |

### Результат

`MIFSiftSelector` — Объект с обновлёнными запросами.

### Пример

Используется [таблица из примера](#data).

```python
X = df.drop(columns="fraud")
y = df["fraud"]
fs = ms.MIFSiftSelector(top_k=2)
from sklearn import config_context
with config_context(enable_metadata_routing=True):
    fs.set_fit_request(groups=True, baseline=False)
    print(fs.get_metadata_routing())
```

### См. также

[MIFSiftSelector](#MIFSiftSelector) · [select](#select) · [recommend](#recommend)

<a id="report"></a>

## report

[К оглавлению](#contents)

Строки по кандидатам. Сначала проверьте `method` и `metric`, затем `score`, `selected` и `reason`. Пустое поле при смешивании методов обычно означает неприменимость этой диагностики. В `attrs['mifsift']` у результата `select` доступны `n_rows`, `methods`, `categorical`, `positive_label`, `classes`, `prevalence`.

### Пример

Используется [таблица из примера](#data).

```python
r = ms.select(df, "fraud", method=["mi", "raw_ap"])
print(r[["feature", "method", "metric", "score", "reason"]])
print(r.attrs["mifsift"])
```

### Строка кандидата

| Имя | Интерпретация |
|---|---|
| `within_time_mi` | Диагностика взаимной информации внутри временных частей. Позволяет заметить сигнал, объясняемый общей динамикой. |
| `method` | Основное имя селектора, включая случай вызова по псевдониму. |
| `feature` `rank` | Исходное имя или позиция входа и место в конкретном методе, начиная с 1. |
| `metric` `score` | Название критерия и его численное значение. Внутри метода предпочтительны большие значения. У последовательных методов балл зависит от шага. |
| `selected` `reason` | Решение одного метода и причина. Политика показа `selected_only` фильтрует это поле. |
| `kind` `missing_rate` `constant` | Тип входа, доля пропусков и признак константы до оценки. Поддерживаемые числовые бесконечности считаются пропусками. |
| `conditioning` | Способ учёта известных входов. Например, `marginal` обозначает отсутствие условия, `joint_bins` — совместные группы, `holdout_risk_bins` — риск на проверочной части. В `loco` базой служат частоты обучающих классов (`fold_prior`), модель на защищённых входах (`fold_model`) или откалиброванный прогноз (`external_calibrated`). В `masked_mine` доступны только кандидаты (`joint_candidates`), также защищённые входы (`protected_inputs`) или вместо них внешний логит (`external_margin`). |
| `duplicate_of_conditional` | Обнаружено совпадение со столбцом базы. Проверяется по всем строкам после предварительного отбора возможных дублей. |
| `n_scored` | Фактическое число оценённых строк. Может уменьшиться из-за подвыборки, условия по риску или схемы проверки и увеличиться при повторных проверках. |
| `positive_label` `prevalence` | Выбранная метка события и её доля в исходной бинарной выборке отбора. |
| `unavailable` | Причина неприменимости критерия. В общем рейтинге такая пара не даёт голоса. |
| `device` `device_ids` `gpu_count` | Устройство вычисления, видимые логические номера и число используемых ускорителей для этого этапа. |
| `combined_rank` | Позиция в общем рейтинге. 1 соответствует наибольшей поддержке с учётом места. |
| `combined_score` | Средний голос по доступным семействам от 0 до 1. Не является вероятностью полезности. |
| `support` | Число методов, которые приняли кандидатуру. |
| `family_support` | Число семейств с ненулевым голосом за признак. |
| `available_families` | Число семейств с применимой оценкой этого входа. Недоступные методы воздерживаются. |

### Информация и взаимодействия

| Имя | Интерпретация |
|---|---|
| `mi_normalization` `mi_denominator` | Основной режим и его численный делитель. В `mi`, `stats` и `pair_mi` эти поля видны при включении всех шкал или при смене стандартного режима. В `unique_mi` и `shapley_mi` выводятся всегда. |
| `score_target` `score_feature` `score_geometric` `score_arithmetic` `score_min` `score_max` `score_none` | При `mi_report_all=True` показывают семь вариантов одной оценки. В `pair_mi` партнёр во всех колонках один и тот же. Поле `score` совпадает с вариантом, выбранным в `mi_normalization`. |
| `pair_entropy` | Совместная энтропия входа и его партнёра при заданной базе. Участвует в расчёте шкал пары. |
| `pair_duplicate_of` | Имя уже учтённого входа с теми же дискретными кодами. Дубли и константы исключаются до подсчёта пар. |
| `mi` `nmi` | Эмпирическая взаимная информация в натах и её доля от энтропии цели, до поправки на случайность. |
| `null_mi` | Ожидание при случайной связи для применённой дискретизации. В векторных методах это поправка вклада конкретной колонки. При отключённой поправке поле может содержать NaN. |
| `feature_entropy` `target_entropy` | Энтропии входа и меток в натах на используемой области. При условии смотрите также `conditioning`. |
| `strata` | Число фактических групп условия. |
| `active_fraction` | Средняя по фолдам доля строк с доступным различающим уровнем признака в oof_bins. |
| `conditioning_by_fold` | Схема построения групп условия в каждой проверочной части oof_bins. |
| `prior_strength` | Сила сглаживания частот к родительскому распределению в oof_bins. |
| `mi_fallback_strata` | Число страт, в которых стандартная оценка MI по соседям потребовала резервного варианта. |
| `pair_partner` | Второй вход лучшей пары. Проверьте, что при использовании взаимодействия доступны обе колонки. |
| `pair_mi` `pair_gain` | MI объединённого состояния пары и знаковый избыток над суммой отдельных MI в натах. |
| `pair_expected_gain` | Поправка за случайный избыток информации пары в натах. |
| `partners_tested` | Число проверенных партнёров для текущей колонки. |
| `pair_p_raw` `partner_correction` | Парный p-value до учёта поиска партнёра и множитель поправки Бонферрони. |
| `reference_count` `reference_strata` | Число опор на текущем шаге и диагностическая информация об их стратах для теста. |
| `criterion_nats` | В последовательных методах — критерий текущего шага до нормирования. В векторных — вклад конкретного кандидата после выбранной поправки, до деления на `mi_denominator`. |
| `redundant` | Вход признан избыточным по отношению к дискретизированным опорам или уже учтённому эквивалентному признаку. |
| `mrmr_variant` | Применённая форма mRMR — `normalized` или `mid`. |
| `relevance` | Релевантность X цели, нормированная и ограниченная единицей в нормированном варианте. |
| `redundancy` `redundancy_fraction` | Средняя MI с отдельными опорами в натах и её доля от энтропии X. |
| `max_redundancy` `most_redundant_with` | Максимальная попарная избыточность и имя соответствующей опоры. |
| `mid_nats` `mean_cmi` `omitted_term` | Разность MID в натах, средняя условная MI и член, который теряется при замене последней на MID. |
| `mrmr_trace` | При включении — записи по префиксам опор. `reference` и `source` обозначают опору и её происхождение. `pair_mi` и `cmi` показывают вклады, остальные поля — накопленный критерий. |

### Информация набора и вклады

| Имя | Интерпретация |
|---|---|
| `joint_mi` | Информация всего вектора кандидатов X о цели при известном Z, в натах. Одна и та же оценка повторяется в строках всех участников. |
| `joint_null_mi` | Ожидаемая совместная MI при случайной перестановке меток внутри Z. Служит для поправки совместной оценки. |
| `joint_score` | Совместная MI с выбранной поправкой и нормировкой. В знаменателе используются энтропии всего вектора и цели. |
| `joint_entropy` | Энтропия вектора кандидатов при известном Z, в натах. |
| `joint_states` | Число разных наблюдаемых комбинаций условной группы и вектора входов (Z, X). Ограничено `joint_max_states`. |
| `singleton_fraction` | Доля строк, чья комбинация (Z, X) встретилась ровно один раз. Близость к единице указывает на разреженную оценку. |
| `unique_mi` `without_mi` | Потеря исходной MI при исключении кандидата и MI оставшихся входов в натах. Их сумма равна `joint_mi`. |
| `shapley_mi` | Средний исходный вклад по порядкам добавления, без поправки на случайность и нормировки, в натах. |
| `shapley_exact` `shapley_permutations` | Флаг точного расчёта и число использованных случайных порядков. При точном расчёте число равно нулю. |
| `shapley_se` | Стандартная ошибка усреднения `criterion_nats` по случайным порядкам в натах. Равна нулю при точном расчёте, при одном случайном порядке не определена. Отличается от неопределённости по наблюдениям. |
| `vector_duplicate_of` | Имя первого представителя группы дублей в `shapley_mi`. Уровни могут быть взаимно однозначно перекодированы по-разному в каждой страте Z. При отборе остаётся один представитель. В `unique_mi` все копии получают флаг `redundant=True`. |

### Статистики и ранжирование

| Имя | Интерпретация |
|---|---|
| `pearson` `spearman` `kendall` | Коэффициенты со знаком для чисел. Балл отдельных методов использует модуль. |
| `partial_pearson` `partial_spearman` | Коэффициенты со знаком для остатков двух регрессий на общий набор контролей. `linear_projection` означает исходные числовые значения, `rank_projection` — их ранги. |
| `partial_rank` `partial_df` | Ранг контролей после центрирования и число степеней свободы `n_scored − partial_rank − 2`. |
| `eta` | Корреляционное отношение для категориального входа. Не зависит от произвольной нумерации уровней. |
| `signed_ci_low` `signed_ci_high` | Интервал коэффициента до перехода к модулю. |
| `statistic` `degrees_of_freedom` | Статистика проверки таблицы и число степеней свободы. |
| `sparse_table` | Есть активные ячейки с малым ожидаемым числом наблюдений. Сверьте `p_method`. |
| `chi2` `cramers_v` | Статистика Пирсона и V Крамера до поправки. В ранжировании используется скорректированный V. |
| `g_statistic` | Статистика логарифмического отношения правдоподобий. |
| `f_statistic` `df_between` `df_within` | ANOVA F и степени свободы числителя и знаменателя. |
| `anova_encoding` | Представление колонки в дисперсионной проверке, включая режим выбора индикатора категории. |
| `score_up` `score_down` | Прямая метрика при большем и меньшем исходном значении в качестве высокого риска. |
| `direction` | Направление, в котором прямая метрика максимальна. Подтвердите его на следующем периоде. |
| `null_score` | Ожидаемая метрика случайного фиксированного направления с учётом размеров групп равных значений. |
| `raw_roc_auc` `raw_ap` `raw_pr_auc` `raw_precision_at_k` `raw_recall_at_fpr` | Описательные метрики `stats` для исходного порядка числового входа. Для сравнения двух знаков используйте отдельные `raw_*` методы. |

### Модели

| Имя | Интерпретация |
|---|---|
| `metric_name` `greater_is_better` | Имя пользовательской метрики и признак максимизации. При минимизации меньший уровень лучше, а положительный выигрыш по-прежнему означает улучшение. |
| `custom` `base_custom` | Значения функции на прогнозе с кандидатом и на прогнозе для сравнения. Второе значение в перестановочном методе относится к нарушенному входу, а в `loco` — к модели, заново обученной без него. |
| `delta_custom` | Средний прирост в единицах функции. При максимизации это `custom − base_custom`, при минимизации — `base_custom − custom`. В модельном отчёте соответствует `score` при `metric='delta_custom'`. |
| `batch_delta_custom` `original_custom` | Для совместной модели — выигрыш всего блока и значение функции у базы до добавления блока. |
| `folds` `positive_folds` `fold_std` | Количество проверок, число положительных эффектов и выборочное стандартное отклонение эффекта по частям. |
| `comparison` | Вид сравнения. В `loco` значение `leave_one_covariate_out` означает сопоставление полной модели с заново обученной сокращённой моделью. |
| `loco_model` | Какой тип модели обучался на каждом разбиении LOCO. `boost` — гистограммный градиентный бустинг, `tree` — одно дерево решений. |
| `logloss` `roc_auc` `ap` `pr_auc` `precision_at_k` `recall_at_fpr` | Значения качества модели с входом. Метрики ранжирования зависят от `extra_metrics` и запрошенного критерия. |
| `base_logloss` `base_roc_auc` `base_ap` `base_pr_auc` `base_precision_at_k` `base_recall_at_fpr` | Значения для сравнения. В перестановочной оценке это прогноз с перемешанным блоком входа, а в `loco` — прогноз после переобучения без полного блока данной колонки. |
| `delta_logloss` `delta_roc_auc` `delta_ap` `delta_pr_auc` `delta_precision_at_k` `delta_recall_at_fpr` | Изменения метрик. Для потери берётся уменьшение, для остальных — увеличение. Положительные значения всегда соответствуют улучшению. |
| `batch_delta_logloss` `batch_delta_roc_auc` `batch_delta_ap` `batch_delta_pr_auc` `batch_delta_precision_at_k` `batch_delta_recall_at_fpr` | Изменения при включении всех новых входов относительно базового прогноза. |
| `original_logloss` `original_roc_auc` `original_ap` `original_pr_auc` `original_precision_at_k` `original_recall_at_fpr` | Качество исходной базы до совместного добавления признаков. |
| `calibrated_delta_logloss` | Выигрыш сверх поправки калибровки базового прогноза. Участвует в отсечении эффекта одной калибровки. |
| `encoder` `encoder_by_fold` `encoder_validation` | Выбранная кодировка, её варианты по частям и диагностика внутреннего выбора. |
| `encoded_columns` `pooled_categories` | Число составляющих входа после кодирования и флаг объединения редких категорий. В `loco` число столбцов усреднено по частям и может быть дробным. |
| `permutation_std` | Разброс качества по перестановкам проверочного входа. |
| `mdi` | Доля уменьшения неоднородности в ExtraTrees, агрегированная по исходной колонке. |
| `p_scope` | Область нулевой гипотезы, в частности глобальная проверка для совместного леса. |
| `critic` `reference_critic` | Средний проверочный функционал полного и опорного нейронных критиков. В `masked_mine` оба результата получены одним критиком на полном наборе и при скрытии данного входа. |
| `masked_delta_nats` | Среднее уменьшение проверочного функционала при скрытии одного кандидата, до деления на энтропию цели. Равно `critic − reference_critic`. |
| `masked_joint_nats` | Средняя разность функционалов полного набора и базы с одними защищёнными входами. При пустой базе опорное значение равно нулю. Общий эффект повторяется для каждого кандидата. |
| `single_mask_steps` | Среднее число показов маски с исключением только этого кандидата за одну обучающую часть. При нескольких кандидатах оно одинаково для всех и не меньше единицы. Единственный кандидат без базы получает ноль, так как оценка пустого входа известна аналитически. С защищённой базой он получает `neural_steps`. |
| `training_loss` | Функционал, использованный при обучении критика. |
| `gate_mean` `gate_abs` | Средний вес входа MINERVA со знаком и средний модуль веса. Отбор определяется отключением входа. |
| `gate_regularizer` `project_gates` | Использованный штраф и флаг явной проекции весов. |
| `gate_outside_fraction` | Доля проверочных частей, где вес входа вышел за [0, 1]. |

### Неопределённость

| Имя | Интерпретация |
|---|---|
| `p_value` | Вероятность не менее экстремального результата при нулевой гипотезе метода. |
| `q_value` | p-value после поправки на множественные проверки в методе. На контроле проверяется один зафиксированный набор. |
| `ci_low` `ci_high` | Границы интервала основной оценки. В `audit` интервал относится к `gain`, а не к уровню итоговой метрики. |
| `passes_fdr` | Уложился ли q-value в `alpha`. На сам отбор по признакам влияет при `filter_by_q=True`. |
| `p_method` `ci_method` | Применённые процедуры проверки гипотезы и построения интервала. Могут различаться. |
| `confidence_level` `fdr_method` | Запрошенное покрытие и схема поправки `bh` или `by`. |
| `resamples` | Число использованных имитационных повторов. Для `unique_mi` и `shapley_mi` равно `n_bootstrap`, включая случай аналитического p-value, поскольку интервал оценивается по повторным выборкам. Количество порядков Шепли указывается отдельно в `shapley_permutations`. |
| `inference_scope` | Что фиксировано при построении интервала и тесте, например проверочные прогнозы. |
| `std_error` | Оценка стандартной ошибки при доступной аналитической аппроксимации. |

### Значения reason

| Имя | Интерпретация |
|---|---|
| `selected` | Прошёл проверки этого метода. |
| `constant` `redundant` | Колонка постоянна, совпадает с условной либо полностью определяется опорой в используемой шкале. |
| `diagnostic_only` | Диагностический показатель без автоматического включения. |
| `no_lift` `below_threshold` | Нет превышения случайного ориентира или строгого порога `min_score`. |
| `batch_no_gain` `calibration_only` | Нет общей пользы блока либо всё улучшение объясняется калибровкой базы. |
| `no_test` `fdr` | Нет подходящей проверки или q-value выше `alpha` при включённом фильтре. |
| `unstable` `outside_top_k` | Мало положительных частей или достигнут лимит принятия. |
| `unordered_category` `no_mixed_strata` | Нет осмысленного порядка категории или отсутствуют страты с обоими классами. |
| `insufficient_df` `no_residual_target` | Для частной корреляции не осталось степеней свободы или контролирующие поля полностью объясняют цель в выбранной шкале. |
| `target_proxy` | Возможная копия цели. Обнаружена на этапе формирования предложений. Проверьте происхождение колонки. |

### См. также

[select](#select) · [ranking](#ranking) · [Значимость и интервалы](#inference)

<a id="ranking"></a>

## ranking

[К оглавлению](#contents)

Сводка по одному входу в строке. Для n доступных входов голос принятого кандидата равен `(n + 1 − rank) / n`. Отклонённый получает ноль, недоступный пропускается. Сначала усредняются голоса внутри семейства, затем между семействами. Диагностическая энтропия не голосует. При совпадениях учитывается средний ранг, у последовательных методов — порядок пути.

### Пример

Используется [таблица из примера](#data).

```python
r = ms.quick_select(df, "fraud", return_report=True)
print(r.ranking[['feature', 'combined_rank', 'family_support', 'recommended']])
```

### Поля рейтинга

| Имя | Интерпретация |
|---|---|
| `feature` `rank` | Колонка и её позиция в возвращённой таблице. |
| `combined_rank` | Позиция в общем рейтинге. 1 соответствует наибольшей поддержке с учётом места. |
| `combined_score` | Средний голос по доступным семействам от 0 до 1. Не является вероятностью полезности. |
| `support` | Число методов, которые приняли кандидатуру. |
| `family_support` | Число семейств с ненулевым голосом за признак. |
| `available_families` | Число семейств с применимой оценкой этого входа. Недоступные методы воздерживаются. |
| `recommended` | Кандидат вошёл в зафиксированное предложение до контроля. Подтверждение смотрите отдельно в `audit`. |
| `winner_rank` | Место у победителя турнира, когда такой порядок доступен. |
| `loss_if_removed` | Потеря качества при исключении из предложения на части настройки. Рассчитывается в поиске при наличии соответствующего сравнения. |
| `block_se` | Блочная стандартная ошибка оценки вклада, если рассчитана. |
| `within_time_mi` | Диагностика MI внутри временных частей при применении соответствующей проверки. |
| `duplicate_of` | Имя уже учтённого совпадающего кандидата. |
| `decision` | Причина включения или пропуска. Например, `recommended`, `duplicate`, `no_support`, `not_retained`, `outside_search`. Относится к конкретной колонке до контроля. |

### Семейства

| Имя | Интерпретация |
|---|---|
| `association` | `chi2` · `hellinger` · `iv` · `balanced_js` · `ks` · `cvm` · `xi` |
| `catboost` | `catboost` · `catboost_batch` |
| `correlation` | `pearson` · `spearman` · `kendall` · `anova` · `partial_pearson` · `partial_spearman` |
| `direct` | `raw_roc_auc` · `raw_ap` · `raw_pr_auc` |
| `information` | `mi` · `stats` · `g_test` · `sklearn_mi` |
| `interaction` | `pair_mi` · `unique_mi` · `shapley_mi` |
| `neural` | `mine` · `minerva` · `masked_mine` |
| `newton` | `newton` · `oof_bins` · `ap` · `roc_auc` · `pr_auc` · `precision_at_k` · `recall_at_fpr` |
| `sequential` | `mrmr` · `cmim` · `jmi` |
| `trees` | `tree` · `boost` · `extra_trees` · `permutation` · `loco` |

### См. также

[select](#select) · [Recommendation](#Recommendation) · [report](#report) · [overview](#overview)

<a id="overview"></a>

## overview

[К оглавлению](#contents)

Сравнение предложений на части настройки. Сначала сопоставьте одинаковую метрику, число строк, размер набора и выигрыш. Затем проверьте, повторялся ли выигрыш по окнам. Один метод может иметь несколько строк при разных длинах списка.

### Пример

Используется [таблица из примера](#data).

```python
r = ms.quick_select(df, "fraud", return_report=True)
print(r.overview[['method', 'features', 'gain', 'window_gains']])
```

### Поля сравнений

| Имя | Интерпретация |
|---|---|
| `metric_name` `greater_is_better` | Имя пользовательской метрики и признак максимизации. При минимизации меньший уровень лучше, а положительный выигрыш по-прежнему означает улучшение. |
| `switch_allowed` | Разрешена ли смена ориентира. При `chronological=True` и `time_windows>1` дополнительный претендент должен не проиграть ни на одном из минимум двух фактически полученных окон. При нехватке окон он остаётся только в отчёте. |
| `reference_method` | Лучший из доступных непустых исходных участников быстрого турнира. Его прогноз используется как ориентир для двух дополнительных претендентов. |
| `switch_se` `switch_blocks` | Парная стандартная ошибка разности выбранной метрики относительно ориентира и число использованных блоков. В `auto` эта ошибка вычитается у двух дополнительных претендентов при выборе победителя. |
| `method` | Источник предложения или служебное имя сравнения. |
| `features` | Состав предложения на соответствующем этапе. |
| `baseline` `score` `gain` | Метрика опорного прогноза, метрика предложения и выигрыш в положительном направлении. |
| `penalized_gain` | Критерий после действующих штрафов за размер или неустойчивость. |
| `time_windows` `window_weights` `window_gains` | Фактическое число окон, веса и приросты по окнам. |
| `n_scored` `positives` | Строки оценки и число событий в них. |
| `prefix` | Рассматриваемая длина начального отрезка рейтинга. Реальных входов может быть меньше. |
| `eliminated` | Участник исключён до окончания полного турнира. |
| `model` `metric` | Модель проверки и единая метрика сравнения предложений. |
| `family` | Семейство источника или служебная группа при поиске. |
| `n_selected` `size` `mean_size` | Число принятых селектором признаков, длина предложения и средняя длина по окнам, где доступно. |
| `window_features` | Наборы на отдельных временных окнах. Итоговый состав может измениться при пересчёте на расширенной истории. |
| `block_se` `stability_blocks` | Оценка разброса и число использованных для этого блоков. |
| `eliminated_after` | Номер последнего окна исключённого участника. |
| `winner` | Отметка победившего предложения в турнире. |

### См. также

[Стратегии выбора набора](#strategies) · [ranking](#ranking) · [search](#search) · [audit](#audit)

<a id="search"></a>

## search

[К оглавлению](#contents)

История алгоритма до контроля. У поиска это последовательность изменений состава, у турнира — результаты участников по окнам. Повторные проверки на этих строках делают их непригодными для окончательной оценки будущего качества.

### Пример

Используется [таблица из примера](#data).

```python
r = ms.quick_select(df, "fraud", return_report=True)
print(r.search[['step', 'action', 'features', 'gain']].head())
```

### Поля журнала

| Имя | Интерпретация |
|---|---|
| `metric_name` `greater_is_better` | Имя пользовательской метрики и признак максимизации. При минимизации меньший уровень лучше, а положительный выигрыш по-прежнему означает улучшение. |
| `switch_allowed` | Разрешена ли смена ориентира. При `chronological=True` и `time_windows>1` дополнительный претендент должен не проиграть ни на одном из минимум двух фактически полученных окон. При нехватке окон он остаётся только в отчёте. |
| `reference_method` | Лучший из доступных непустых исходных участников быстрого турнира. Его прогноз используется как ориентир для двух дополнительных претендентов. |
| `switch_se` `switch_blocks` | Парная стандартная ошибка разности выбранной метрики относительно ориентира и число использованных блоков. В `auto` эта ошибка вычитается у двух дополнительных претендентов при выборе победителя. |
| `method` | Источник предложения или служебное имя сравнения. |
| `features` | Состав предложения на соответствующем этапе. |
| `baseline` `score` `gain` | Метрика опорного прогноза, метрика предложения и выигрыш в положительном направлении. |
| `penalized_gain` | Критерий после действующих штрафов за размер или неустойчивость. |
| `time_windows` `window_weights` `window_gains` | Фактическое число окон, веса и приросты по окнам. |
| `n_scored` `positives` | Строки оценки и число событий в них. |
| `prefix` | Рассматриваемая длина начального отрезка рейтинга. Реальных входов может быть меньше. |
| `eliminated` | Участник исключён до окончания полного турнира. |
| `metric` | При сравнении предложений по функции — `custom`. Название и направление доступны в `metric_name` и `greater_is_better`. |
| `step` `action` | Номер шага и операция, например добавление, исключение или оценка участника. |
| `window` `weight` | Номер текущего окна и его вес. |
| `n_train` | Число доступных для обучения строк к этому шагу. |
| `frozen_score` `refitted_baseline` | Метрика неизменённого внешнего прогноза и заново подогнанной базы при условном сравнении. |

### См. также

[Стратегии выбора набора](#strategies) · [overview](#overview) · [audit](#audit)

<a id="audit"></a>

## audit

[К оглавлению](#contents)

Единственная строка итоговой проверки всего набора. Прочитайте `decision` и `decision_reason`, затем абсолютные значения `baseline`, `score`, `gain` и объём событий. Например, рост AP с 0,04 до 0,05 даёт `gain=0.01`, то есть один процентный пункт. Для строгого внедрения читайте `confirmed_features`.

### Пример

Используется [таблица из примера](#data).

```python
r = ms.quick_select(df, "fraud", return_report=True)
a = r.audit.iloc[0]
print(a.decision, a.decision_reason, a.gain, a.positives)
print(r.confirmed_features)
```

### Поля контроля

| Имя | Интерпретация |
|---|---|
| `metric_name` `greater_is_better` | Имя пользовательской метрики и признак максимизации. При минимизации меньший уровень лучше, а положительный выигрыш по-прежнему означает улучшение. |
| `decision` | Итог. `confirmed` — набор подтверждён, `provisional` — предварительный ответ с предупреждением, `rejected` — добавление отклонено, `empty` — предложения нет. |
| `decision_reason` | Причина решения. Сравните с `status` и при быстром отборе с `quick_reason`. |
| `confirmed` `fallback` | Подтверждён ли набор и разрешён ли фактический возврат предварительного ответа. |
| `status` | Сырая проверка. `improved` означает положительный выигрыш, `no_gain` — его отсутствие, `empty` — нет кандидатов. Статус `improved` сам по себе не гарантирует подтверждения. |
| `on_failure` `weak_tuning` | Политика отказа и флаг слабого результата на стадии подбора. |
| `features` | Предложение, которое проверялось на контроле. При отказе оно сохраняется для диагностики. |
| `model` `metric` | Проверяющая модель и метрика качества. |
| `baseline` `score` `gain` | Значения у базы и предложения, затем направленный прирост на контроле. При `metric='custom'` это исходные единицы функции. Для log-loss и других минимизируемых критериев прирост равен снижению потери. |
| `frozen_score` `gain_vs_frozen` | Метрика внешнего неизменённого прогноза и выигрыш относительно него. При переданном скоре для подтверждения нужен также положительный выигрыш по этому сравнению. |
| `strategy` `winner` `winning_prefix` | Режим формирования предложения, метод-победитель и выбранная длина его списка, если применимо. |
| `elimination` `n_eliminated` | Включён ли промежуточный отсев и сколько участников исключено. |
| `n_screen` `n_tune` `n_train` `n_scored` `positives` | Строки первичного отбора, настройки, обучения перед контролем, самого контроля и число событий на контроле. |
| `screen_prevalence` `tune_prevalence` `audit_prevalence` | Частоты события отдельно в трёх частях. Смена доли события влияет на AP. |
| `n_subsets_evaluated` `n_selector_evaluations` | Число оценённых наборов и выполненных запусков селекторов. |
| `chronological` `time_windows` | Использовался ли хронологический порядок и сколько окон оценки удалось получить. |
| `encoders` | Схемы обработки категорий на этапе проверки, если они присутствуют. |
| `quick` `budget` `classic_max_rows` | Признак быстрого режима, лимит числа методов и ограничение строк классических селекторов в новом пуле. |
| `early_sample` | Позиции выбраны до полного кодирования меток и подготовки таблицы. При False возможна обычная выборка на последующем этапе. |
| `n_input` `n_used` | Исходное число строк и размер выборки после ограничения `max_rows`. |
| `quick_rejected` `quick_reason` | Дополнительный отказ в быстрой проверке и его причина. Возможны `no_gain`, `no_gain_vs_frozen`, `insufficient_blocks`, `unstable_gain`, `empty` или `accepted`. |
| `quick_blocks` `gain_block_se` `gain_vs_frozen_block_se` | Число блоков и оценки ошибки поочерёдным исключением блока для одного или двух сравнений. |
| `quick_margin` | Минимум по доступным сравнениям `gain − 1.64 × SE`. Для подтверждения быстрого отбора должен быть строго положительным. |
| `device` `device_ids` `gpu_count` | Устройство вычисления, видимые логические номера и число используемых ускорителей для этого этапа. |
| `p_value` | Вероятность не менее экстремального результата при нулевой гипотезе метода. |
| `q_value` | p-value после поправки на множественные проверки в методе. На контроле проверяется один зафиксированный набор. |
| `ci_low` `ci_high` | Границы интервала основной оценки. В `audit` интервал относится к `gain`, а не к уровню итоговой метрики. |
| `passes_fdr` | Уложился ли q-value в `alpha`. На сам отбор по признакам влияет при `filter_by_q=True`. |
| `p_method` `ci_method` | Применённые процедуры проверки гипотезы и построения интервала. Могут различаться. |
| `confidence_level` `fdr_method` | Запрошенное покрытие и схема поправки `bh` или `by`. |
| `resamples` | Число использованных имитационных повторов. Для `unique_mi` и `shapley_mi` равно `n_bootstrap`, включая случай аналитического p-value, поскольку интервал оценивается по повторным выборкам. Количество порядков Шепли указывается отдельно в `shapley_permutations`. |
| `inference_scope` | Что фиксировано при построении интервала и тесте, например проверочные прогнозы. |
| `std_error` | Оценка стандартной ошибки при доступной аналитической аппроксимации. |

### См. также

[Recommendation](#Recommendation) · [Recommendation.confirmed_features](#Recommendation.confirmed_features) · [Recommendation.features_to_add](#Recommendation.features_to_add) · [Значимость и интервалы](#inference)

<a id="profile"></a>

## Карточка признака

[К оглавлению](#contents)

`FeatureReport.profiles[name]` хранит агрегаты профиля. У `curves` ключи `higher` и `lower` различают направления, внутри доступны `fpr`, `recall`, `precision`, `auc`, `ap`. Для изображения длинные последовательности порогов могут сокращаться. Профиль показывает распределение входа, условную пользу оценивайте по контролю.

### Пример

Используется [таблица из примера](#data).

```python
r = ms.quick_select(df, "fraud", return_report=True)
v = ms.visualize(r, df, "fraud", mask_categories=True)
print(v.profiles["channel"].distribution)
print(v.profiles["amount"].curves["higher"]["ap"])
```

### Поля профиля

| Имя | Интерпретация |
|---|---|
| `feature` `kind` | Имя и тип исходного признака. |
| `n` `positives` `missing` `levels` | Размер области профиля, число событий, число пропусков и при наличии число уровней категории. |
| `distribution` | Таблица групп входа с частотами, долями и интервалами. |
| `label` `count` `events` | Подпись группы, число строк и число событий в группе. |
| `share` `rate` | Доля строк группы во всей выборке и доля событий внутри группы. |
| `ci_low` `ci_high` | Границы 95%-го интервала Уилсона для доли событий в группе. |
| `curves` | Для непостоянного упорядоченного входа доступны данные ROC и PR в двух направлениях. Для неупорядоченных категорий значение отсутствует. |

### См. также

[visualize](#visualize) · [FeatureReport.plot](#FeatureReport.plot) · [FeatureReport.to_html](#FeatureReport.to_html)

<a id="normalization"></a>

## Как нормировать MI

[К оглавлению](#contents)

Сначала решите, относительно какой неопределённости измерять эффект. Для отбора признаков при фиксированной цели начните с `mi_normalization='target'`. Для сравнения шкал на тех же данных добавьте `mi_report_all=True` и сохраните `columns='all'`.

### Что именно делится

В `mi` и `stats` числитель — взаимная информация в натах после выбранной поправки. В `pair_mi` это положительная часть избытка информации пары. В `unique_mi` и `shapley_mi` — вклад конкретного кандидата в натах. Выбор знаменателя не меняет ни дискретизацию, ни саму поправку на случайную связь.

### Семь шкал

Обозначим `hₓ = H(X|Z)` и `hᵧ = H(Y|Z)`, где Z задаёт условные группы. В таблице ниже приведены делители. При численно нулевом знаменателе балл равен нулю. Значения `mi` и `nmi` сохраняют прежний смысл — исходная MI в натах и её доля от энтропии цели до вычитания ожидания.

### Числовой пример

Предположим, что наблюдаемая MI равна 0,012 ната, ожидаемая случайная MI равна 0,002, а энтропии цели и входа составляют 0,10 и 0,50 ната. Тогда числитель равен 0,010 ната. В режиме `target` балл равен 0,10, в `feature` — 0,02, в `none` — 0,010. Поле `nmi` при этом равно 0,12. Если нужна именно исходная величина 0,012, читайте `mi` или отключите поправку вместе с нормировкой.

### Что меняется при выборе шкалы

При одинаковых строках и общей Z переход от `none` к `target` умножает все вклады на один положительный коэффициент, когда у цели есть остаточная энтропия. Шкалы с энтропией входа могут переставить кандидатов. Пересмотрите `min_score` после смены единиц. Оценка 0,10 по шкале цели не означает рост AP на 10 процентных пунктов.

### Названия в поле metric

У `mi` и `stats` базовые имена — `corrected_nmi` или `nmi` без поправки. У `pair_mi` — `corrected_pair_gain` или `normalized_pair_gain`. У других нормированных шкал к имени добавляется суффикс, например `_geometric`. Для `none` используются `mi_nats` и `pair_gain_nats` с префиксом `corrected_` при включённой поправке. У векторных методов имя состоит из названия метода и режима, например `shapley_mi_target`.

### Пары и наборы

У `pair_mi` в роли входа выступает пара. Все дополнительные оценки вычисляются с выбранным по основной шкале партнёром. У `unique_mi` и `shapley_mi` для отдельных вкладов используется `H(Xⱼ|Z)`, для `joint_score` — энтропия полного вектора `H(X|Z)`. В обоих случаях цель задаёт `H(Y|Z)`.

### Интервалы и пороги

Ранжирование, `selected` и интервал относятся к основному `score`. Дополнительные столбцы `score_*` позволяют сравнить численные шкалы. Они не запускают семь отдельных статистических проверок. Коррекция случайного смещения через `bias_correction` и контроль множественных проверок через `filter_by_q` решают разные задачи.

### Где настройки не действуют

`sklearn_mi`, `mrmr`, `jmi`, `cmim`, `mine`, `masked_mine` и `minerva` сохраняют собственные шкалы. Нормировки не переопределяют корреляции, статистики распределений и метрики модельного прироста, включая `loco`.

### Пример

Используется [таблица из примера](#data).

```python
cfg = ms.Config(bins=8, mi_normalization="geometric", mi_report_all=True)
table = ms.select(df, "fraud", features=new, conditional=["amount"],
                  method="mi", config=cfg)
scales = [name for name in table if name.startswith("score_")]
print(table[["feature", "mi", "nmi", "mi_denominator", "score", *scales]])
np.testing.assert_allclose(table.score, table.score_geometric)
```

### Знаменатели семи шкал

| Имя | Интерпретация |
|---|---|
| `target` | `hᵧ`. Доля от неопределённости цели при заданных условиях. Стандартная шкала. |
| `feature` | `hₓ`. Вклад относительно энтропии входа. Признак с малым разнообразием может получить большое относительное значение. |
| `geometric` | `√(hₓ × hᵧ)`. Симметричная шкала по среднему геометрическому двух энтропий. |
| `arithmetic` | `(hₓ + hᵧ) / 2`. Симметричная шкала по среднему арифметическому двух энтропий. |
| `min` | `min(hₓ, hᵧ)`. Относит информацию к меньшей энтропии. |
| `max` | `max(hₓ, hᵧ)`. Относит информацию к большей энтропии. |
| `none` | `1`. Значение в натах. Вычитание случайного вклада управляется отдельно через `bias_correction`. |

### См. также

[Многомерная взаимная информация](../MULTIVARIATE_MI.md)

[Config](#Config) · [mi](#mi) · [pair_mi](#pair_mi) · [unique_mi](#unique_mi) · [shapley_mi](#shapley_mi) · [Информация набора и вклад каждого входа](#vector_mi) · [report](#report) · [Значимость и интервалы](#inference)

<a id="vector_mi"></a>

## Информация набора и вклад каждого входа

[К оглавлению](#contents)

Для небольшой группы кандидатов разделите три вопроса. Сколько информации даёт вся группа? Что теряется при удалении одной колонки? Как разделить общую информацию между участниками? Первый ответ даёт `joint_mi` в обоих векторных методах. Для остальных используйте соответственно `unique_mi` и `shapley_mi`.

### Что фиксируется

X — весь список `features`, Z — фиксированные условные группы по `conditional` или риску. Состояние X — наблюдаемая комбинация дискретных значений всех кандидатов. `top_k` ограничивает число отобранных строк отчёта, но не уменьшает X до расчёта. Если нужна конкретная коалиция, передайте её через `features`.

### Как получить общую оценку

Поля `joint_mi`, `joint_null_mi`, `joint_score` и `joint_entropy` повторяются для всех строк одного метода. Возьмите первую строку полного отчёта. Суммировать повторённую оценку не нужно. С поправкой числитель равен `joint_mi − joint_null_mi`, без неё — `joint_mi`. Делитель использует энтропии всего X и цели при фиксированной Z.

### Дубли и взаимодействия

В примере ниже две копии одного сигнала. Каждую можно исключить без потери информации, поэтому обе уникальные оценки равны нулю. При точном распределении Шепли каждой достаётся половина совместной информации. Для двух независимых равновероятных битов и их XOR ситуация обратная. У каждого отдельно нулевая MI с целью, но после удаления любого исчезает весь совместный сигнал.

### Какие признаки считаются копиями

Достаточно одинакового разбиения на уровни внутри каждой группы Z. Например, если в одной страте два бинарных кода совпадают, а в другой один код равен единице минус второй, они несут одинаковую условную информацию. В `unique_mi` у обеих копий ставится `redundant=True`. В `shapley_mi` первое имя служит представителем для отбора, у остальных оно записано в `vector_duplicate_of`. При расчёте по выборке порядков приращения копий усредняются в каждом порядке. Даже один порядок даёт равные доли копий.

### Как проверить сумму

Суммируйте `criterion_nats` по всем строкам `shapley_mi`, включая дубли и отклонённые кандидаты. При поправке сумма равна `joint_mi − joint_null_mi`. Без поправки она равна `joint_mi`. Сумму `score` можно сопоставлять с `joint_score` при `target` и `none`. Для отдельных знаменателей такой гарантии нет. Нельзя восстановить общую MI суммированием `unique_mi`.

### Точность и стоимость

Точный расчёт Шепли оценивает коалиции, число которых растёт как 2ᵖ для p кандидатов. Установите `shapley_exact_max=0` для расчёта по случайным порядкам. Приближённый вклад зависит от `random_state` и `shapley_permutations`. Точный расчёт устраняет лишь ошибку усреднения по порядкам. Ошибка из-за конечного числа наблюдений остаётся.

### Признаки разреженности

Смотрите `joint_states` и `singleton_fraction`. Если почти каждая строка имеет собственное сочетание уровней, эмпирическая совместная MI может быть близка к энтропии цели даже для шума. Сократите список до предметно осмысленного блока, уменьшите число интервалов и проверьте выигрыш на независимых строках. Увеличение лимита памяти само по себе статистическую проблему не решает.

### Обозначения тестов

В `p_method` значение `unique_g` указывает на G-тест, `unique_fixed_margins` — на моделирование с фиксированными полями, `unique_degenerate` — на отсутствие информативного сравнения с p-value 1. Для Шепли с несколькими входами имя имеет вид `shapley_endpoints_<первый>_<последний>_bonferroni`. Например, `shapley_endpoints_g_fixed_margins_bonferroni` означает G-тест при добавлении первым и моделирование при добавлении последним. Для одного кандидата применяется та же проверка, что в `unique_mi`.

### Какая неопределённость учитывается

При `p_value=True` в `ci_method` записывается `vector_stratified_absolute_bootstrap`. В каждой повторной выборке сохраняются числа строк внутри (Z, Y), границы дискретизации, исходные поправки и порядки добавления. Поле `resamples` равно `n_bootstrap` даже при аналитическом p-value. Проверка касается исходной зависимости, а интервал описывает выбранную шкалу `score`. Ошибка приближённого интегрирования по порядкам отражается отдельно в `shapley_se`.

### От оценки к решению

Задайте `method=['unique_mi', 'shapley_mi']` в `select` для диагностики и явно передайте нужные методы в `recommend` для проверки итогового набора. Признаки в `conditional` остаются доступными всем сравнениям. Оба алгоритма выполняются на CPU.

### Пример

Используется [таблица из примера](#data).

```python
copies = df.assign(velocity_copy=df["velocity"])
result = ms.select(
    copies, "fraud", features=["velocity", "velocity_copy"],
    method=["unique_mi", "shapley_mi"],
    config=ms.Config(bins=2, mi_normalization="none", bias_correction=False),
)
print(result[["method", "feature", "score", "joint_mi", "selected"]])
unique = result.query("method == 'unique_mi'")
shares = result.query("method == 'shapley_mi'")
joint = shares.joint_mi.iloc[0]
np.testing.assert_allclose(unique.score, 0, atol=1e-12)
np.testing.assert_allclose(shares.score, joint / 2, atol=1e-12)
```

### См. также

[Многомерная взаимная информация](../MULTIVARIATE_MI.md)

[unique_mi](#unique_mi) · [shapley_mi](#shapley_mi) · [pair_mi](#pair_mi) · [Как нормировать MI](#normalization) · [recommend](#recommend) · [report](#report)

<a id="wide_mi"></a>

## Вклад признаков в широкой таблице

[К оглавлению](#contents)

Когда почти каждое сочетание значений встречается один раз, совместная таблица частот мало говорит о переносимости сигнала. Сравните качество после исключения входа на отдельных проверочных строках. В `loco` сокращённая модель обучается с нуля. В `masked_mine` один нейронный критик заранее учится работать с неполным входом.

### Как выбрать проверку

Если важна ожидаемая потеря AP или дополнительная стоимость ошибок после удаления колонки, начните с `loco` на модели, близкой по возможностям к целевой. Для одновременной проверки многих исключений на ускорителе рассмотрите `masked_mine`. При небольшой плотной таблице состояний полезно сопоставить оба результата с дискретной `unique_mi`.

### Что остаётся зафиксированным

Оба метода оценивают Xⱼ при наличии всех других кандидатов. Колонки `conditional` входят в базу. Внешний прогноз `baseline` заменяет эти колонки как вход проверки. Сравнения проводятся на одинаковых проверочных строках для полной и сокращённой версии. Для данных с временной зависимостью задайте `cv` с обучением на прошлом и проверкой на будущем.

### LOCO, добавление и перестановка

В `boost` к базе добавляется один кандидат. В `permutation` уже обученная общая модель получает перемешанный вход. В `loco` сокращённая модель может заново выбрать разбиения и заменить пропавший сигнал коррелирующей колонкой. Заметная перестановочная важность и малый выигрыш LOCO совместимы — текущая модель использует признак, но после переобучения может обойтись без него.

### Когда разность log-loss похожа на информацию

Если обе модели дают истинные условные вероятности, разность ожидаемых логарифмических потерь равна `I(Xⱼ;Y|X₋ⱼ,Z)`. В реальной выборке к ней добавляется разность ошибок приближения условных распределений. Поэтому `delta_logloss` может быть отрицательной. При выборе AP вместо log-loss оценка измеряется в единицах AP.

### Цена переобучения

При p > 1 на каждой части `cv` сравниваются базовый вариант, полная модель и p сокращённых. При p = 1 сокращённый вариант совпадает с базовым. Пустую базу заменяет частота классов в обучении. Общая матрица хранится целиком. Сокращённый вход собирается только для нужных строк обучения или проверки. Для пробного запуска уменьшите `depth`, `iterations` или выберите `loco_model='tree'`. Настройка `repeats` относится к перестановкам и не управляет LOCO.

### Маски на обучении и проверке

В `masked_mine` для p > 1 каждую колонку по отдельности скрывают одинаковое число раз. При четырёх и более кандидатах добавляются случайные взаимодополняющие поднаборы. На проверке каждый кандидат скрывается по очереди. Защищённые входы остаются доступны. Обучаемые веса отбора MINERVA и их штрафы здесь не используются.

### Как выбрать бюджет масок

Для p > 1 число показов каждой одиночной маски за одну обучающую часть равно `max(1, neural_steps * min(p, mask_batch_size) // p)`. Оно отображается в `single_mask_steps`. Например, для 120 входов, 10 шагов и `mask_batch_size=8` каждая маска участвует ровно один раз. Чтобы показать все 120, сеть обрабатывает дополнительные блоки по очереди с накоплением градиента в том же шаге. При 150 шагах будет 10 показов на вход. Для единственного кандидата с защищённой базой её показывают на каждом шаге. При пустой базе опорное значение равно нулю и обучение на пустом входе не требуется.

### Как читать разногласия

Сравнивайте знаки, позиции и `positive_folds`. У `loco` индивидуальный эффект — `delta_logloss`, у `masked_mine` — `masked_delta_nats` до нормирования. Общий эффект всех новых колонок находится в `batch_delta_logloss` и `masked_joint_nats` соответственно. Сумма индивидуальных эффектов может отличаться от общего выигрыша. Перед удалением нескольких взаимозаменяемых колонок проверьте оставшийся набор вместе.

### Границы вывода

Для `loco` положительная оценка отдельного входа возможна даже при отрицательном `batch_delta_logloss`. Автоматический отказ `batch_no_gain` в этом методе не применяется. `masked_mine` оценивает изменение функционала одной сети. Интервалы обоих методов используют зафиксированные проверочные прогнозы. Для оценки повторяемости повторите обучение на других разбиениях, затем сравните итоговый набор на независимом периоде.

### Пример

Используется [таблица из примера](#data).

```python
# Для masked_mine требуется установленный PyTorch.
cfg = ms.Config(
    loco_model="boost", iterations=12, neural_steps=150,
    hidden=16, mask_batch_size=2, neural_batch_size=256,
)
result = ms.select(
    df, "fraud", features=new, conditional=["amount"],
    method=["loco", "masked_mine"], cv=2, config=cfg, device="cpu",
)
for method, table in result.groupby("method"):
    details = (
        ["delta_logloss", "batch_delta_logloss"] if method == "loco"
        else ["masked_delta_nats", "masked_joint_nats", "single_mask_steps"]
    )
    print(method, table[["feature", "score", "positive_folds", *details]])
print(result.pivot(index="feature", columns="method", values="rank"))
```

### См. также

[Вклад признаков в широких таблицах](../WIDE_MI.md)

[loco](#loco) · [masked_mine](#masked_mine) · [permutation](#permutation) · [unique_mi](#unique_mi) · [minerva](#minerva) · [report](#report) · [Значимость и интервалы](#inference) · [recommend](#recommend)

<a id="custom_metrics"></a>

## Пользовательские метрики

[К оглавлению](#contents)

Передайте функцию, если решение зависит от суммы потерь, стоимости проверки, полезности верхней части рейтинга или другой прикладной величины. По умолчанию большая оценка считается лучшей. Для минимизации потерь задайте `greater_is_better=False`.

### Сигнатура функции

Вызов имеет вид `fn(y_true, y_score, *, amount=...)`. Два первых аргумента передаются по позиции. В бинарной задаче `y_true` содержит 0 и 1 с учётом `positive_label`, а `y_score` — одномерные вероятности события. Если ваша функция использует порог, примените его к вероятностям внутри функции.

### Что возвращать

Верните одно конечное вещественное число на оценочную выборку. Допускаются отрицательные значения и шкалы за пределами [0, 1]. Булева метка, массив оценок по строкам, NaN и бесконечность недопустимы. Массив вероятностей доступен только для чтения. Средняя стоимость на операцию сопоставима на окнах разной длины. Суммарная стоимость зависит и от размера окна.

### Какие строки увидит метрика

В `metric_data` ключ задаёт корректное имя аргумента Python, а значение — столбец, Series с совпадающим индексом или одномерный вектор исходной длины. Для NumPy допустим номер столбца. Библиотека выбирает строки синхронно с целями и прогнозами. Пропуски в дополнительных данных передаются как есть. Обработайте их заранее либо внутри функции. Не замыкайте в функции вектор на всю историю. Зафиксированные заранее константы, например стоимость проверки, удобно задавать через `functools.partial` или замыкание.

### Служебные данные и признаки

Столбцы из `metric_data` исключаются из автоматического списка кандидатов при передаче по имени либо как совпадающая Series с тем же именем. У отдельного массива нет привязки к столбцу. Чтобы также оценить служебный столбец, укажите его в `features` явно. Если информация становится известна только после события, используйте её исключительно при оценке качества. В конвейере scikit-learn передавайте имена столбцов через `MIFSiftSelector(options=...)`.

### Три уровня выбора

Для `select` параметр `metric` меняет оценку у `tree`, `boost`, `permutation`, `loco`, `newton`, `catboost` и `catboost_batch`. В `recommend` сравнение наборов задаёт `final_metric`, а `metric` действует на модельные селекторы. У `quick_select` за проверку наборов отвечает `metric`. В `Config.cat_metric` можно отдельно задать функцию для выбора кодировки. Функции одного вызова используют общие `metric_data` и `greater_is_better`.

### Многоклассовая цель

В `select` для `tree`, `boost`, `loco` и `permutation` при K > 2 метки кодируются числами от 0 до K−1 в порядке отсортированных классов. Второй аргумент содержит матрицу вероятностей формы (n, K). Вероятность истинного класса можно получить как `y_score[np.arange(len(y_true)), y_true]`.

### Как читать результат

При стоимости базы 12 и стоимости предложения 8 выигрыш составляет +4. В `select` смотрите `base_custom`, `custom` и `delta_custom`. В `audit` это `baseline`, `score` и `gain` при `metric='custom'`. Направление встроенных строковых критериев фиксировано независимо от `greater_is_better`. Для log-loss меньшее значение всегда лучше.

### Проверка неопределённости

При `p_value=True` парный бутстреп использует одни и те же повторно выбранные строки для обеих сторон сравнения. Интервал относится к выигрышу в исходных единицах функции и не ограничен отрезком [−1, 1]. Подготовьте функцию к повторным вызовам, совпадающим строкам и малым выборкам. Модель при этом остаётся фиксированной.

### Пример

Используется [таблица из примера](#data).

```python
# Условная стоимость одного пропуска и стоимость каждой проверки.
events = df.assign(amount=df["amount"].fillna(0.0))

def mean_cost(y_true, y_score, *, amount):
    review = y_score >= 0.10
    missed = (y_true == 1) & ~review
    return float(np.mean(2.0 * review + amount * missed))

options = dict(metric_data={"amount": "amount"}, greater_is_better=False)
table = ms.select(events, "fraud", method="boost", metric=mean_cost, **options)
print(table[["feature", "base_custom", "custom", "delta_custom"]])

result = ms.quick_select(
    events, "fraud", metric=mean_cost, return_report=True, **options
)
print(result.audit[["metric_name", "baseline", "score", "gain", "decision"]])

# Для модели сравним наборы по стоимости, а отдельные признаки по log-loss.
compare = ms.recommend(
    events, "fraud", method=["mi", "boost"], metric="logloss",
    final_metric=mean_cost, final_model="boost", **options
)
print(compare.overview[["method", "metric_name", "gain"]])
```

### См. также

[select](#select) · [quick_select](#quick_select) · [recommend](#recommend) · [MIFSiftSelector](#MIFSiftSelector) · [Config](#Config) · [report](#report) · [audit](#audit) · [Значимость и интервалы](#inference)

<a id="data"></a>

## Таблица и цель

[К оглавлению](#contents)

Начните с этой воспроизводимой выборки, если хотите выполнять примеры справочника в общей сессии. Данные генерируются локально. Порядок строк в примерах принят за порядок поступления.

### Подготовка примера

```python
import numpy as np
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
new = ["velocity", "channel", "noise"]
```

### Входные данные

Для pandas задавайте имена, для двумерного массива — позиции. Отдельная Series должна совпадать по индексу. При внешнем векторе укажите список входов явно, чтобы случайно не передать в модель копию цели, идентификатор или будущие данные.

### Метки

Допускается от 2 до 128 дискретных классов без пропусков. По умолчанию событием служит вторая из двух отсортированных меток. `quick_select` и `recommend` предназначены для бинарной цели. В каталоге методов отмечены поддерживающие несколько классов.

### Пропуски и шкала

В табличных критериях числа группируются по квантилям, пропуски выделяются отдельно. У прямых метрик используется медиана, в KS пропуски образуют состояние перед остальными числами. Категории не получают искусственный числовой порядок. Общего масштабирования всех столбцов перед отбором нет.

### Категории

Целочисленные коды перечислите в `categorical`. Для моделей с поддержкой кодировок `cat_encoding='auto'` сравнивает варианты внутри обучения. `cat_overrides` закрепляет отдельное решение для указанной колонки. При временной схеме накопительная статистика уровня использует только более ранние строки.

### Пример

```python
cfg = ms.Config(cat_encoding="auto", cat_order="time",
                cat_overrides={"channel": "ordered"})
table = ms.select(df, "fraud", method="boost", config=cfg, cv=2)
print(table[["feature", "kind", "missing_rate", "score"]])
```

### См. также

[select](#select) · [Config](#Config) · [Порядок и разбиения](#time) · [Условный отбор](#baseline)

<a id="time"></a>

## Порядок и разбиения

[К оглавлению](#contents)

Оставьте отдельный будущий период для внешней проверки до того, как приступите к выбору стратегии и параметров.

### Отбор, выбор и контроль

`split` задаётся в абсолютных позициях исходной таблицы. Первая часть строит рейтинги, вторая выбирает предложение, третья оценивает только зафиксированный набор. По умолчанию при временном режиме границы близки к 60% и 80%.

### Время и группы

Сортировку выполняет вызывающий код. Для равных временных отметок продумайте границы заранее. `groups` защищает от попадания одной сущности по обе стороны разбиения. Для сохранения хронологии с группами явно задайте `chronological=True` и совместимые индексы.

### Внутренние проверки

`cv` определяет проверку модельных селекторов внутри этапа отбора. При самостоятельном `select` для временной задачи передайте явный сплиттер, например `TimeSeriesSplit`. В каждой обучающей и проверочной части должны быть все классы. Не подставляйте позиции полного массива внутрь уже вырезанного этапа.

### Пропуск между частями

Если метка становится известна с задержкой, оставьте незадействованные строки между этапами. Даже при правильно разделённых периодах сами признаки должны быть доступны на момент решения.

### Пример

Используется [таблица из примера](#data).

```python
parts = (np.arange(1400), np.arange(1440, 1880), np.arange(1920, len(df)))
r = ms.quick_select(df, "fraud", split=parts, return_report=True)
print(r.audit[["n_screen", "n_tune", "n_scored", "positives"]])
```

### См. также

[quick_select](#quick_select) · [recommend](#recommend) · [audit](#audit)

<a id="baseline"></a>

## Условный отбор

[К оглавлению](#contents)

Укажите существующие входы в `conditional`, новые — в `features`. При переданном внешнем скоре обеспечьте отсутствие утечки в его происхождении.

### Условие в фильтре

`conditioning='joint'` группирует строки по совместному состоянию базы. Если число состояний превышает `max_strata`, режим `auto` может перейти к группам риска. Для внутренней модели риска используется первая проверочная часть, для готового прогноза доступны все его строки. Группировка по риску приближает условие по полному вектору.

### Попарные и прямые методы

В mRMR, JMI и CMIM фиксированные входы становятся первыми опорами. Прямые ROC-AUC, AP и PR-AUC ранжируют исходное значение независимо от других переменных. Для вопроса об улучшении существующей модели подтвердите набор отдельным испытанием.

### Три способа задать базу

Без `baseline` модель строится по условным колонкам внутри обучения. Готовая модель должна принимать передаваемые ей условные входы. Для вектора скоров явно различайте вероятности и логиты. Если внешняя оценка доступна по всем строкам, используйте прогнозы вне обучения либо замороженную модель из прошлого.

### Как читать выигрыш

`gain` сравнивает набор с базой проверяющей модели. При переданном прогнозе дополнительно проверяется `gain_vs_frozen`. Для подтверждённого ответа оба улучшения должны быть положительными.

### Пример

Используется [таблица из примера](#data).

```python
# Пример заранее фиксированной функции, не использующей метки.
base = -4.5 + 0.6 * (np.log(df["amount"].fillna(20)) - 3)
r = ms.recommend(
    df, "fraud", features=new, baseline=base, baseline_kind="logit",
    strategy="conditional_tournament", method=["mi", "anova"],
    top_k=2, final_model="boost", chronological=True,
)
print(r.audit[["gain", "gain_vs_frozen", "decision"]])
```

### См. также

[recommend](#recommend) · [catboost](#catboost) · [mi](#mi) · [Стратегии выбора набора](#strategies)

<a id="strategies"></a>

## Стратегии выбора набора

[К оглавлению](#contents)

Параметр `strategy` задаёт процедуру выбора набора. Параметр `method` в `select` задаёт способ выставления отдельных оценок.

### quick_select · auto

В 0.8.0 порядок пула — `mi`, `anova`, `extra_trees`, `sklearn_mi`, `jmi`, `mrmr`, `hellinger`. При `budget=None` используются все семь. Рейтинги строятся однократно. По одному небольшому бустингу обучается на каждое различающееся предложение. По умолчанию только два дорогих классических селектора ограничены 8192 строками.

### Подтверждение на окнах

При `chronological=True` и `time_windows>1` дополнительные участники `extra_trees` и `sklearn_mi` могут обойти опорное предложение, только если удалось получить хотя бы два окна и ни в одном нет проигрыша относительно него. Иначе они остаются в отчёте с `switch_allowed=False`. При одном запрошенном окне или отключении хронологии такого запрета нет.

### Выбор в auto

Лучший непустой набор среди `mi`, `anova`, `jmi`, `mrmr` и `hellinger` становится ориентиром `reference_method`. У `extra_trees` и `sklearn_mi` из прироста вычитается одна парная стандартная ошибка разности выбранной метрики с ориентиром. Для неё требуются 2–5 блоков с не менее чем пятью наблюдениями каждого класса в блоке. При недостатке данных поправка равна нулю. Проверьте `switch_se`, `switch_blocks` и `penalized_gain` в сравнении участников.

### quick_select · tournament и search

В режиме `tournament` пул 0.7 состоит из `mi`, `anova`, `jmi`, `mrmr`, `hellinger`, `raw_ap`. При `budget=None` берутся первые пять. Режим `search` использует `mi`, `hellinger`, `raw_ap` и `anova`. Качество быстрой проверки оценивается по выбранной метрике, по умолчанию AP.

### recommend · search

Включены `mi`, `raw_ap`, `newton`, `anova`, `jmi`, `sklearn_mi` и `extra_trees`. Сравнение предложений дополняется локальными изменениями набора и проверками исключения. `min_gain` задаёт штраф на одну колонку при выборе.

### recommend · tournament

По умолчанию соревнуются `mi`, `mrmr`, `jmi`, `anova`, `sklearn_mi` и `extra_trees`. На последовательных окнах методы заново получают доступ к растущей истории. Более поздние окна имеют больший вес. `elimination=True` позволяет досрочно исключать отстающие методы.

### recommend · conditional_tournament

По умолчанию сравниваются `mi`, `jmi`, `cmim`, `anova`, `extra_trees` и `newton`. Нужна база. Проверяются префиксы рейтинга. Внешний прогноз сравнивается с уточнённой базой, учитывается более сильный ориентир.

### Что нельзя заключить

Победа в турнире не доказывает глобальную оптимальность или статистическое превосходство. Сравнивайте процедуры по будущим периодам с одинаковой проверяющей моделью и одинаковым ограничением на число признаков.

### Пример

Используется [таблица из примера](#data).

```python
r = ms.recommend(df, "fraud", strategy="tournament",
                 method=["mi", "anova", "jmi"], elimination=True,
                 time_windows=2, top_k=2, final_model="boost")
print(r.overview[["method", "gain", "winner", "eliminated"]])
```

### См. также

[quick_select](#quick_select) · [recommend](#recommend) · [overview](#overview) · [search](#search) · [audit](#audit)

<a id="inference"></a>

## Значимость и интервалы

[К оглавлению](#contents)

Включите `p_value=True` для дополнительной статистики. При необходимости отдельно задайте `filter_by_q=True`. Сначала сопоставьте размер эффекта с задачей, затем оцените неопределённость.

### Что является единицей проверки

В отчёте селектора проверяется одна колонка в шкале его критерия. В `audit` проверяется единственное зафиксированное предложение. Для модельного прироста положительная сторона проверяется односторонне, интервалы при этом двусторонние.

### Множественные проверки

Коррекция BH либо BY выполняется по пригодным p-value внутри метода. Это не единая гарантия для всех экспериментов, адаптивного пути отбора и сравнения стратегий. У прямых метрик дополнительно учитывается выбор знака, у парной MI — выбор партнёра.

### Имитационные проверки

Значение `n_bootstrap` влияет только на ветки с моделированием. Например, при 999 повторах разрешение теста с добавлением единицы составляет 0,001. Подбирайте число повторов с учётом размеров семейства. Недоступный интервал не означает нулевой эффект.

### Зависимые наблюдения

Для проверочных прогнозов при наличии групп или повторно оценённых строк предусмотрено согласованное повторное взятие единиц. Фильтры и прямые метрики предполагают независимость строк. Передача `groups` сама по себе не превращает их проверку в кластерную.

### Ограничения интервала

Обычный интервал относится к одной оценке. При модельной проверке прогнозы фиксированы, новое обучение в каждом повторе не выполняется. Интервалы в профиле частот используют собственный уровень 95%.

### Пример

Используется [таблица из примера](#data).

```python
r = ms.select(
    df, "fraud", method=["mi", "raw_roc_auc"], p_value=True,
    confidence_level=0.95, filter_by_q=True, alpha=0.05, config=ms.Config(fdr="bh")
)
print(r[["method", "feature", "score", "ci_low", "ci_high", "q_value", "reason"]])
```

### См. также

[select](#select) · [report](#report) · [audit](#audit) · [pair_mi](#pair_mi) · [raw_ap](#raw_ap)

<a id="compute"></a>

## Устройства и ограничения

[К оглавлению](#contents)

Для базового CPU-режима достаточно основной установки. Для PyTorch, CatBoost, графиков, S3 и Parquet есть отдельные дополнения.

### Установка из исходников

В каталоге проекта выполните `python -m pip install .`. Для дополнительных возможностей используйте `python -m pip install '.[all]'` либо выберите `torch`, `catboost`, `viz` или `io`. Для работы нужен Python 3.10 или новее.

### Автоматический выбор

`device='auto'` использует доступные PyTorch CUDA-устройства, затем при поддержке MPS и CPU. CatBoost определяет доступность CUDA собственным механизмом. При автоматическом выборе на macOS он использует CPU. Для вычислений scikit-learn сохраняется CPU.

### Границы ускорения

Ускоряются поддерживаемые вычислительные ядра. Сортировки, статистические проверки, обработка категорий и части подготовки данных могут оставаться на CPU. Доступность нескольких устройств не означает линейного ускорения. Используйте `device_info` и сверяйте фактические поля отчёта.

### Память

При обычном `select` учитывайте память под таблицу и промежуточные массивы. Для статистик по частям передайте `BatchSource` в `select_stream`. В `Config` размеры промежуточных пакетов задают `row_batch_size` и `feature_batch_size`. `classic_max_rows` ограничивает два отдельных метода. `max_rows` в быстром режиме ограничивает число строк после разбиения. Для парной MI проверяйте число пар и отдельный лимит памяти.

### Границы API

Публичный отбор предназначен для классификации. Для чтения из файлов и S3 предусмотрены `select_stream`, `auto_select`, `AutoSelector.fit` и `AutoSelector.transform_batches`. Регрессия, произвольные пользовательские веса наблюдений и передача внешней модели через `final_model` не поддерживаются. Модель в `baseline` задаёт стартовый прогноз.

### Пример

Используется [таблица из примера](#data).

```python
print(ms.device_info("auto"))
r = ms.select(df, "fraud", method=["mi", "anova"], device="auto")
print(r[["method", "device", "device_ids", "gpu_count"]].drop_duplicates())
```

### См. также

[resource_info](#resource_info) · [device_info](#device_info) · [Потоковая обработка](#streaming) · [S3 · подключение и авторизация](#s3) · [Config](#Config) · [METHODS](#METHODS)
