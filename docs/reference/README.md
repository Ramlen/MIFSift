# Справочник MIFSift

[Справочник для GitHub](API.md) · [Автономный HTML](index.html)

| Задача | Пример в справочнике | Подробное руководство |
|---|---|---|
| Проверить сокращение на своей модели | [reduction_path](API.md#reduction_path) · [ReductionSelector](API.md#ReductionSelector) | [Как выбрать ширину](../REDUCTION.md) |
| Проверить поля и применить формулы без повторного отбора | [validate_input](API.md#AutoSelector.validate_input) · [FeaturePlan](API.md#FeaturePlan) | [Перенос в пайплайн](../PRODUCTION.md) |
| Придать больший вес недавним событиям | [DecayFeatures](API.md#DecayFeatures) | [Видимость и порции](../DECAY.md) |
| Распределить ограниченную очередь | [allocate_alerts](API.md#allocate_alerts) | [Лимиты и цены](../COSTS.md) |
| Рассчитать статистики по всей таблице | [Потоковая обработка](API.md#streaming) · [select_stream](API.md#select_stream) | [Проходы, калибровка и память](../STREAMING.md) |
| Подключиться к S3 через роль, профиль AWS или собственный клиент | [S3 и авторизация](API.md#s3) · [BatchSource](API.md#BatchSource) | [Настройка S3](../S3.md) · [Форматы файлов](../SOURCES.md) |
| Применить формулы к новым порциям | [transform_batches](API.md#AutoSelector.transform_batches) · [checkpoint_status](API.md#AutoSelector.checkpoint_status) | [Контрольные точки](../CHECKPOINTS.md) |
| Выбрать набор под лимит FPR и цель полноты | [OperatingPolicy](API.md#OperatingPolicy) · [auto_select](API.md#auto_select) | [Авторежим](../AUTO.md) |
| Подобрать порог и оценить экономию | [optimize_cutoff](API.md#optimize_cutoff) · [decision_cost](API.md#decision_cost) | [Стоимость решений](../COSTS.md) |
| Проверить причины нарушения FPR и полноты | [diagnose_drift](API.md#diagnose_drift) | [Диагностика дрейфа](../MONITOR.md) |
| Обновить порог и проверить FPR и полноту по времени | [adaptive_cutoff](API.md#adaptive_cutoff) · [audit_cutoff](API.md#audit_cutoff) | [Калибровка по расписанию](../ADAPTIVE.md) |

В автономном HTML откройте `#streaming` или `#s3`. Пример потоковой обработки использует временные файлы CSV. В разделе S3 показана функция для своего хранилища. Проверка справочника запускает её с имитацией ответов S3, поэтому облачные учётные данные не требуются.

[Единые отсечки](API.md#as_of_split) · [Интервалы](API.md#TemporalFeatures) · [Эмбеддинги](API.md#EmbeddingFeatures) · [Соседи](API.md#HistoricalNeighbors) · [Целевые доли](API.md#prior_information) · [Перестановки событий](API.md#event_tests) · [Потеря информации](API.md#information_loss) · [Малый FPR](API.md#low_fpr)

[Ресурсы процесса](API.md#resource_info)

[Автоматический отбор](API.md#auto_select) · [Pipeline](API.md#AutoSelector) · [Состояния](API.md#discover_states) · [Графы](API.md#discover_graphs) · [Стоимость](../COST_SEARCH.md)

[Быстрый отбор](API.md#quick_select) · [Готовые признаки](API.md#select) · [Каталог методов](API.md#METHODS) · [Проверка набора](API.md#recommend) · [Отбор в Pipeline](API.md#MIFSiftSelector)

[Поиск правил](API.md#discover_rules) · [Экспорт SQL](API.md#RuleSelector.to_sql) · [Цепочки и интервалы](API.md#discover_sequences) · [Перенос на новые данные](API.md#PatternSelector.transform)

[Отбор по истории](API.md#select_sequences) · [Форматы данных](API.md#sequence_data) · [Окна и агрегаты](API.md#sequence_features) · [Прошлые метки](API.md#transfer_entropy) · [Проверка набора](API.md#sequence_validation) · [Выходные поля](API.md#sequence_report) · [Применение к новым данным](API.md#SequenceSelector)

[История по категориям](API.md#segments) · [Текущий ключ](API.md#same_as_current) · [Два способа задать окно](API.md#segment_window)

[Семь шкал MI](API.md#normalization) · [Совместная информация и вклад каждого признака](API.md#vector_mi) · [Уникальный вклад](API.md#unique_mi) · [Значения Шепли](API.md#shapley_mi)

[Вклад в широкой таблице](API.md#wide_mi) · [LOCO с переобучением](API.md#loco) · [MINE с маскированием](API.md#masked_mine)

В [разделе о пользовательских метриках](API.md#custom_metrics) есть пример оценки стоимости пропущенных событий и ручных проверок. В HTML перейдите к `#custom_metrics` либо найдите `metric_data`.

В разделе о совместной информации показано, как проверить сумму вкладов в натах. Встроенная проверка примеров сопоставляет все семь нормировок с `score` и проверяет равные доли у признаков с разной перекодировкой по стратам.

Для работы без сети откройте `docs/reference/index.html` из архива исходников в браузере.

Поиск принимает имя из кода, например `ms.select_sequences()`, и точный адрес параметра, например `SequenceSelector.transform.context`. По запросу «сегменты» откроется руководство с примерами для категорий.

В версии для GitHub и в автономном HTML используются одни и те же описания и исполняемые примеры. Заголовки страниц, ссылки и строки параметров HTML доступны по адресам вида `#quick_select` и `#Config--classic_max_rows`. Клавиша `/` открывает поиск, стрелки перемещают выбор, Enter открывает найденное, Esc закрывает выдачу. Кнопка копирования выделяет текст для ручного копирования, если браузер запрещает доступ к буферу обмена.

[Турнир генераторов](../FAMILIES.md) · [Нижняя граница потери информации](../CERTIFICATE.md) · [Контроль FPR](../FPR.md)

## Сборка

Выполните из корня репозитория в окружении с установленными основными зависимостями MIFSift. Генератор не требует Sphinx, сетевых ресурсов и дополнительных библиотек.

```sh
PYTHONPATH=src python docs/reference/build.py --output docs/reference/index.html
```

Команда обновляет `docs/reference/API.md` и записывает указанный HTML. Без `--output` обновляется только Markdown. Откройте HTML как локальный файл, сервер не требуется. Без JavaScript весь текст остаётся доступен как одна длинная страница.

## Проверки

```sh
PYTHONPATH=src python docs/reference/build.py --check
PYTHONPATH=src python docs/reference/build.py --check --output docs/reference/index.html
```

Генератор сверяет публичные объекты, методы классов, параметры, поля Config, состав METHODS, перечень агрегатов истории, синтаксис примеров и внутренние ссылки. В режиме `--check` он дополнительно сравнивает содержимое файлов с текущей сборкой без записи. Сигнатуры наследуемых методов зависят от версии scikit-learn. Для побайтового сравнения используйте одинаковое окружение.

Для полного прогона примеров установите проект с дополнениями `python -m pip install '.[all]'`. Проверка выполняет примеры в отдельном временном каталоге, запускает все селекторы с включённым расчётом p-value, затем сверяет полученные поля отчётов в нескольких режимах. Дополнительно проверяются направление функции потерь, выравнивание служебных данных, многоклассовая метрика и вызов через `MIFSiftSelector`. Уменьшенные бюджеты моделирования нужны только для проверки интерфейсов.

Для последовательностей проверяются границы времени событий и доступности меток, одни и те же операции в двух форматах, сохранение категорий после обучения и числовой пример с двумя правилами выбора окна.

```sh
MPLBACKEND=Agg PYTHONPATH=src python docs/reference/verify.py
```

## Обновление

| Файлы | Что редактировать |
| --- | --- |
| `advanced.py` | Калибровка и диагностика порогов, стоимость решений, временные разбиения и статистические проверки |
| `automatic.py`, `intelligence.py` | Авторежим, стоимость, графы, модели состояний и их трансформеры |
| `catalog.py`, `pipeline.py` | Объекты API, примеры, обёртку scikit-learn |
| `history.py` | Журнал событий, массивы, доступность меток, окна, статистики и трансформер последовательностей |
| `parameters.py`, `settings.py` | Типы и смысл аргументов, описание настроек Config |
| `methods.py` | Формулы, условия, ограничения и примеры селекторов |
| `guides.py`, `reports.py` | Общие сценарии и словари полей результата |
| `pages.py`, `build.py` | Сверку с импортированным API и генерацию обеих версий |
| `reference.css`, `reference.js` | Навигацию, поиск и оформление автономного файла |

После правок пересоберите `API.md` и `index.html`. Ручные изменения сгенерированных файлов при следующей сборке будут заменены.
