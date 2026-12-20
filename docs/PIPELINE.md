# Отбор признаков внутри scikit-learn Pipeline

[Исполняемый пример](../examples/pipeline.py) · [Быстрый режим](QUICK.md) · [Сравнение наборов](RECOMMEND.md)

Поместите `MIFSiftSelector` в начало `Pipeline` и передайте в кросс-валидацию весь конвейер. Тогда в каждом фолде селектор увидит только обучающие строки и их метки. Если сначала подобрать столбцы на всей таблице, в выборе уже будут участвовать метки контрольного периода. Этот вид утечки описан в [руководстве scikit-learn](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).

## Пример на данных, упорядоченных по времени

Пусть `X` — числовой DataFrame до момента события, `y` — отдельный вектор меток. Поле `old_score` уже доступно модели. Хотим добавить не более двух новых признаков и оценить Average Precision на следующих периодах.

```python
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from mifsift import MIFSiftSelector

pipe = Pipeline([
    ("screen", MIFSiftSelector(
        method=["mi", "anova"], conditional=["old_score"], top_k=2,
    )),
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
    ("model", LogisticRegression()),
])

result = cross_validate(
    pipe, X, y, scoring="average_precision",
    cv=TimeSeriesSplit(n_splits=3, gap=20),
    return_estimator=True, error_score="raise",
)
for fitted, ap in zip(result["estimator"], result["test_score"]):
    screen = fitted.named_steps["screen"]
    print(ap, screen.selected_features_)

pipe.fit(X, y)
screen = pipe.named_steps["screen"]
print(screen.get_feature_names_out())
print(screen.report_[["method", "feature", "rank", "combined_rank", "selected"]])
```

Для воспроизведения запустите `PYTHONPATH=src python examples/pipeline.py` из корня проекта. Скрипт создаёт синтетические данные. На трёх проверочных периодах получились AP 0,3952, 0,2961 и 0,3707. Во всех трёх фолдах селектор выбрал `velocity` и `amount` именно в таком порядке. После обучения на всех строках модель получила столбцы `old_score`, `amount`, `velocity` в порядке исходной таблицы.

Зазор `gap=20` в примере измеряется строками. Выберите его с учётом задержки появления метки и исключите пересечение связанных событий между частями. Внутренний `cv` селектора задаётся отдельно и относится только к обучающей части текущего внешнего фолда.

## Как выбирается набор

| Параметр | Поведение |
|---|---|
| `mode="select"` | По умолчанию вызывается `select(method="mi")`. Для одного метода берутся строки с `selected=True` в порядке рейтинга. Для списка методов поддержанные хотя бы одним методом кандидаты упорядочиваются по `combined_rank`, повторы удаляются и применяется общий лимит |
| `mode="quick"` | Используется `quick_select(return_report=True)`. Набор методов и конфигурацию задаёт быстрый режим, поэтому оставьте `method=None` и `config=None` |
| `mode="recommend"` | Вызывается `recommend`. При `method=None` применяются его стандартные методы. Пример настроек — `options={"strategy": "tournament", "final_model": "boost"}` |
| `top_k=5` | Верхняя граница числа **новых** столбцов. В режиме `select` значение `None` снимает лимит. При нескольких методах лимит действует и внутри каждого из них, и при объединении |
| `features=None` | Все незарезервированные кандидаты. Лучше ограничить список явно, если в таблице есть служебные поля |
| `conditional=None`, `keep_conditional=True` | Отбор учитывает имеющиеся признаки в соответствии с выбранным методом. Защищённые столбцы проходят в выход сверх лимита. При `keep_conditional=False` они участвуют только в оценке. Прямые одномерные метрики остаются безусловными |
| `categorical`, `positive_label`, `device`, `random_state`, `config` | Передаются выбранному методу. По умолчанию устройство выбирается автоматически, начальное состояние равно 42 |
| `options=None` | Словарь дополнительных параметров выбранного режима, например `{"p_value": True, "filter_by_q": True}`. Параметры конструктора, `data`, `target`, `baseline`, `groups`, `columns`, `selected_only` и `return_report` здесь зарезервированы |

Быстрый режим и `recommend` применяют именно `recommendation_.features_to_add`. Это учитывает отказ на внутреннем контроле. При отборе с нуля политика `on_failure="warn"` может вернуть предварительный набор с предупреждением. Для обязательного подтверждения задайте `options={"on_failure": "reject"}`. Если итоговый набор пуст и нет защищённых столбцов на выходе, `transform` предупреждает и возвращает таблицу с нулём столбцов. Большинство классификаторов в такой ситуации не смогут обучиться.

## Что сохраняется после fit

| Поле или метод | Результат |
|---|---|
| `selected_features_` | Только принятые новые признаки в порядке рейтинга или рекомендации |
| `report_` | Полная таблица скрининга. Поле `selected` относится к отдельному методу и может отличаться от итоговой маски |
| `recommendation_` | Объект `Recommendation` с `audit`, `ranking`, `overview` и историей поиска. Для `mode="select"` равен `None` |
| `get_support()`, `get_support(indices=True)` | Булева маска или позиции **всех** проходящих столбцов, включая сохранённые `conditional` |
| `n_features_in_`, `feature_names_in_` | Ширина входа и исходные имена, если они все строковые |
| `get_feature_names_out()` | Имена столбцов на выходе. При отсутствии строковых имён scikit-learn использует `x0`, `x1` и т. д. Для массивов можно передать свои имена всех исходных столбцов в `input_features` |

Для pandas указывайте метки столбцов, для NumPy — целочисленные позиции с нуля. По умолчанию `transform(X)` возвращает тот же вид данных в исходном порядке столбцов и сохраняет индекс DataFrame. Для массива доступен `set_output(transform="pandas")`. При последующем вызове нужны тот же вид входа, ширина, порядок и имена столбцов, что и при обучении. Для массива перестановку столбцов без изменения ширины обнаружить невозможно.

Кодирование категорий, заполнение пропусков и нормализация внутри методов нужны только для оценки. `transform` передаёт исходные значения. Если модель не принимает категории, поместите за селектором `ColumnTransformer` с выбором столбцов по типу и подходящим кодировщиком. Подбирайте параметры через `GridSearchCV` по именам шагов, например `{"screen__top_k": [2, 5], "screen__method": ["mi", "anova"]}`. Для честной оценки после подбора оставьте отдельный контрольный период.

## Внешние скоры и группы

Передавайте `baseline` и `groups` в `fit`, чтобы scikit-learn мог разделить векторы вместе с обучающими строками. При обычной передаче параметров в `Pipeline` используйте имя шага.

```python
pipe.fit(X, y, screen__baseline=logits, screen__groups=customer_ids)
```

Для `cross_validate` передайте их через `params={"screen__baseline": logits, "screen__groups": customer_ids}`. Если включена [маршрутизация метаданных scikit-learn](https://scikit-learn.org/stable/metadata_routing.html), задайте `pipe.named_steps["screen"].set_fit_request(baseline=True, groups=True)` и используйте ключи `baseline` и `groups` без префикса. Внешнее разделение по группам требует соответствующего сплиттера, например `GroupKFold`. Сам факт передачи групп селектору не задаёт правила внешней проверки.

Для вероятностей задайте `options={"baseline_kind": "probability"}`. При указании имени колонки `baseline` или `groups` она исключается из автоматических кандидатов. Чтобы передать существующий скор следующему шагу модели, явно включите его в `conditional` и сохраните `keep_conditional=True`. Для pandas индексы передаваемых векторов Series должны совпадать с индексом `X`, включая порядок.

Заранее рассчитанный скор должен быть доступен без меток проверочных строк. Не обучайте его источник на всём наборе до кросс-валидации. Модель, обученная на независимой истории, может использоваться как фиксированный бейзлайн. Если обучение источника требуется внутри каждого внешнего фолда, выполняйте его на соответствующей истории отдельно. Селектор не переобучает переданную готовую модель.
