"""Standalone examples for bounded input, inference and read-only object storage."""

GROUP = "Потоковая обработка и S3"
API_KEYS = {"BatchSource", "select_stream", "resource_info", "STREAM_METHODS"}

PAGES = {
    "binned_methods": (
        "Ранжирование в потоке",
        "Для чисел и упорядоченных кодов доступны binned_roc_auc, binned_ap, binned_pr_auc, binned_ks, binned_cvm и binned_xi. Достаточно таблиц частот по уровням и классам.",
        [
            (
                "Точный порядок",
                "Если источник уже хранит упорядоченные коды uint8, задайте discrete=True. Все значения от 0 до 255 считаются наблюдениями. Коды номинальных категорий пометьте в categorical, чтобы избежать произвольного ранжирования.",
            ),
            (
                "Порядок интервалов",
                "Для обычных чисел границы фиксируются по префиксу fit_rows. Все пропуски предшествуют числам. Таблица оценивает порядок полученных групп и может потерять сигнал внутри группы. Сверяйте с raw_ap на подходящей выборке с исходной точностью.",
            ),
            (
                "Условие и направления",
                "ROC-AUC, AP и PR-AUC измеряют прямую маргинальную связь каждый в двух направлениях. KS, CvM и ξ учитывают смешанные страты при наличии conditional. Проверяйте representation и n_scored.",
            ),
        ],
        """import mifsift as ms
import pandas as pd

x = pd.DataFrame({"score": [2, 1, 0, 2, 1, 0], "y": [1, 0, 0, 1, 1, 0]}, dtype="uint8")
stream = lambda: iter([x[:2], x[2:]])
r = ms.select_stream(stream, "y", method=["binned_ap", "binned_cvm"],
                     discrete=True, batch_size=2)
print(r[["method", "representation", "score", "n_scored"]])
assert r.attrs["mifsift"]["passes"] == 1""",
        "streaming STREAM_METHODS raw_ap ks xi",
    ),
    "streaming": (
        "Потоковая обработка",
        "Для рейтинга готовых колонок используйте `select_stream`. Для выбора и генерации признаков обучите `AutoSelector`. Чтобы применять уже выбранные формулы порциями, вызовите `transform_batches`.",
        [
            (
                "Оценить все строки",
                "Укажите обучающий период с доступными метками. `select_stream` объединяет частоты и моменты по порциям, а затем рассчитывает общие оценки. Сравнивайте `rank` внутри метода. Поле `selected` учитывает порог и `top_k`. Качество модели на следующем периоде проверяется отдельно.",
            ),
            (
                "Разделить чтение и вычисления",
                "В `BatchSource` параметр `batch_size` ограничивает число строк в порции файла. В `select_stream` он ограничивает размер внутренней части. Параметр `fit_rows` задаёт, сколько первых строк можно взять для границ числовых групп, медиан и словарей категорий. Эти строки тоже участвуют в оценке. Для готовых уровней `uint8` задайте `discrete=True`.",
            ),
            (
                "Спланировать повторные проходы",
                "Несколько обычных статистик делят один проход по признакам. Для `mrmr` укажите `top_k` и оставьте `max_passes` не меньше `1 + число условных полей + top_k`. Каждый проход заново открывает источник. Передавайте сам `BatchSource` или функцию без аргументов, которая каждый раз возвращает порции в том же порядке. В `report.attrs['mifsift']` смотрите `n_rows`, `fit_rows` и `passes`.",
            ),
            (
                "Обучить и применить",
                "При `fit` из `BatchSource` столбцы фиксированной ширины NumPy временно хранятся на локальном диске. Строковые, составные и расширенные типы pandas должны помещаться в память. Число записанных байтов доступно в `sample_['staged_bytes']`. Для журнала передавайте события от старых к новым. Применяйте обученную модель ко всему следующему периоду одним вызовом `transform_batches`, чтобы сохранить историю между порциями.",
            ),
            (
                "Продолжить после остановки",
                "В `transform_batches` укажите путь к локальной базе SQLite через `checkpoint`. После прерывания прочитайте `model.checkpoint_status(path)`. Поле `rows` показывает обработанное начало, `completed` — исчерпан ли вход. Передайте той же модели остаток данных, тот же путь и `resume=True`. Контрольная точка обновляется перед выдачей порции. Отдельно проверяйте, что последняя порция записана получателем.",
            ),
            (
                "Повторить пример локально",
                "В примере первые 1 600 строк содержат разметку, последние 400 используются только для применения. Рейтинг и авторежим показаны как два самостоятельных сценария на одном источнике. Подставьте свои пути вместо временных CSV. Для рабочей обработки передавайте каждую выходную порцию модели или сохраняйте её отдельно.",
            ),
        ],
        """from pathlib import Path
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
    assert count == 400""",
        "select_stream BatchSource auto_select AutoSelector.transform_batches AutoSelector.checkpoint_status resource_info s3",
    ),
    "s3": (
        "S3 · подключение и авторизация",
        "Установите `python -m pip install 'mifsift[io]'`. Укажите путь к одному объекту вида `s3://bucket/key`. `BatchSource` читает CSV, CSV.gz и Parquet. Подключение происходит при первом чтении. Библиотека не записывает данные в S3.",
        [
            (
                "Роль среды выполнения",
                "Если процессу уже назначена роль с правами чтения, передайте путь в `ms.BatchSource(uri)`. При чтении MIFSift создаст `boto3.client('s3')`. Клиент использует стандартную цепочку поставщиков учётных данных AWS. Проверьте, что её не переопределяют устаревшие переменные окружения. Храните секреты вне кода и URI.",
            ),
            (
                "Именованный профиль и SSO",
                "Для AWS IAM Identity Center один раз настройте профиль командой `aws configure sso --profile analytics` в AWS CLI v2. Перед работой войдите через `aws sso login --profile analytics`. Подставьте имя своего профиля вместо `analytics`. В Python передайте клиент `boto3.Session(profile_name='analytics').client('s3')` через `client=`. Для стандартного клиента можно установить `AWS_PROFILE` до запуска Python.",
            ),
            (
                "Временные ключи",
                "Чтобы использовать переменные окружения, передайте процессу `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` и `AWS_SESSION_TOKEN` из одного временного сеанса. Для региона бакета используйте `AWS_DEFAULT_REGION`. Ключи, переданные статически, сами не продлеваются. Для длительных многопроходных расчётов удобен профиль с настроенным AssumeRole.",
            ),
            (
                "Свой адрес хранилища",
                "Для S3-совместимого сервиса создайте клиент с `endpoint_url` и регионом, который указывает провайдер. В `BatchSource` передайте клиент и путь `s3://…` раздельно. Для собственного центра сертификации задайте `AWS_CA_BUNDLE`. Для чтения Parquet клиенту нужны диапазонные запросы `Range` с корректным `ContentRange`.",
            ),
            (
                "Права и повторное чтение",
                "Для обычного бакета Amazon S3 проверьте `s3:GetObject` на нужный объект. Клиент вызывает `head_object` и `get_object` без перечисления ключей. При ошибке 403 проверьте также точность пути. Метаданные первого чтения фиксируют ETag, размер и VersionId при наличии. Если объект изменился, возможна ошибка 412 при `IfMatch` или отказ при новом проходе. Для нового снимка создайте новый источник и повторите расчёт целиком.",
            ),
            (
                "Проверить доступ до отбора",
                "Откройте одну порцию через `with closing(iter(train)) as parts:` из `contextlib` и проверьте `next(parts).dtypes`. При `NoCredentialsError` проверьте профиль и окружение. При `ExpiredToken` обновите сеанс. Если отсутствует `ETag`, уточните совместимость хранилища с условным чтением. Для следующего прохода передавайте сам источник `train`.",
            ),
            (
                "Запустить на своём файле",
                "Пример рассчитан на колонки `amount`, `channel` и `fraud`. Определение функции работает без сети. Чтобы прочитать свой объект, замените демонстрационный путь и раскомментируйте один из вызовов.",
            ),
        ],
        """import boto3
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
# print(report[["method", "feature", "rank", "score"]])""",
        "BatchSource streaming select_stream AutoSelector.transform_batches",
    ),
}
