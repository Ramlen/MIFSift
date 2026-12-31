# Подготовка выпуска

Версия определяется в `src/mifsift/__init__.py`. Метаданные находятся в `pyproject.toml`, текст карточки проекта — в `PYPI.md`. Русское руководство, подробные материалы, тесты, примеры и бенчмарк входят в исходный дистрибутив. Wheel содержит пакет, метаданные и MIT. В метаданных автор указан как `Ramlen`, в `LICENSE` — `Copyright (c) 2026 Ramlen`.

## Локальная проверка

Запускайте команды в отдельном виртуальном окружении из чистой копии проекта, без старого каталога `dist`. Для проверки необязательных зависимостей можно отдельно поставить минимальный набор.

```bash
python -m pip install -U build twine
python -m pip install -e ".[all,dev]"
python -m pytest -q -W error
python -m ruff check src tests examples benchmarks docs/reference
python -m ruff format --check src tests examples benchmarks docs/reference
python docs/reference/build.py --check --output docs/reference/index.html
python docs/reference/verify.py
python examples/vector_mi.py
python examples/wide_mi.py
python examples/sequences.py
python examples/segments.py
python examples/encoders.py
python examples/visual.py
python examples/production.py
python -m build
python -m twine check --strict dist/*
python -I examples/wheel_smoke.py dist/*.whl
```

В новом окружении установите wheel, перейдите за пределы исходников и проверьте импорт, `device_info()` и пример из `PYPI.md`. Второе окружение можно использовать для установки архива `.tar.gz`. Сравните `mifsift.__version__` с `importlib.metadata.version("mifsift")`.

Аппаратные тесты пропускаются, если соответствующие устройства недоступны. На подходящей машине запустите `python -m pytest tests/test_accelerators.py -v`. Сравните `python benchmarks/large_mi.py --device cpu --repeat 3` с `--device auto` и при необходимости с `--device cuda:0`. Проверяйте совпадение оценок и число задействованных устройств. Скорость не гарантирована.

## Выпуск из GitHub

`.github/workflows/ci.yml` проверяет установку и тесты на Python 3.10, 3.12 и 3.13. `.github/workflows/publish.yml` реагирует на публикацию GitHub Release. Отправка обычного коммита, тега или сохранение черновика не запускают загрузку пакета. Публикация предварительного выпуска с совпадающим тегом тоже запускает процесс.

1. Проверьте версию, историю изменений, лицензию и ссылки в `[project.urls]` на [Ramlen/MIFSift](https://github.com/Ramlen/MIFSift).
2. Проверьте в GitHub [окружение](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments) `pypi`. Если настройки репозитория позволяют, ограничьте выпуск тегами `v*` и включите подтверждение для публикации.
3. Для первой публикации в [настройках PyPI](https://pypi.org/manage/account/publishing/) добавьте ожидающего издателя GitHub Actions для проекта `mifsift`. Укажите владельца `Ramlen`, репозиторий `MIFSift`, имя файла `publish.yml` без пути и окружение `pypi`. Для существующего проекта используется его раздел Publishing. Ожидающий издатель не резервирует имя. См. [руководство PyPI для нового проекта](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/).
4. Проверьте CI на коммите выпуска. После разрешения на публикацию выпустите GitHub Release с тегом `v<версия>`, совпадающим с номером пакета после префикса `v`. После прохождения тестов сборка проверяет соответствие тега метаданным и составу дистрибутивов. Право выдачи краткоживущего токена есть только у задания загрузки, которое получает уже собранные файлы. Секреты PyPI в репозитории не нужны.
5. После публикации проверьте доступность и хеши обоих файлов на PyPI и установку конкретной версии в новом окружении. Если файл уже опубликован, изменённый пакет выпускайте с новым номером.

## Сайт документации

До публикации выполните [локальную проверку сайта](https://github.com/Ramlen/MIFSift/blob/main/website/README.md), включая интерактивное сравнение. Обычная проверка на Python 3.12 в CI выполняет её до сборки дистрибутивов для публикации. Демонстрационные ноутбуки сохраняют версии, на которых они выполнены.

После успешной загрузки релиза на PyPI процесс [Documentation](https://github.com/Ramlen/MIFSift/actions/workflows/docs.yml) собирает [сайт](https://ramlen.github.io/MIFSift/) из того же коммита. Проверьте номер версии и коммит в [version.json](https://ramlen.github.io/MIFSift/version.json). При ошибке сборки сайт сохраняет предыдущую версию. Для отдельного обновления документации доступен ручной запуск из `main`. [Сборка и проверки сайта](https://github.com/Ramlen/MIFSift/tree/main/website).

## Полезные ссылки

- [Руководство по сборке и публикации](https://packaging.python.org/en/latest/tutorials/packaging-projects/)
- [Описание pyproject.toml](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/)
- [Публикация через Trusted Publishing](https://docs.pypi.org/trusted-publishers/)
- [Выбор устройств CatBoost](https://catboost.ai/docs/en/references/training-parameters/processing-unit)
- [Распределение мини-батча в PyTorch](https://docs.pytorch.org/docs/2.11/generated/torch.nn.DataParallel.html)
