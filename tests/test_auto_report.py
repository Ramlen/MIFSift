"""The automatic report must stay offline and must never dump row-level state."""

import sys
from html import escape
from html.parser import HTMLParser

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

import mifsift as ms
from mifsift.auto_report import render


class _Audit(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tabs = []
        self.pages = []
        self.scripts = 0

    def handle_starttag(self, tag, attrs):
        assert tag not in {"a", "link", "iframe", "img", "object", "svg"}
        fields = dict(attrs)
        assert not {"href", "src"} & fields.keys()
        assert not any(k.startswith("on") for k in fields)
        if tag == "script":
            self.scripts += 1
        if "data-page" in fields:
            self.pages.append(fields["data-page"])
        if "data-tab" in fields:
            self.tabs.append(fields["data-tab"])


def _signal(classes=2):
    rng = np.random.default_rng(92)
    y = rng.integers(classes, size=1000)
    return pd.DataFrame(
        dict(
            amount=y + rng.normal(0, 0.08, size=len(y)),
            noise=rng.normal(size=len(y)),
            copied=y,
            y=y,
        )
    )


def test_file_and_inline_agree_and_strip_non_report_data(tmp_path, monkeypatch):
    attack = 'field </script><script src="attack.js"></script><img onerror="code()">'
    frame = _signal().rename(columns={"amount": attack})
    frame.index = [f"index-secret-{i}" for i in range(len(frame))]
    model = ms.auto_select(frame, "y", effort="light")
    assert attack in model.selected_features_
    model._context_ = pd.DataFrame({"sensitive": ["context-secret"]})
    model.report_.attrs["private"] = "metadata-secret"
    model.screening_["private"] = "screen-secret"
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    path = tmp_path / "auto.html"
    page = model.to_html()
    assert page == render(model)
    assert model.to_html(path) == path and path.read_text(encoding="utf-8") == page
    assert escape(attack) in page and attack not in page
    for token in ("index-secret", "context-secret", "metadata-secret", "screen-secret"):
        assert token not in page
    checked = _Audit()
    checked.feed(page)
    assert checked.scripts == 1
    assert checked.pages == checked.tabs == ["result", "stages", "cards", "features", "generators"]
    assert "Набор подтверждён" in page and "Возможная копия цели" in page
    assert "Базовые табличные формулы" in page
    disabled = ms.auto_select(frame, "y", effort="light", tabular=False)
    assert "Генераторы на этом запуске не применялись" in disabled.to_html()
    assert f"{model.audit_.gain.iloc[0]:+.5g}" in page


def test_journal_and_generator_formulas_are_visible_but_escaped():
    group = np.repeat(np.arange(150), 5) * 3
    frame = pd.DataFrame(
        dict(
            customer=group + np.tile([0, 1, 2, 1, 0], 150),
            device=group + np.tile([0, 0, 2, 1, 1], 150),
            at=pd.date_range("2024", periods=len(group), freq="h"),
            y=np.tile([0, 0, 0, 0, 1], 150),
        )
    )
    model = ms.auto_select(frame, "y", effort="medium")
    assert model._context_ is not None and model.selected_features_
    injection = 'A > 3 AND region = "</summary><img src=x>"'
    model.generation_["paths"]["description"] = injection
    page = model.to_html()
    assert all(escape(c) in page for c in model.selected_features_)
    assert escape(injection) in page and injection not in page
    assert "Временные пути" in page and "Частоты связей" in page
    assert "light" in page and "medium" in page and "<details>" in page
    checked = _Audit()
    checked.feed(page)
    assert checked.scripts == 1


def test_empty_and_multiclass():
    with pytest.raises(NotFittedError):
        ms.AutoSelector().to_html()
    model = ms.auto_select(_signal()[["copied", "y"]], "y", effort="light")
    html = model.to_html()
    assert "Набор пуст" in html and "Нет набора для проверки" in html
    assert "<meter" not in html and ">nan<" not in html
    multi = ms.auto_select(_signal(3), "y", effort="light")
    assert "Макро AP" in multi.to_html() and "Среднее AP по всем классам" in multi.to_html()


def test_missing_class_results_in_provisional_output_without_invented_metrics():
    frame = _signal()
    frame.loc[800:, "y"] = 0
    with pytest.warns(ms.UnconfirmedSelectionWarning):
        model = ms.auto_select(frame, "y", effort="light")
    page = model.to_html()
    assert "Предварительный набор" in page and "Состава классов недостаточно" in page
    assert "Набор подтверждён" not in page and "<meter" not in page


def test_tables_are_bounded_without_omitting_the_output_columns():
    model = ms.auto_select(_signal(), "y", effort="light")
    model.screening_ = pd.concat([model.screening_] * 150, ignore_index=True)
    page = model.to_html()
    assert "Первые 250 из" in page and 'type="search"' in page
    assert "Поле на выходе" in page
