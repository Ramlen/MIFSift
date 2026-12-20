"""Offline displays for rule, sequence and interval discovery."""

import sys
from html import escape

import numpy as np
import pandas as pd
import pytest

import mifsift as ms

_SECRET = "secret-token </script><script>window.injected=true</script>"


@pytest.fixture(scope="module", params=["rules", "patterns"])
def fitted(request):
    frame = pd.DataFrame(
        {
            "n": np.arange(100) % 6,
            "event": [_SECRET, "b", "c", "d", "f"] * 20,
            "time": pd.date_range("2020", periods=100, freq="h"),
            "id": "a",
            "y": np.repeat([1, 0, 0, 1, 1, 0, 1, 0, 1, 1], 10),
        }
    )
    if request.param == "rules":
        return ms.discover_rules(frame, "y", features=["n", "event"], device="cpu")
    return ms.discover_sequences(
        frame, "y", entity="id", time="time", events="event", values="n", device="cpu"
    )


def test_standalone_html_from_selector_or_report_without_plot_stack(fitted, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    visible = ms.visualize(fitted, top_n=4)
    table = ms.visualize(fitted.report_, top_n=4)
    assert isinstance(visible, ms.FeatureReport)
    assert visible.to_html() == table.to_html()
    path = tmp_path / "report.html"
    assert visible.to_html(path) == path
    html = path.read_text(encoding="utf-8")
    assert html.count("<details ") == 4 and html.count("<summary>") == 4
    assert escape(visible.report.description.iloc[0]) in html
    assert "Только выбранные" in html and "Поддержка" in html
    assert all(f'data-tab="{name}"' in html for name in ("ranking", "observed", "support"))
    assert "<script src=" not in html and "https://" not in html


def _secret_names(fitted):
    return fitted.report_.loc[
        fitted.report_.description.str.contains("secret-token"), "feature"
    ].tolist()[:2]


def test_categories_escaped_and_redacted_including_encoded_pattern_ids(fitted):
    names = _secret_names(fitted)
    assert names
    before = fitted.report_.copy()
    title = '<img src=x onerror="attack()">'
    html = ms.visualize(fitted.report_, title=title, features=names, top_n=1).to_html()
    assert escape(_SECRET) in html and _SECRET not in html
    assert escape(title) in html and title not in html
    assert html.count("<script>") == 1
    redacted = ms.visualize(fitted, features=names, mask_categories=True)
    assert "secret-token" not in redacted.to_html()
    assert not redacted.report.attrs and len(redacted.report) == len(names)
    assert "secret-token" not in redacted.report.to_string()
    assert "secret-token" not in redacted.ranking.to_string()
    pd.testing.assert_frame_equal(before, fitted.report_)
    assert before.attrs == fitted.report_.attrs


def test_matplotlib_scores_counts_and_masked_exports(fitted, tmp_path):
    pytest.importorskip("matplotlib")
    view = ms.visualize(fitted, features=_secret_names(fitted))
    ax = view.plot("scores").axes[0]
    assert "secret-token" in ax.get_yticklabels()[0].get_text()
    np.testing.assert_allclose([bar.get_width() for bar in ax.patches], view.report.score)
    masked = ms.visualize(fitted, features=_secret_names(fitted), mask_categories=True)
    ax = masked.plot("observed").axes[0]
    np.testing.assert_allclose(
        [bar.get_width() for bar in ax.patches],
        np.r_[masked.report.observed, masked.report.expected],
    )
    ax = masked.plot("support").axes[0]
    np.testing.assert_allclose([bar.get_width() for bar in ax.patches], masked.report.support)
    svg = masked.save(tmp_path / "chart.svg")
    assert "secret-token" not in svg.read_text(encoding="utf-8")
    png = masked.save(tmp_path / "chart.png", "observed", dpi=72)
    assert png.read_bytes().startswith(b"\x89PNG")


def test_empty_data_optional_counts_and_input_contract(fitted):
    assert "Нет кандидатов" in ms.visualize(fitted.report_.iloc[:0]).to_html()
    view = ms.visualize(fitted.report_.drop(columns="expected"))
    assert 'data-tab="observed"' not in view.to_html()
    with pytest.raises(ValueError, match="features"):
        ms.visualize(fitted, features=["unknown"])
    with pytest.raises(ValueError, match="Omit data"):
        ms.visualize(fitted, pd.DataFrame(), "y")
    pytest.importorskip("matplotlib")
    with pytest.raises(ValueError, match="observed and expected"):
        view.plot("observed")


def test_unfitted_rule_selector():
    with pytest.raises(ValueError, match="Fit"):
        ms.visualize(ms.RuleSelector())
