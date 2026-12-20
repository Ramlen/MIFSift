"""Reporting edge cases around discovery subsets, display precision and masking."""

import numpy as np
import pandas as pd
import pytest

from mifsift import quick_select, select, visualize


def test_real_category_names_do_not_collide_with_synthetic_buckets():
    frame = pd.DataFrame(
        {
            "channel": ["Пропуск", "Прочие (2)", 1, "1", "\x00tag", None] * 20 + ["A", "B"] * 10,
            "y": [1, 0] * 70,
        }
    )
    report = select(frame, "y", method="chi2", device="cpu")
    view = visualize(report, frame, "y", max_categories=5)
    groups = view.profiles["channel"].distribution
    assert groups.label.is_unique and not any("\x00" in name for name in groups.label)
    assert groups.loc[groups.label == "Пропуск", "count"].item() == 20
    assert groups.loc[groups.label == "Прочие (2)", "count"].item() == 20
    masked = visualize(report, frame, "y", max_categories=5, mask_categories=True)
    assert masked.profiles["channel"].distribution.label.iloc[:5].tolist() == [
        f"Категория {i}" for i in range(1, 6)
    ]


@pytest.mark.parametrize("binning", ["uniform", "quantile"])
def test_profile_preserves_narrow_intervals_at_large_offsets(binning):
    df = pd.DataFrame({"n": 10**10 + np.arange(100), "y": [0, 1] * 50})
    r = select(df, "y", method="mi", device="cpu")
    g = visualize(r, df, "y", binning=binning).profiles["n"].distribution
    assert len(g) > 2 and g.label.is_unique and g["count"].sum() == len(df)


def test_quick_no_gain_shows_checked_set_and_only_discovery_profiles():
    y = np.arange(1000) % 2
    x = y + np.random.default_rng(42).normal(0, 0.12, len(y))
    x[800:] = 1 - x[800:]
    df = pd.DataFrame({"x": x, "proxy": y, "y": y})
    r = quick_select(df, "y", max_rows=200, device="cpu", return_report=True, on_failure="reject")
    rows = r._screen
    assert r.audit.status.iloc[0] == "no_gain" and r.selected_features == ["x"]
    view = visualize(r, df, "y")
    assert view.n_screen == len(rows) == view.profiles["x"].n == 120
    assert view.profiles["x"].positives == int(df.y.iloc[rows].sum())
    assert view.profiles["x"].curves["higher"]["auc"] == pytest.approx(1.0)
    swapped = df.copy()
    swapped.loc[rows[0], "y"] = 1 - df.y.iloc[rows[0]]
    with pytest.raises(ValueError, match="prevalence"):
        visualize(r, swapped, "y")
    r._screen = rows[:-2]
    with pytest.raises(ValueError, match="length"):
        visualize(r, df, "y")
    pytest.importorskip("matplotlib")
    html = view.to_html()
    assert "Проверены — x" in html and "Быстрый отбор вернул пустой список" in html
    assert "Рекомендованы —" not in html and "Не подтверждён" in html
    assert "Возможная копия цели" in html
    assert view.ranking.decision.iloc[0] == "recommended"
    # The refitted baseline can lose to an already strong frozen score.
    view.audit["status"] = "improved"
    view.audit["gain_vs_frozen"] = -0.01
    view.audit["quick_rejected"] = True
    assert "AP не выросла относительно исходного скора" in view.to_html()


def test_distinct_tick_labels_after_shortening():
    pytest.importorskip("matplotlib")
    names = ["token_" + "a" * 28 + str(i) for i in range(2)]
    df = pd.DataFrame({"x": names * 100, "y": [0, 1] * 100})
    r = select(df, "y", method="mi", device="cpu")
    figure = visualize(r, df, "y").plot("profile", feature="x")
    assert len({t.get_text() for t in figure.axes[0].get_yticklabels()}) == 2
