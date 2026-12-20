import re
import xml.etree.ElementTree as ET
from base64 import b64decode
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from mifsift import Config, recommend, select, visualize


def sample():
    rng = np.random.default_rng(42)
    n = 1400
    y = rng.binomial(1, 0.15, n)
    frame = pd.DataFrame(
        dict(
            signal=y + rng.normal(0, 0.35, n),
            nominal=rng.choice(["secretShop", "<i>site</i>", None, "c", "b"], n),
            code=rng.integers(0, 20, n),
            blank=np.nan,
            y=y,
        )
    )
    frame.loc[::13, "signal"] = np.nan
    return frame


def test_discovery_only_and_automatic_categorical_schema():
    frame = sample()
    frame.loc[1000:, "nominal"] = "auditLabel"
    split = np.arange(800), np.arange(800, 1000), np.arange(1000, 1400)
    result = recommend(
        frame,
        "y",
        final_model="boost",
        method=["mi", "chi2", "raw_ap"],
        split=split,
        categorical=["code"],
        device="cpu",
        config=Config(iterations=4),
        columns="compact",
    )
    view = visualize(result, frame, "y")
    assert view.profiles["code"].kind == "categorical"
    assert view.profiles["code"].levels == 20 and view.profiles["code"].curves is None
    assert view.profiles["nominal"].n == 800 and "auditLabel" not in set(
        view.profiles["nominal"].distribution.label
    )
    for p in view.profiles.values():
        g = p.distribution
        assert g["count"].sum() == 800 and g.events.sum() == frame.y.iloc[:800].sum()
        assert g.share.sum() == pytest.approx(1)
        assert ((g.ci_low <= g.rate + 1e-14) & (g.rate <= g.ci_high + 1e-14)).all()
    assert view.profiles["blank"].missing == 800
    assert view.profiles["blank"].curves is None
    with pytest.raises(ValueError, match="original row order"):
        visualize(result, frame.iloc[:-1], "y")


@pytest.mark.parametrize("binning", ["uniform", "quantile"])
def test_direct_curve_scalars_are_exact_with_ties_and_nan(binning):
    df = sample()
    df["signal"] = df.signal.round(1)
    report = select(df, "y", method="raw_ap", device="cpu")
    view = visualize(report, df, "y", features=["signal"], binning=binning)
    p = view.profiles["signal"]
    assert len(view.profiles) == 1 and p.missing == df.signal.isna().sum()
    assert p.distribution.events.sum() == df.y.sum()
    for key, sign in [("higher", 1), ("lower", -1)]:
        x = df.signal.fillna(df.signal.median()) * sign
        curve = p.curves[key]
        assert curve["auc"] == pytest.approx(roc_auc_score(df.y, x))
        assert curve["ap"] == pytest.approx(average_precision_score(df.y, x))
        assert np.all(np.diff(curve["recall"]) >= 0) and curve["fpr"][-1] == 1.0


def test_numeric_array_and_positive_label():
    x = sample()
    data = x[["signal", "code"]].to_numpy()
    r = select(
        data,
        x.y.to_numpy(),
        categorical=[1],
        positive_label=0,
        method=["mi", "raw_ap"],
        device="cpu",
    )
    v = visualize(r, data, x.y.to_numpy(), max_categories=3)
    assert v.profiles[0].positives == len(x) - x.y.sum()
    assert v.profiles[1].kind == "categorical" and len(v.profiles[1].distribution) == 4
    with pytest.raises(ValueError, match="positive_label"):
        visualize(r, data, x.y.to_numpy(), positive_label=1)


def test_exports_and_html_hide_values_in_embedded_assets(tmp_path):
    pytest.importorskip("matplotlib")
    df = sample()
    r = select(df, "y", features=["nominal", "signal"], method=["mi", "raw_ap"], device="cpu")
    view = visualize(r, df, "y", mask_categories=True, title="<script>title()</script>")
    target = view.to_html(tmp_path / "report.html")
    raw = target.read_text(encoding="utf-8")
    assert "secretShop" not in raw and "<script>title()" not in raw
    assert "&lt;script&gt;title()" in raw and "Категория 1" in raw
    assert "<script src=" not in raw and 'src="http' not in raw
    assets = re.findall('src="data:image/svg\\+xml;base64,([^"]+)"', raw)
    assert len(assets) == 7
    for encoded in assets:
        content = b64decode(encoded)
        assert b"secretShop" not in content and ET.fromstring(content).tag.endswith("svg")
    assert (
        view.save(tmp_path / "curves.png", "curves", feature="signal")
        .read_bytes()
        .startswith(bytes.fromhex("89504e470d0a1a0a"))
    )
    svg = view.save(tmp_path / "profile.svg", "profile", feature="nominal")
    assert "secretShop" not in svg.read_text()
    unmasked = visualize(r, df, "y", features=["nominal"])
    html = unmasked.to_html()
    assert "secretShop" in html and "&lt;i&gt;site&lt;/i&gt;" in html
    assert "<i>site</i>" not in html
    with pytest.raises(ValueError, match="nonconstant ordered"):
        view.plot("curves", feature="nominal")
    with pytest.raises(ValueError, match="png"):
        view.save(tmp_path / "file.png.txt")
    with pytest.raises(ValueError, match="recommend"):
        view.plot("audit")


def test_full_recommendation_charts_and_folds():
    pytest.importorskip("matplotlib")
    df = sample()
    r = recommend(
        df,
        "y",
        features=["nominal", "signal"],
        method=["tree", "chi2"],
        cv=2,
        final_model="boost",
        device="cpu",
        p_value=True,
        n_bootstrap=9,
        config=Config(iterations=4, cat_encoding="auto"),
    )
    view = visualize(r, df, "y")
    for chart in ("ranking", "methods", "agreement", "audit", "scores", "profile", "curves"):
        fig = view.plot(chart, feature="signal", method="chi2")
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=35)
        assert len(buf.getvalue()) > 800
    html = view.to_html()
    assert "Кодирование по окнам" in html and "Контрольный период" in html
    assert 'data-page="validation"' in html
    assert "Карточки признаков" not in visualize(r).to_html()


def test_single_method_and_invalid_requests():
    df = sample()
    r = select(df, "y", method="mi", device="cpu")
    assert len(visualize(r, top_n=2).ranking) == 2
    for bad in [
        dict(features=["wrong"]),
        dict(max_categories=0),
        dict(bins=-1),
        dict(binning="other"),
        dict(mask_categories="true"),
        dict(data=df),
    ]:
        with pytest.raises(ValueError):
            visualize(r, **bad)
    with pytest.raises(ValueError, match="columns"):
        visualize(r[["feature"]])
    pytest.importorskip("matplotlib")
    assert visualize(r).plot("ranking").axes


def test_filtered_empty_results_still_explain_decision():
    df = sample()
    options = dict(features=["blank"], method="mi", selected_only=True, device="cpu")
    empty = select(df, "y", **options)
    rec = recommend(df, "y", **options, final_model="boost")
    assert empty.empty and rec.ranking.empty and rec.audit.status.iloc[0] == "empty"
    views = [visualize(result, df, "y") for result in (empty, rec)]
    assert all(v.ranking.empty and not v.profiles for v in views)
    pytest.importorskip("matplotlib")
    for v in views:
        assert v.plot("ranking").texts
        html = v.to_html()
        assert "Нет признаков для отображения" in html and "selected_only=False" in html
        assert 'data-page="methods"' not in html
        assert ('data-page="validation"' in html) == (v.audit is not None)


def test_partial_diagnostics_from_custom_columns():
    pytest.importorskip("matplotlib")
    df = sample()
    r = select(
        df,
        "y",
        ["nominal"],
        method="tree",
        device="cpu",
        config=Config(cat_encoding="auto"),
        p_value=True,
        n_bootstrap=9,
        columns=[
            "method",
            "rank",
            "feature",
            "metric",
            "score",
            "selected",
            "ci_low",
            "encoder_by_fold",
        ],
    )
    view = visualize(r, df, "y")
    assert "Кодирование по окнам" in view.to_html()
    assert not view.plot("scores").axes[0].collections
