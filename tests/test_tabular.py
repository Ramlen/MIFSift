"""Public tabular generation, recipe interpretation and integration with automatic search."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

import mifsift as ms


def table(n=2000):
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(2, n))
    return pd.DataFrame(
        dict(
            a=a,
            b=b,
            channel=rng.choice(["web", "app", "shop"], n),
            copy=a,
            empty=np.nan,
            flag=(a * b > 1).astype(int),
        )
    )


def test_formulas_and_protected_columns():
    df = pd.DataFrame({"a": [-3.0, 1.0, 0.0, np.nan], "b": [0.0, 2.0, 0.0, 5.0], "base": ["x"] * 4})
    df["copy"] = df.a
    df["empty"] = np.nan
    df.index = [91, 91, 19, 4]
    df["b"] = df.b.astype("Int64")
    gen = ms.FeatureGenerator(conditional=["base"], effort="heavy", keep_original=True)
    got = gen.fit_transform(df)
    assert (
        list(got)
        == list(gen.get_feature_names_out())
        == ["base", "a", "b", *gen.selected_features_]
    )
    pd.testing.assert_frame_equal(got.iloc[:, :3], df[["base", "a", "b"]])
    assert gen.cleaning_.reason.tolist() == ["selected", "selected", "duplicate", "empty"]
    assert gen.report_.formula.str.len().min() > 0 and gen.report_.description.str.len().min() > 0
    assert gen.report_.interpretable.all() and gen.report_.score.isna().all()
    assert not np.isinf(got[gen.selected_features_].values).any()
    for op, expected in {
        "product": [0, 2, 0, np.nan],
        "ratio": [np.nan, 0.5, np.nan, np.nan],
        "contrast": [-1, -1 / 3, np.nan, np.nan],
        "absdiff": [3, 1, 0, np.nan],
        "hypot": [3, np.sqrt(5), 0, np.nan],
        "log": [-np.log(4), np.log(2), 0, np.nan],
        "inverse": [-1 / 3, 1, np.nan, np.nan],
        "sqrt": [-np.sqrt(3), 1, 0, np.nan],
        "missing": [0, 0, 0, 1],
    }.items():
        name = gen.report_.loc[gen.report_.operation == op, "feature"].iloc[0]
        np.testing.assert_allclose(got[name], expected)
    assert (gen.report_.operation == "ratio").sum() == 2
    pd.testing.assert_frame_equal(got, gen.transform(df.drop(columns=["copy", "empty"])))


def test_indicators_apply_frozen_levels():
    frame = pd.DataFrame({"kind": [1, 1, 2, np.nan], "amount": [1.0, 2.0, 3.0, 4.0]})
    gen = ms.FeatureGenerator(categorical=["kind"], operations=["indicator", "gate"])
    z = gen.fit_transform(frame)
    assert len(z.columns) == 4
    np.testing.assert_equal(z.iloc[:, 1].values, [1.0, 2.0, 0.0, 0.0])
    assert "kind" in gen.report_.formula[1] and "amount" in gen.report_.formula[1]
    future = pd.DataFrame({"kind": [3, np.nan], "amount": [1.0, 2.0]})
    assert (gen.transform(future) == 0).all().all()


@pytest.mark.parametrize("effort", ["light", "medium", "heavy"])
def test_scored_generation(effort):
    df = table()
    gen = ms.FeatureGenerator(effort=effort, top_k=1, batch_size=22)
    result = gen.fit_transform(df, "flag")
    report = gen.report_
    assert (
        report.selected.sum() == 1 and report.loc[report.selected, "operation"].item() == "product"
    )
    assert report.loc[report.selected, "sources"].item() == ("a", "b")
    assert report.loc[report.selected, "rank"].item() == 1
    assert report.coverage.between(0, 1).all()
    assert "flag" not in gen.feature_names_in_
    np.testing.assert_allclose(result.iloc[:, 0], df.a * df.b)
    other = pickle.loads(pickle.dumps(gen))
    pd.testing.assert_frame_equal(result, pd.concat(other.transform_batches(df[["a", "b"]])))
    assert not hasattr(clone(gen), "report_")


def test_conditional_and_external_target():
    df = table()
    y = df.flag.astype("int32")
    z, report = ms.generate_features(
        df, y, conditional="channel", operations="product", return_report=True
    )
    assert list(report.sources) == [("a", "b")]
    expected = ms.select(
        pd.concat([z, df.channel], axis=1), y, conditional="channel", method="mi", device="cpu"
    )
    assert report.score.item() == pytest.approx(expected.score.item())
    with pytest.raises(ValueError, match="index"):
        ms.generate_features(df, y.iloc[::-1])


def test_array_target_and_pipeline():
    df = table()
    a = df[["a", "flag", "b"]].to_numpy()
    gen = ms.FeatureGenerator(operations=["product", "log"], top_k=1)
    z = gen.fit_transform(a, 1)
    pd.testing.assert_frame_equal(z, gen.transform(a[:, [0, 2]]))
    assert gen.report_.sources[0] == (0, 2)
    pipe = make_pipeline(clone(gen), LogisticRegression())
    X = a[:, [0, 2]]
    pipe.fit(X[:1400], a[:1400, 1])
    assert pipe.score(X[1400:], a[1400:, 1]) > 0.95


def test_lazy_limits_and_empty_result():
    df = table()
    df["gen__product__0000"] = 1.0
    gen = ms.FeatureGenerator(budget=2)
    mat = gen.fit_transform(df, "flag")
    assert mat.shape == (len(df), 2) and gen.report_.attrs["truncated"]
    assert not set(mat).intersection(df)
    only_empty = gen.fit_transform(df[["empty"]])
    assert only_empty.shape == (len(df), 0)
    assert gen.selected_features_ == []
    with pytest.raises(ValueError, match="budget"):
        ms.generate_features(df, "flag", budget=2, feature_set="all")


@pytest.mark.parametrize(
    "opts",
    [
        dict(top_k=2),
        dict(n_blocks=1),
        dict(feature_set="magic"),
        dict(operations=[]),
        dict(operations="complex"),
        dict(operations="geometry"),
        dict(budget=True),
        dict(effort="huge"),
        dict(categorical="absent"),
        dict(conditional="a", features="a"),
        dict(batch_size=0),
        dict(max_per_class=0),
        dict(label_available_at="release"),
    ],
)
def test_bad_request(opts):
    with pytest.raises(ValueError):
        ms.generate_features(table(32), **opts)


def test_wide_sample_and_rare_label():
    df = table(12000)
    df.loc[len(df) - 1, "flag"] = 2
    gen = ms.FeatureGenerator(effort="light", budget=4, config=ms.Config(feature_batch_size=1))
    gen.fit(df, "flag")
    assert 4096 <= gen.report_.attrs["n_scored"] <= 4097
    assert gen.report_.score.notna().any()


def test_automatic_only_uses_discovery_period():
    df = table()
    df.loc[1800:, "copy"] += 2
    fs = ms.auto_select(df, "flag", effort="medium", tabular=True)
    assert fs.cleaning_.set_index("feature").loc["copy", "reason"] == "duplicate"
    assert {"tabular_light", "tabular_medium"} <= set(fs.generation_)
    rep = fs.generation_["tabular_light"]
    assert "product" in set(rep.loc[rep.selected, "operation"])
    html = fs.to_html()
    assert "Произведение" in html and "×" in html and "Очистка исходных полей" in html
    assert list(fs.transform(df.iloc[-20:])) == fs.selected_features_
    assert all("copy" not in names for names in rep.sources)
