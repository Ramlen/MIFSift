import numpy as np
import pandas as pd
import pytest

from mifsift import Config, recommend, select
from mifsift.data import Data
from mifsift.encoding import ordered


def sample(n=1200):
    rng = np.random.default_rng(433)
    x = rng.choice(["ok", "red", None], size=n, p=[0.7, 0.2, 0.1])
    return pd.DataFrame(
        dict(
            shop=rng.integers(0, 120, n), zone=x, y=rng.binomial(1, np.where(x == "red", 0.7, 0.04))
        )
    )


def make(frame, **cfg):
    return Data(
        frame,
        "y",
        ["zone"],
        None,
        None,
        None,
        2,
        None,
        None,
        "logit",
        "cpu",
        7,
        Config(cat_encoding="ordered", **cfg),
    )


def test_ordered_formula_prefix_and_unknown_levels():
    frame = pd.DataFrame(
        {"zone": ["a", "b", "a", None, None, "new", "a", None], "y": [1, 0, 1, 1, 0, 0, 1, 0]}
    )
    d = make(frame, cat_prior=0.2, cat_smoothing=2.0)
    tr = np.arange(5)
    enc, _ = ordered(d, "zone", tr)
    np.testing.assert_allclose(enc[:, 0], [0.2, 0.2, 1.4 / 3, 0.2, 1.4 / 3, 0.2, 2.4 / 4, 1.4 / 4])
    f, _ = ordered(d, "zone", tr, frequency=True)
    np.testing.assert_allclose(f[:, 0], [0, 0, 0.5, 0, 0.25, 0, 0.4, 0.4])


@pytest.mark.parametrize("order", ["time", "random"])
def test_not_even_the_prior_uses_own_label(order):
    frame = sample(50)
    tr = np.arange(40)
    expected = ordered(make(frame, cat_order=order), "zone", tr)[0]
    for i in [0, 5, 21, 39, 45]:
        other = frame.copy()
        other.loc[i, "y"] = 1 - other.loc[i, "y"]
        actual = ordered(make(other, cat_order=order), "zone", tr)[0]
        if i not in tr:
            np.testing.assert_array_equal(expected, actual)
        elif order == "time":
            np.testing.assert_array_equal(expected[: i + 1], actual[: i + 1])
        else:
            assert actual[i, 0] == expected[i, 0]


def test_encoder_choice_is_independent_of_validation_data():
    df = sample()
    tr, va = np.arange(900), np.arange(900, 1200)
    kw = dict(
        method=["tree", "boost"],
        config=Config(cat_encoding="auto", iterations=7, cat_pilot_size=550),
        cv=[(tr, va)],
        device="cpu",
        categorical=["shop"],
    )
    r = select(df, "y", **kw)
    df.loc[va, "y"] = 1 - df.loc[va, "y"]
    df.loc[va, "zone"] = "unseen"
    s = select(df, "y", **kw)
    for result in (r, s):
        for row in result.itertuples():
            info = row.encoder_validation[0]
            assert info["n_fit"] + info["n_validation"] == 550
            assert row.encoder == max(info["scores"], key=info["scores"].get)
            if row.feature == "shop":
                assert "onehot" not in info["scores"]
    for field in ("encoder_by_fold", "encoder_validation"):
        assert (
            r.set_index(["method", "feature"])[field].to_dict()
            == s.set_index(["method", "feature"])[field].to_dict()
        )


def test_override_recommend_and_temporal_protection():
    df = sample()
    cfg = Config(
        cat_encoding="auto", cat_overrides={"zone": "ordered", "shop": "frequency"}, iterations=8
    )
    kw = dict(method=["tree", "boost"], config=cfg, device="cpu", categorical=["shop"])
    r = select(df, "y", **kw)
    assert r.loc[r.feature == "shop", "encoder"].eq("frequency").all()
    assert r.loc[r.feature == "zone", "encoder"].eq("ordered").all()
    result = recommend(df, "y", final_model="boost", **kw)
    assert "zone" in result.selected_features
    assert result.audit.iloc[0].encoders["zone"] == "ordered"
    assert result.audit.iloc[0].positives == df.y.iloc[-240:].sum()
    with pytest.raises(ValueError, match="Temporal"):
        select(df, "y", cv=[(np.arange(300, 1200), np.arange(300))], **kw)
    with pytest.raises(ValueError, match="Temporal"):
        recommend(
            df, "y", split=(np.arange(900), np.arange(1000, 1200), np.arange(900, 1000)), **kw
        )
    with pytest.raises(ValueError, match="overlap"):
        select(df, "y", groups=np.arange(1200) % 20, **kw)


def test_pilot_fallback_for_rare_target_and_numeric_only_defaults():
    df = sample()
    df.loc[:799, "y"] = 0
    df.loc[0, "y"] = 1
    r = select(
        df,
        "y",
        ["zone"],
        method="boost",
        cv=[(np.arange(800), np.arange(800, 1200))],
        config=Config(cat_encoding="auto", iterations=4),
        device="cpu",
    )
    assert r.iloc[0].encoder_validation[0]["fallback"] == "insufficient_classes"
    numeric = select(
        df, "y", ["shop"], method="tree", config=Config(cat_encoding="auto"), device="cpu"
    )
    assert "encoder" not in numeric.columns


def test_multiclass_and_random_mode():
    df = sample()
    df.loc[::5, "y"] = 2
    r = select(
        df,
        "y",
        ["zone"],
        method=["tree", "boost"],
        device="cpu",
        cv=2,
        config=Config(cat_encoding="auto", cat_order="random", iterations=4),
    )
    assert np.isfinite(r.score).all()
    assert all(f["metric"] == "logloss" for runs in r.encoder_validation for f in runs)


@pytest.mark.parametrize(
    "bad",
    [
        dict(cat_order="wrong"),
        dict(cat_prior=-0.5),
        dict(cat_smoothing=0),
        dict(cat_overrides={"zone": "x"}),
        dict(cat_encoding="bad"),
        dict(cat_onehot_limit=0),
        dict(cat_permutations=0),
    ],
)
def test_bad_options(bad):
    with pytest.raises(ValueError):
        Config(**bad)


def test_high_cardinality_history_keeps_levels_and_seriestype():
    codes = np.tile(np.arange(100), 6)
    y = (codes % 2 == 0).astype(int)
    frame = pd.DataFrame({"zone": pd.Series(codes, dtype="Int64"), "y": y})
    frame.loc[7, "zone"] = pd.NA
    frame["zone"] = frame.zone.astype("category")
    d = Data(
        frame,
        "y",
        ["zone"],
        None,
        None,
        None,
        2,
        None,
        None,
        "logit",
        "cpu",
        7,
        Config(cat_encoding="ordered", cat_smoothing=1.0, cat_prior=0.5, max_categories=3),
    )
    enc, _ = ordered(d, "zone", np.arange(500))
    assert enc[598, 0] == pytest.approx(5.5 / 6)
    assert enc[599, 0] == pytest.approx(0.5 / 6)
    assert enc[507, 0] == pytest.approx(0.5 / 5)


def test_native_catboost_still_handles_time_order():
    pytest.importorskip("catboost")
    frame = sample()
    r = recommend(
        frame,
        "y",
        ["zone"],
        method="catboost",
        final_model="catboost",
        device="cpu",
        config=Config(cat_encoding="auto", iterations=7),
        cv=2,
    )
    assert r.audit.iloc[0].positives == frame.y.iloc[-240:].sum()
    assert r.selected_features == ["zone"] and r.audit.iloc[0].gain > 0
