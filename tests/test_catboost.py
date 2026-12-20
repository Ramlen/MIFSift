import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.metrics import log_loss

from mifsift import Config, select

cb = pytest.importorskip("catboost")


def sample():
    rng = np.random.default_rng(61)
    n = 1800
    z = rng.normal(size=n)
    x = rng.normal(size=n)
    raw = -3.0 + z
    y = rng.binomial(1, expit(raw + 2.8 * x))
    frame = pd.DataFrame({"base": z, "signal": x, "noise": rng.normal(size=n), "constant": 0.0})
    return frame, y, raw


@pytest.mark.parametrize("method", ["catboost", "catboost_batch"])
def test_all_baseline_modes_and_probabilities(method):
    df, y, _ = sample()
    model = cb.CatBoostClassifier(
        iterations=12,
        depth=2,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
        boost_from_average=True,
    )
    # The frozen model only sees the prefix. All screening rows are disjoint.
    model.fit(df[["base"]].iloc[:400], y[:400])
    df, y = df.iloc[400:], y[400:]
    original = model.predict(df[["base"]], prediction_type="RawFormulaVal")
    kw = dict(
        conditional=["base"],
        method=method,
        cv=2,
        device="cpu",
        config=Config(iterations=12, repeats=2),
    )
    t = select(df, y, baseline=model, **kw)
    scores = select(df, y, baseline=original, **kw)
    probs = select(df, y, baseline=expit(original), baseline_kind="probability", **kw)
    fold = select(df, y, **kw)
    for result in (t, scores, probs, fold):
        assert result.iloc[0].feature == "signal" and result.iloc[0].selected
        assert not result.set_index("feature").loc["constant", "selected"]
    np.testing.assert_allclose(t.score, scores.score, atol=1e-10)
    np.testing.assert_allclose(t.score, probs.score, atol=1e-10)
    assert t.conditioning.eq("external_model").all() and fold.conditioning.eq("fold_catboost").all()
    np.testing.assert_array_equal(
        original, model.predict(df[["base"]], prediction_type="RawFormulaVal")
    )


def test_additive_logit_against_independent_catboost_call():
    df, y, raw = sample()
    tr, va = np.arange(1200), np.arange(1200, len(y))
    cfg = Config(iterations=15, depth=3)
    r = select(
        df, y, ["signal"], baseline=raw, method="catboost", cv=[(tr, va)], device="cpu", config=cfg
    ).iloc[0]
    model = cb.CatBoostClassifier(
        loss_function="Logloss",
        iterations=cfg.iterations,
        depth=cfg.depth,
        l2_leaf_reg=cfg.l2,
        learning_rate=cfg.learning_rate,
        random_seed=42,
        boost_from_average=False,
        allow_writing_files=False,
        verbose=False,
        thread_count=2,
    )
    model.fit(cb.Pool(df[["signal"]].iloc[tr], label=y[tr], baseline=raw[tr]))
    correction = model.predict(df[["signal"]].iloc[va], prediction_type="RawFormulaVal")
    assert np.isclose(r.base_logloss, log_loss(y[va], expit(raw[va])))
    assert np.isclose(r.logloss, log_loss(y[va], expit(raw[va] + correction)))
    assert np.isclose(r.score, r.base_logloss - r.logloss)


def test_no_label_use_in_baseline_feature_and_missing_categories():
    df, y, raw = sample()
    df["prior"] = raw
    df["tag"] = np.where(y, "hit", None)
    t = select(
        df, y, baseline="prior", method="catboost", config=Config(iterations=6), device="cpu"
    )
    assert "prior" not in set(t.feature) and t.iloc[0].feature == "tag"


def test_intercept_only_control_guards_against_miscalibration():
    # Noise with identical event rates in both categories. An offset alone improves log loss.
    x = np.tile([0, 1], 500)
    y = np.tile([1, 1] + [0] * 18, 50)
    t = select(
        x[:, None],
        y,
        baseline=np.zeros(len(y)),
        method=["catboost", "newton"],
        cv=[(np.arange(800), np.arange(800, 1000))],
        device="cpu",
        config=Config(iterations=4),
    )
    assert t.score.gt(0.0).all()
    assert t.reason.eq("calibration_only").all()
    assert t.calibrated_delta_logloss.le(1e-12).all()
