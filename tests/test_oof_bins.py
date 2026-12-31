"""Cross-fitted predictive information has no access to the labels it scores."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, log_loss

import mifsift as ms


def test_single_fold_bayes_update_and_unseen_backoff():
    x = pd.DataFrame({"letter": list("aabbbbabcac")})
    y = np.array([0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0])
    args = dict(cv=[(np.arange(6), np.arange(6, 11))], method="oof_bins", config=ms.Config(l2=2.0))
    prob = np.array([0.25, 4 / 6, 0.5, 0.25, 0.5])
    row = ms.select(x, y, **args).iloc[0]
    assert row.conditioning == "fold_prior"
    assert row.score == pytest.approx(np.log(2) - log_loss(y[6:], prob))
    assert row.ap == pytest.approx(average_precision_score(y[6:], prob))
    assert row.active_fraction == pytest.approx(3 / 5)
    assert row.prior_strength == 2
    assert row.n_scored == 5


def test_joint_bins_find_interaction_out_of_sample():
    rng = np.random.default_rng(1160)
    x = pd.DataFrame(rng.integers(2, size=(3600, 3)), columns=["a", "b", "z"])
    y = (x.a ^ x.z).to_numpy()
    r = ms.select(x, y, conditional=["z"], method="oof_bins", p_value=True).set_index("feature")
    assert r.loc["a", "score"] > 0.67
    assert r.loc["a", "conditioning"] == "fold_joint_bins"
    assert r.loc["a", "positive_folds"] == 3
    assert r.loc["a", "ci_low"] > 0.65
    assert r.loc["a", "q_value"] < 1e-8
    assert r.loc["b", "score"] < 0.005
    marginal = ms.select(x, y, features=["a"], method="oof_bins", metric="ap").iloc[0]
    assert marginal.score < 0.05


def test_validation_label_changes_never_move_predictions_or_context():
    rng = np.random.default_rng(381)
    x = pd.DataFrame({"z": rng.choice(["x", "y"], 720), "a": rng.normal(size=720)})
    x.loc[301:401, "z"] = "unseen"
    x.loc[410:415, "a"] = np.nan
    y = (x.a > 0).to_numpy(dtype=int) ^ (x.z == "x").to_numpy(dtype=int)
    tr, va = np.arange(300), np.arange(301, 690)

    def predictions(labels):
        outputs = []

        def record(y_true, y_score):
            outputs.append(y_score.copy())
            return float(np.mean(y_score))

        result = ms.select(
            x, labels, conditional=["z"], method="oof_bins", cv=[(tr, va)], metric=record
        )
        assert result.iloc[0].metric == "delta_custom"
        assert result.iloc[0].strata == 2
        return outputs

    before = predictions(y)
    y[va] = 1 - y[va]
    after = predictions(y)
    assert len(before) == len(after) == 2
    for a, b in zip(before, after):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(before[0][:101], before[1][:101])
    assert np.mean((before[1][101:] > 0.5) == (1 - y[va[101:]])) > 0.90


def test_duplicates_rare_levels_and_grouped_bootstrap():
    rng = np.random.default_rng(489)
    z = rng.integers(2, size=2000)
    y = rng.integers(2, size=2000)
    x = pd.DataFrame({"z": z, "dup": z, "id": [str(i) for i in range(len(y))], "signal": y})
    r = ms.select(
        x,
        y,
        conditional=["z"],
        method="oof_bins",
        metric="ap",
        groups=np.arange(len(y)) // 10,
        p_value=True,
        n_bootstrap=49,
    ).set_index("feature")
    assert r.loc["dup", "reason"] == "redundant"
    assert r.loc["id", "score"] == 0
    assert r.loc["signal", "score"] > 0.39
    assert r.loc["signal", "ci_low"] > 0.3


def test_multiclass_nats_and_fallback_behavior():
    rng = np.random.default_rng(9)
    y = rng.integers(3, size=1800)
    x = pd.DataFrame({"x": y, "z": rng.normal(size=len(y))})
    report = ms.select(x, y, method="oof_bins")
    assert report.iloc[0].score > 1
    with pytest.raises(ValueError, match="Too many training"):
        ms.select(
            x,
            y,
            method="oof_bins",
            conditional=["z"],
            config=ms.Config(max_strata=2, conditioning="joint"),
        )
    with pytest.raises(ValueError, match="Multiclass"):
        ms.select(x, y, method="oof_bins", metric="ap")
    y = (y == 2).astype(int)
    report = ms.select(x, y, method="oof_bins", conditional=["z"], config=ms.Config(max_strata=2))
    assert report.iloc[0].conditioning == "fold_model_risk_bins"
    external = ms.select(x, y, method="oof_bins", baseline=x.z.to_numpy())
    assert external.iloc[0].conditioning == "fold_external_risk_bins"


def test_asof_respects_maturity_and_untouched_audit():
    rng = np.random.default_rng(91)
    t = pd.date_range("2025-01-01", periods=1600, freq="h")
    x = pd.DataFrame({"x": rng.normal(size=len(t)), "t": t, "release": t + pd.Timedelta(hours=17)})
    y = (x.x > 0).astype(int).to_numpy(copy=True)
    plan = ms.as_of_split(x, "t", label_available_at="release", cutoffs=[t[900], t[1200]])
    first = ms.select(x, y, method="oof_bins", split=plan)
    y[900 - 17 :] = 1 - y[900 - 17 :]
    x.loc[920:, "x"] = -1e10
    second = ms.select(x, y, method="oof_bins", split=plan)
    pd.testing.assert_frame_equal(first, second)
    assert first.feature.tolist() == ["x"]
    assert 0.5 < first.score.iloc[0] < 0.7
