"""Pipeline behaviour and fold isolation across the supported sklearn versions."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn import config_context
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline

from mifsift import Config, MIFSiftSelector, select


def sample(n=800):
    rng = np.random.default_rng(42)
    index = pd.Index(10 + 3 * np.arange(n), name="transaction")
    y = pd.Series(np.arange(n) % 2, index=index, name="event")
    x = pd.DataFrame(
        dict(
            noise=rng.normal(size=n),
            old=rng.integers(0, 3, n),
            signal=y + rng.normal(0, 0.13, n),
        ),
        index=index,
    )
    return x, y


def test_clone_fit_support_names_and_pickle():
    x, y = sample()
    options = dict(p_value=True, n_bootstrap=29)
    s = MIFSiftSelector(
        "mi", conditional=["old"], top_k=1, config=Config(bins=4), options=options, device="cpu"
    )
    for method in (s.get_support, s.get_feature_names_out, lambda: s.transform(x)):
        with pytest.raises(NotFittedError):
            method()
    assert s.fit(x, y) is s
    assert s.selected_features_ == ["signal"]
    assert s.n_features_in_ == 3 and list(s.feature_names_in_) == list(x)
    assert s.get_support().tolist() == [False, True, True]
    assert s.get_support(indices=True).tolist() == [1, 2]
    assert s.get_feature_names_out().tolist() == ["old", "signal"]
    assert s.recommendation_ is None
    assert s.report_.q_value.between(0, 1).all()
    assert options == {"p_value": True, "n_bootstrap": 29}
    s.get_support()[:] = False
    pd.testing.assert_frame_equal(s.transform(x), x[["old", "signal"]])
    restored = pickle.loads(pickle.dumps(s))
    pd.testing.assert_frame_equal(restored.transform(x), s.transform(x))
    other = clone(s)
    assert other.get_params() == s.get_params()
    with pytest.raises(NotFittedError):
        other.get_support()
    other.set_params(keep_conditional=False)
    pd.testing.assert_frame_equal(other.fit_transform(x, y), x[["signal"]])


def test_pipeline_cv_fits_on_each_training_fold_only():
    x, y = sample()
    # Each half has a different predictor. A mask fitted on all rows cannot pass.
    x = x[["noise", "signal"]].copy()
    x.iloc[400:] = x.iloc[400:, ::-1].to_numpy()
    halves = np.split(np.arange(len(y)), 2)
    splits = [halves, halves[::-1]]
    pipeline = Pipeline(
        [
            ("screen", MIFSiftSelector("anova", top_k=1, device="cpu")),
            ("model", LogisticRegression()),
        ]
    )
    results = cross_validate(
        pipeline,
        x,
        y,
        cv=splits,
        scoring="average_precision",
        return_estimator=True,
        error_score="raise",
    )
    fitted = [p.named_steps["screen"] for p in results["estimator"]]
    assert [s.selected_features_ for s in fitted] == [["signal"], ["noise"]]
    for s, (train, test) in zip(fitted, splits):
        expected = select(x.iloc[train], y.iloc[train], method="anova", top_k=1, device="cpu")
        pd.testing.assert_frame_equal(s.report_, expected)
        assert s.report_.attrs["mifsift"]["n_rows"] == 400
        assert s.transform(x.iloc[test]).index.equals(y.iloc[test].index)
    with pytest.raises(NotFittedError):
        pipeline.named_steps["screen"].get_support()


@pytest.mark.parametrize("routing", [False, True])
def test_pipeline_slices_external_scores_and_groups_per_fold(routing):
    x, y = sample()
    score = x.pop("old").astype(float)
    units = pd.Series(np.arange(len(y)) // 2, index=x.index)
    with config_context(enable_metadata_routing=routing):
        screen = MIFSiftSelector("mi", top_k=1, device="cpu")
        if routing:
            screen.set_fit_request(baseline=True, groups=True)
        prefix = "" if routing else "screen__"
        pipeline = Pipeline([("screen", screen), ("model", LogisticRegression())])
        validation = cross_validate(
            pipeline,
            x,
            y,
            cv=2,
            params={prefix + "baseline": score, prefix + "groups": units},
            error_score="raise",
            return_estimator=True,
        )
    for estimator in validation["estimator"]:
        selector = estimator.named_steps["screen"]
        assert selector.selected_features_ == ["signal"]
        assert selector.report_.n_scored.eq(len(x) // 2).all()
        assert selector.report_.conditioning.eq("joint_bins").all()


def test_grid_search_and_numpy_column_positions():
    frame, y = sample()
    x = frame.to_numpy()
    pipeline = Pipeline(
        [
            ("screen", MIFSiftSelector(conditional=1, top_k=1, device="cpu")),
            ("model", LogisticRegression()),
        ]
    )
    search = GridSearchCV(
        pipeline, {"screen__method": ["mi", "anova"]}, cv=2, error_score="raise"
    ).fit(x, y)
    s = search.best_estimator_.named_steps["screen"]
    assert s.selected_features_ == [2]
    assert not hasattr(s, "feature_names_in_")
    assert s.get_feature_names_out().tolist() == ["x1", "x2"]
    assert s.get_feature_names_out(list(frame)).tolist() == ["old", "signal"]
    np.testing.assert_array_equal(s.transform(x), x[:, [1, 2]])
    assert search.predict_proba(x).shape == (len(x), 2)
    out = s.set_output(transform="pandas").transform(x)
    pd.testing.assert_frame_equal(out, pd.DataFrame(x[:, [1, 2]], columns=["x1", "x2"]))


def test_pandas_categories_missing_values_and_index_are_preserved():
    x, y = sample()
    x["old"] = x.old.astype("category")
    x["signal"] = x.signal.astype("Float64")
    x.loc[x.index[::17], "signal"] = pd.NA
    s = MIFSiftSelector(["mi", "anova"], conditional="old", top_k=1, device="cpu")
    output = s.fit_transform(x, y)
    pd.testing.assert_frame_equal(output, x[["old", "signal"]])
    assert s.report_.method.nunique() == 2
    assert s.get_support().sum() == 2
    with pytest.raises(ValueError, match="order"):
        s.transform(x.iloc[:, ::-1])
    with pytest.raises(ValueError, match="order"):
        s.transform(x.rename(columns={"noise": "other"}))
    with pytest.raises(ValueError, match="input_features"):
        s.get_feature_names_out(["wrong", "old", "signal"])
    with pytest.raises(ValueError, match="input type"):
        s.transform(x.to_numpy())


def test_multi_method_support_respects_global_budget_and_original_order():
    x, y = sample()
    x["signal2"] = y + np.random.default_rng(17).normal(0, 0.3, len(y))
    x = x[["signal2", "old", "signal", "noise"]]
    s = MIFSiftSelector(["anova", "mi", "raw_ap"], top_k=2, device="cpu").fit(x, y)
    expected = s.report_.loc[s.report_.selected].sort_values("combined_rank")
    assert s.selected_features_ == expected.feature.drop_duplicates().iloc[:2].tolist()
    assert s.selected_features_ == ["signal", "signal2"]
    assert list(s.transform(x)) == ["signal2", "signal"]
    assert s.get_feature_names_out().tolist() == ["signal2", "signal"]


@pytest.mark.parametrize("mode", ["select", "quick", "recommend"])
def test_named_metadata_excluded_and_decisions_respected(mode):
    x, y = sample(1200)
    x["risk"] = np.full(len(x), 0.5)
    x["unit"] = np.arange(len(x)) // 2
    options = {"baseline_kind": "probability"}
    if mode == "recommend":
        options.update(final_model="boost", strategy="search")
    s = MIFSiftSelector(
        None if mode == "quick" else "mi", mode=mode, top_k=1, options=options, device="cpu"
    )
    got = s.fit_transform(x, y, groups="unit", baseline="risk")
    assert {"unit", "risk"}.isdisjoint(s.report_.feature)
    assert list(got) == ["signal"]
    if mode != "select":
        assert s.selected_features_ == s.recommendation_.features_to_add
        assert s.recommendation_.report is s.report_


@pytest.mark.parametrize("mode", ["quick", "recommend"])
def test_rejected_proposal_is_not_passed_to_model(mode):
    x, y = sample()
    x.loc[x.index[640:], "signal"] = 1 - x.signal.iloc[640:]
    opts = {"on_failure": "reject"}
    if mode == "recommend":
        opts["final_model"] = "boost"
    s = MIFSiftSelector(
        None if mode == "quick" else "mi",
        features=["signal"],
        conditional="old",
        mode=mode,
        top_k=1,
        options=opts,
        device="cpu",
    ).fit(x, y)
    assert s.recommendation_.selected_features == ["signal"]
    assert s.selected_features_ == []
    pd.testing.assert_frame_equal(s.transform(x), x[["old"]])


def test_no_selection_is_explicit_and_never_resurrects_a_column():
    x, y = sample()
    s = MIFSiftSelector("entropy", device="cpu").fit(x, y)
    assert s.selected_features_ == [] and not s.get_support().any()
    with pytest.warns(UserWarning, match="No features"):
        out = s.transform(x)
    assert out.shape == (len(x), 0)
    assert out.index.equals(x.index)


def test_failed_refit_clears_state_and_cross_type_refit_replaces_names():
    x, y = sample()
    s = MIFSiftSelector(device="cpu").fit(x, y)
    with pytest.raises(ValueError, match="index"):
        s.fit(x, y.iloc[::-1])
    with pytest.raises(NotFittedError):
        s.transform(x)
    assert not hasattr(s, "report_")
    s.fit(x.to_numpy(), y)
    assert not hasattr(s, "feature_names_in_")
    with pytest.raises(ValueError, match="features"):
        s.transform(x.to_numpy()[:, :2])
    with pytest.raises(ValueError, match="unique"):
        s.fit(x[["old", "old"]], y)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "bad"},
        {"mode": "quick", "method": "mi"},
        {"mode": "quick", "config": Config()},
        {"keep_conditional": 1},
        {"options": 3},
        {"options": {"method": "mi"}},
        {"options": {"top_k": 1}},
        {"options": {"baseline": "old"}},
        {"options": {"groups": [1, 2]}},
        {"options": {"return_report": False}},
        {"options": {"columns": "compact"}},
        {"options": {"selected_only": True}},
        {"options": {"target": "old"}},
        {"conditional": ["old"], "features": ["old", "signal"]},
    ],
)
def test_invalid_parameters(kwargs):
    x, y = sample()
    with pytest.raises(ValueError):
        MIFSiftSelector(**kwargs, device="cpu").fit(x, y)


@pytest.mark.parametrize("mode", ["select", "quick", "recommend"])
def test_profile_and_portable_mask_keep_input_order_and_fixed_fields(mode):
    x, y = sample(1200)
    fitted = MIFSiftSelector(mode=mode, top_k=1, conditional=["old"], keep_conditional=True).fit(
        x, y
    )
    assert fitted.required_features_ == ["old", "signal"]
    assert fitted.validate_input(x, strict=True).feature.tolist() == ["old", "signal"]
    assert (
        fitted.input_schema_.n_reference.max() < len(x)
        if mode != "select"
        else fitted.input_schema_.n_reference.min() == len(x)
    )
    plan = fitted.export_plan()
    pd.testing.assert_frame_equal(plan.transform(x[["signal", "old"]]), fitted.transform(x))
    with pytest.raises(ValueError, match="order"):
        fitted.validate_input(x.iloc[:, ::-1])


def test_portable_mask_positional_labels_for_numpy():
    x, y = sample()
    op = MIFSiftSelector(top_k=1).fit(x.to_numpy(), y.to_numpy())
    plan = op.export_plan()
    assert plan.required_features_ == [2]
    pd.testing.assert_frame_equal(
        plan.transform(pd.DataFrame(x.to_numpy())),
        pd.DataFrame(op.transform(x.to_numpy()), columns=[2]),
    )
