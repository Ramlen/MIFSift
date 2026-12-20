import numpy as np
import pandas as pd
import pytest

from mifsift import Config, select


@pytest.fixture
def frame():
    rng = np.random.default_rng(341)
    t = pd.DataFrame(
        {
            "signal": rng.normal(size=400),
            "noise": rng.normal(size=400),
            "old": rng.integers(0, 4, 400),
            "const": 1.0,
        }
    )
    t["target"] = (t.signal > 1).astype(int)
    t["old_copy"] = t.old
    return t


def test_consistent_long_report_and_input_immutability(frame):
    before = frame.copy(deep=True)
    names = ["mi", "stats", "newton", "ap", "tree", "boost"]
    a = select(frame, "target", conditional=["old"], method=names, device="cpu", top_k=1, cv=2)
    assert a.method.unique().tolist() == names and len(a) == 4 * len(names)
    assert (a.groupby("method").selected.sum() == 1).all()
    assert a[a.selected].feature.unique().tolist() == ["signal"]
    assert not a[a.feature.isin(["old_copy", "const"])].selected.any()
    pd.testing.assert_frame_equal(frame, before)
    for name in names:
        b = select(frame, "target", conditional=["old"], method=name, device="cpu", top_k=1, cv=2)
        np.testing.assert_allclose(a.loc[a.method == name, "score"], b.score, atol=1e-10)


def test_only_selected_stays_typed_when_empty(frame):
    r = select(frame, frame.target, features=["const"], device="cpu", selected_only=True)
    assert not len(r) and {"method", "mi", "rank", "selected"} <= set(r)


def test_numpy_object_mixture():
    x = np.array([[1.0, "a"], [None, "b"], [3.0, "b"], [2.0, None]] * 12, dtype=object)
    t = select(x, [0, 1, 1, 0] * 12, device="cpu").set_index("feature")
    assert t.loc[0, "kind"] == "numeric" and t.loc[1, "kind"] == "categorical"
    np.testing.assert_allclose(t.missing_rate, 0.25)


@pytest.mark.parametrize(
    "overrides",
    [
        dict(features=["target"]),
        dict(conditional=["target"]),
        dict(features=["old"], conditional=["old"]),
        dict(features=["signal", "signal"]),
        dict(features=[]),
        dict(method="unknown"),
        dict(device="gpu"),
        dict(method=["mi", "mi"]),
        dict(n_permutations=-1),
        dict(alpha=0),
        dict(min_score=-1),
        dict(baseline_kind="probability", baseline=np.full(400, 1.1)),
        dict(positive_label=4),
        dict(cv=[([0, 1], [1, 2])], method="tree"),
    ],
)
def test_bad_arguments(frame, overrides):
    with pytest.raises(ValueError):
        select(frame, "target", **overrides)


def test_index_alignment_and_null_target(frame):
    with pytest.raises(ValueError, match="index"):
        select(frame, frame.target[::-1])
    with pytest.raises(ValueError, match="missing"):
        select(frame, frame.target.astype(float).mask(frame.index == 1))
    with pytest.raises(ValueError, match="index"):
        select(frame, "target", baseline=frame.noise[::-1])


def test_group_leakage_and_rare_class(frame):
    tr, va = np.arange(200), np.arange(200, 400)
    with pytest.raises(ValueError, match="Groups"):
        select(frame, "target", method="tree", cv=[(tr, va)], groups=np.arange(400) % 4)
    t = select(frame, "target", method="tree", cv=2, groups=np.arange(400) // 5)
    assert t.n_scored.eq(400).all()
    with pytest.raises(ValueError, match="rarest"):
        select(frame, np.arange(400) == 1, method="tree", cv=3)


def test_multiple_time_holdouts(frame):
    cv = [(np.arange(200), np.arange(210, 300)), (np.arange(300), np.arange(310, 400))]
    t = select(frame, "target", method=["ap", "tree"], cv=iter(cv), device="cpu")
    assert t.n_scored.eq(180).all() and t.folds.eq(2).all()


def test_ext_scores_alone_condition_filters(frame):
    y = frame.target.to_numpy()
    r = select(frame, "target", baseline=y * 2.0 - 1.0, features=["signal"], device="cpu")
    assert r.iloc[0].score == 0 and r.iloc[0].conditioning == "joint_bins"


def test_categorical_levels_never_ranked_by_integer_label(frame):
    frame["tag"] = frame.target.map({0: "last", 1: "first"})
    t = select(
        frame, "target", features=["tag"], method=["pearson", "spearman", "kendall"], device="cpu"
    )
    assert t.metric.eq("eta").all()
    np.testing.assert_allclose(t.score, 1.0)


def test_missing_and_sentinel_are_distinct():
    y = np.tile([0, 1], 100)
    t = select(pd.DataFrame({"x": np.where(y, "__NA__", None)}), y, device="cpu")
    assert np.isclose(t.iloc[0].nmi, 1)


def test_config_has_bounds():
    for kwargs in (
        {"bins": 1},
        {"max_categories": 256},
        {"fdr": "bogus"},
        {"row_batch_size": 0},
        {"max_fpr": 1.1},
        {"l2": 0},
        {"mine_loss": "not_a_loss"},
    ):
        with pytest.raises(ValueError):
            Config(**kwargs)


def test_neural_install_hint_without_torch(frame, monkeypatch):
    from mifsift import devices

    monkeypatch.setattr(devices, "find_spec", lambda module: None)
    with pytest.raises(ImportError, match=r"mifsift\[torch\]"):
        select(frame, "target", method="mine", device="cpu")
