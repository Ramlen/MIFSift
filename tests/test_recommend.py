import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.metrics import average_precision_score

from mifsift import Config, recommend, select
from mifsift.consensus import aggregate


def data():
    rng = np.random.default_rng(413)
    n = 1600
    z = rng.normal(size=n)
    x = rng.normal(size=n)
    y = rng.binomial(1, expit(-3.2 + 0.6 * z + 2.2 * x))
    frame = pd.DataFrame(
        dict(
            old=z,
            signal=x,
            clone=x,
            noise=rng.normal(size=n),
            constant=1.0,
            cat=np.where(x > 0.5, "high", "low"),
            y=y,
            margin=-3.2 + 0.6 * z,
        )
    )
    frame.loc[::19, "cat"] = None
    return frame


SPLIT = np.arange(900), np.arange(900, 1250), np.arange(1250, 1600)
KW = dict(
    final_model="boost",
    device="cpu",
    cv=2,
    split=SPLIT,
    config=Config(iterations=12, depth=2, min_leaf=8),
    top_k=2,
)


def test_combined_ranks_family_weights_ties_and_abstention():
    rows = []
    for m, values in {
        "mi": [2.0, 1.0, 0.0],
        "raw_ap": [1.0, 2.0, np.nan],
        "raw_roc_auc": [1.0, 2.0, np.nan],
        "entropy": [9.0, 8.0, 7.0],
    }.items():
        for i, v in enumerate(values):
            rows.append(dict(method=m, feature=i, score=v, selected=v > 0, rank=i + 1))
    agg = aggregate(pd.DataFrame(rows), [0, 1, 2]).set_index("feature")
    assert agg.loc[0, "combined_score"] == pytest.approx((1 + 0.5) / 2)
    assert agg.loc[1, "combined_score"] == pytest.approx((2 / 3 + 1) / 2)
    assert agg.loc[2, "available_families"] == 1 and agg.loc[2, "combined_score"] == 0
    assert agg.loc[1, "combined_rank"] == 1 and agg.loc[1, "family_support"] == 2
    assert agg.loc[1, "support"] == 3
    df = data()
    r = select(df, "y", ["signal", "clone", "noise", "cat"], method=["mi", "raw_ap"], device="cpu")
    assert r.groupby("feature").combined_rank.nunique().eq(1).all()
    assert r.loc[r.feature.isin(["signal", "clone"]), "combined_score"].nunique() == 1
    assert r.loc[r.feature == "cat", "available_families"].eq(1).all()
    with_stats = select(
        df, "y", ["signal", "clone", "noise", "cat"], method=["mi", "stats", "raw_ap"], device="cpu"
    )
    np.testing.assert_allclose(
        r.combined_score, with_stats.loc[with_stats.method != "stats", "combined_score"]
    )


def test_unseen_audit_is_never_used_for_selection_or_preprocessing():
    df = data()
    cols = ["signal", "clone", "noise", "constant", "cat"]
    r = recommend(df, "y", cols, ["old"], method=["mi", "raw_ap", "ap"], **KW)
    assert "signal" in r.selected_features and "clone" not in r.selected_features
    assert r.ranking.set_index("feature").loc["clone", "duplicate_of"] == "signal"
    assert r.ranking.set_index("feature").loc["constant", "decision"] == "no_support"
    assert r.audit.iloc[0].gain > 0 and r.audit.iloc[0].metric == "ap"
    assert r.ranking.loc[r.ranking.recommended, "loss_if_removed"].gt(0).all()
    assert r.overview.iloc[-1].penalized_gain >= r.overview.penalized_gain.max() - 1e-12
    assert r.overview.n_scored.eq(len(SPLIT[1])).all()
    assert r.audit.n_scored.eq(len(SPLIT[2])).all()
    changed = df.copy()
    changed.loc[SPLIT[2], "y"] = 1 - df.loc[SPLIT[2], "y"]
    changed.loc[SPLIT[2], "cat"] = "new_value"
    changed.loc[SPLIT[2], "clone"] = 900.0
    other = recommend(changed, "y", cols, ["old"], method=["mi", "raw_ap", "ap"], **KW)
    assert r.selected_features == other.selected_features
    for attr in ("report", "ranking", "overview", "search"):
        pd.testing.assert_frame_equal(getattr(r, attr), getattr(other, attr))
    assert other.audit.iloc[0].gain != r.audit.iloc[0].gain


def test_baseline_labels_and_optional_audit_bootstrap(capsys):
    df = data()
    y = np.where(df.y, "fraud", "ok")
    r = recommend(
        df,
        y,
        ["signal", "noise"],
        positive_label="fraud",
        baseline="margin",
        p_value=True,
        n_bootstrap=29,
        columns=["feature", "q_value"],
        selected_only=True,
        **KW,
    )
    assert capsys.readouterr().out.count("p-value") == 1
    assert list(r.report) == ["feature", "q_value"] and r.ranking.recommended.all()
    a = r.audit.iloc[0]
    assert 0 < a.p_value <= 1 and a.q_value == a.p_value and a.ci_low <= a.ci_high
    assert a.frozen_score == pytest.approx(
        average_precision_score(df.y.iloc[SPLIT[2]], df.margin.iloc[SPLIT[2]])
    )
    assert a.gain_vs_frozen == pytest.approx(a.score - a.frozen_score)
    assert a.positives == df.y.iloc[SPLIT[2]].sum()


@pytest.mark.parametrize(
    "final_metric", ["logloss", "roc_auc", "pr_auc", "precision_at_k", "recall_at_fpr"]
)
def test_metric_direction_and_array_columns(final_metric):
    df = data()
    r = recommend(
        df[["old", "signal", "noise"]].to_numpy(),
        df.y.to_numpy(),
        conditional=[0],
        method=["mi", "raw_apr"],
        final_metric=final_metric,
        **KW,
    )
    assert set(r.ranking.feature) == {1, 2}
    assert set(r.overview.method) == {"mi", "raw_ap", "combined", "final"}
    a = r.audit.iloc[0]
    assert a.gain == pytest.approx(
        (a.score - a.baseline) * (-1 if final_metric == "logloss" else 1)
    )
    assert "p_value" not in r.audit


def test_group_splits_and_cluster_audit():
    df = data()
    groups = np.arange(len(df)) // 10
    # The last group identifier does not occur in the audit partition.
    r = recommend(
        df,
        "y",
        ["signal", "noise"],
        groups=groups,
        method="newton",
        p_value=True,
        n_bootstrap=19,
        **{**KW, "split": (np.arange(700, 1600), SPLIT[1] - 550, np.arange(350))},
    )
    assert "cluster" in r.audit.iloc[0].p_method
    auto = recommend(df, "y", ["signal"], groups=groups, method="newton", **{**KW, "split": None})
    assert auto.audit.iloc[0].n_train + auto.audit.iloc[0].n_scored == len(df)
    with pytest.raises(ValueError, match="Groups overlap"):
        recommend(df, "y", ["signal"], groups=np.arange(len(df)) // 13, **KW)


def test_empty_recommendation_is_allowed():
    df = data()
    for method, penalty in [("entropy", 0), ("mi", 2.0)]:
        r = recommend(df, "y", ["signal", "constant"], method=method, min_gain=penalty, **KW)
        assert (
            not r.selected_features
            and r.audit.iloc[0].status == "empty"
            and r.audit.iloc[0].gain == 0
        )
        assert not r.ranking.recommended.any()


def test_explicit_masks_and_automatic_split():
    df = data()
    mask = [np.isin(np.arange(len(df)), i) for i in SPLIT]
    a = recommend(df, "y", ["signal", "noise"], **KW)
    b = recommend(df, "y", ["signal", "noise"], **{**KW, "split": mask})
    pd.testing.assert_frame_equal(a.audit, b.audit)
    auto = recommend(df, "y", ["signal", "noise"], **{**KW, "split": None})
    assert auto.audit.iloc[0].n_screen == 960 and auto.audit.iloc[0].n_tune == 320


def test_catboost_frozen_margin_and_model_agree():
    cb = pytest.importorskip("catboost")
    df = data()
    # Train the reference on an independent sample, never the audit or discovery rows.
    rng = np.random.default_rng(774)
    old = pd.DataFrame({"old": rng.normal(size=300)})
    y = rng.binomial(1, expit(old.old.to_numpy() - 2))
    base = cb.CatBoostClassifier(
        iterations=5, allow_writing_files=False, verbose=False, thread_count=2
    ).fit(old, y)
    frozen = base.predict(df[["old"]], prediction_type="RawFormulaVal")
    kw = {**KW, "final_model": "catboost", "conditional": ["old"], "method": ["raw_ap", "catboost"]}
    a = recommend(df, "y", ["signal", "noise"], baseline=base, **kw)
    b = recommend(
        df, "y", ["signal", "noise"], baseline=expit(frozen), baseline_kind="probability", **kw
    )
    assert a.selected_features == b.selected_features and "signal" in a.selected_features
    np.testing.assert_allclose(a.audit.gain, b.audit.gain)
    assert a.audit.iloc[0].baseline == a.audit.iloc[0].frozen_score
    assert a.audit.iloc[0].gain > 0


@pytest.mark.parametrize(
    "bad",
    [
        {"split": (np.arange(700), np.arange(699, 900), np.arange(900, 1600))},
        {"split": (np.arange(50), np.arange(100, 200))},
        {"split": (np.arange(50), np.arange(100, 200), np.array([500]))},
        {"final_metric": "bad"},
        {"final_model": "bad"},
        {"min_gain": -1.0},
        {"shortlist_size": 0},
        {"stability": -0.5},
        {"stability_blocks": 0},
        {"top_k": -1},
        {"columns": "none"},
    ],
)
def test_bad_arguments(bad):
    with pytest.raises(ValueError):
        recommend(data(), "y", ["signal"], **{**KW, **bad})


def test_stability_can_prune_and_does_not_change_screen():
    df = data()
    kw = dict(method="mi", **KW)
    basic = recommend(df, "y", ["signal", "noise"], **kw)
    strict = recommend(df, "y", ["signal", "noise"], stability=1000.0, **kw)
    assert basic.overview.stability_blocks.eq(0).all()
    assert strict.overview.stability_blocks.between(2, 5).all()
    assert "signal" in basic.selected_features and not strict.selected_features
    assert "unstable" in set(strict.ranking.decision)
    assert strict.search.block_se.max() > 0
    pd.testing.assert_frame_equal(basic.report, strict.report)
    no_blocks = recommend(df, "y", ["signal", "noise"], stability=1.0, stability_blocks=1, **kw)
    pd.testing.assert_frame_equal(no_blocks.audit, basic.audit)


def test_group_stability_partitions_are_disjoint():
    from types import SimpleNamespace

    from mifsift.validation import stability_parts

    d = SimpleNamespace(y=np.tile([0, 1], 300), groups=np.tile(np.arange(15), 40))
    blocks = stability_parts(d, np.arange(600), 5)
    assert len(blocks) == 5
    np.testing.assert_array_equal(np.sort(np.concatenate(blocks)), np.arange(600))
    for block in blocks:
        assert np.isin(d.groups, d.groups[block]).sum() == len(block)
    d.y[:590] = 0
    assert not stability_parts(d, np.arange(600), 5)
