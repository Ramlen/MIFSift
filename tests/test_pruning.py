import numpy as np
import pandas as pd
import pytest

import mifsift as ms


def data(n=1800):
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(2, n))
    df = pd.DataFrame(dict(a=a, b=b, copy=a, y=rng.binomial(1, 1 / (1 + np.exp(2 - a - b)))))
    df.index = np.arange(n) // 2
    return df


def test_signed_diagnostics_vif_and_no_mutation():
    frame = data().drop(columns="y")
    frame["negative"] = -frame.a
    frame["flag"] = frame.a > 0
    frame["flag2"] = frame.flag.astype(int)
    backup = frame.copy()
    report = ms.dependence_report(
        frame, method=["pearson", "cramers_v", "kendall", "vif"], categorical=["flag2"], threshold=1
    )
    assert set(report.method) == {"pearson", "cramers_v", "kendall"}
    assert report[report.right == "negative"].value.eq(-1).all()
    assert report.cluster.nunique() == 2
    assert report.attrs["high_vif"] == ["a", "copy", "negative"]
    assert np.isinf(report.attrs["vif"]["a"])
    pd.testing.assert_frame_equal(frame, backup)


@pytest.mark.parametrize("strategy", ["relevance", "stability", "cluster", "cost", "model"])
def test_copies_priority_and_order(strategy):
    frame = data()
    options = {"strategy": strategy}
    if strategy == "cost":
        options["costs"] = {"copy": 5, "a": 1, "b": 2}
    result = ms.prune_redundancy(frame, "y", **options)
    assert list(result.feature) == ["a", "b", "copy"]
    assert result.loc[result.dropped, "feature"].tolist() == ["copy"]
    assert result.selected.equals(~result.dropped)
    row = result.loc[result.dropped].iloc[0]
    assert row.loss == 0 and row.representative == "a"
    assert row.before == row.without
    assert result.attrs["initial_value"] == result.attrs["final_value"]
    assert set(result.attrs["edges"][0]) == {"left", "right", "method", "value", "strength"}
    kept = ms.prune_redundancy(frame, "y", **options, selected_only=True)
    assert list(kept.feature) == ["a", "b"]


def test_conditionals_and_array_columns():
    frame = data().to_numpy()
    rep = ms.prune_redundancy(frame, 3, conditional=2, features=[0, 1], method="pearson")
    assert rep.feature.tolist() == [0, 1]
    assert rep.representative.iloc[0] == 2 and rep.dropped.tolist() == [True, False]
    assert rep.attrs["conditional"] == (2,)
    diag = ms.dependence_report(frame, features=[0, 2], method="pearson")
    assert diag.iloc[0].value == 1


def test_time_ties_and_no_validation_leak_in_detection_or_priorities():
    df = data(1000)
    df["at"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.arange(len(df)) // 100, unit="h")
    rep = ms.prune_redundancy(df, "y", time="at", strategy="stability")
    assert rep.attrs["discovery_rows"] == 700
    assert rep.attrs["validation_rows"] == 300
    assert "at" not in set(rep.feature)
    changed = df.copy()
    changed.iloc[700:, 2] = np.random.default_rng(19).normal(size=300)
    changed.iloc[700:, 3] = 0
    later = ms.prune_redundancy(changed, "y", time="at", strategy="stability")
    assert rep.attrs["edges"] == later.attrs["edges"]
    np.testing.assert_allclose(rep.priority, later.priority, equal_nan=True)
    assert not later.dropped.any() and "insufficient_support" in set(later.reason)
    with pytest.raises(ValueError, match="sorted"):
        ms.prune_redundancy(df.iloc[::-1], "y", time="at")


def test_tiny_difference_retains_signal():
    rng = np.random.default_rng(98)
    x = rng.normal(size=4000)
    delta = rng.normal(size=len(x))
    df = pd.DataFrame({"first": x, "second": x + 1e-5 * delta})
    result = ms.prune_redundancy(df, (delta > 1.2).astype(int), method="pearson", max_loss=0.01)
    assert result.selected.all()
    last = result.iloc[-1]
    assert last.strength > 0.99999
    assert last.reason == "useful_contrast" and last.contrast > 0.9


def test_vif_only_rescans_after_drop():
    df = data()
    df["sum"] = df.a + df.b
    rep = ms.prune_redundancy(
        df,
        "y",
        ["a", "b", "sum"],
        method="vif",
        strategy="cost",
        costs=dict(a=1, b=1, sum=2),
        max_loss=1,
    )
    assert rep.dropped.tolist() == [False, False, True]
    assert np.isinf(rep.vif).all() and rep.attrs["edges"] == []
    assert list(rep.reason[:2]) == ["vif_resolved"] * 2


def test_chain_cluster_prefers_central_column():
    rng = np.random.default_rng(22)
    a, b = rng.normal(size=(2, 2000))
    df = pd.DataFrame({"left": a, "center": a + b, "right": b})
    rep = ms.prune_redundancy(
        df, (a + b > 1).astype(int), strategy="cluster", method="pearson", threshold=0.6, max_loss=1
    )
    assert rep.cluster.nunique() == 1
    assert rep.selected.tolist() == [False, True, False]
    assert rep.loc[rep.dropped, "representative"].eq("center").all()


def test_metric_data_and_cumulative_loss_budget():
    df = data()
    df["another"] = df.a
    df["money"] = np.arange(len(df))
    calls = []

    def cost(y, p, *, amount):
        np.testing.assert_array_equal(amount, np.arange(1350, 1800))
        assert len(y) == len(p) == len(amount)
        calls.append(True)
        return len(calls) * 0.01

    result = ms.prune_redundancy(
        df,
        "y",
        method="pearson",
        metric=cost,
        metric_data=dict(amount="money"),
        greater_is_better=False,
        max_loss=0.015,
    )
    assert len(calls) == 3
    assert "money" not in set(result.feature)
    assert result.dropped.sum() == 1 and "quality_loss" in set(result.reason)
    assert result.attrs["final_value"] == 0.02


def test_subsampled_categories_and_multiclass():
    df = data()
    df["x"] = pd.array((df.a > 0).astype(int), dtype="Int64")
    df.loc[::15, "x"] = None
    df["cat"] = df.x.astype("string")
    df["y"] = np.arange(len(df)) % 3
    result = ms.prune_redundancy(
        df, "y", ["x", "cat"], categorical=["x"], max_rows=512, method="cramers_v"
    )
    assert result.attrs["metric"] == "macro_ap"
    assert result.attrs["discovery_rows"] == 384
    assert result.dropped.sum() == 1
    assert result.attrs["edges"][0]["method"] == "cramers_v"


@pytest.mark.parametrize(
    "options",
    [
        dict(strategy="cost"),
        dict(threshold=np.nan),
        dict(vif_threshold=1),
        dict(max_loss=-0.1),
        dict(method=["pearson", "pearson"]),
        dict(method="mi"),
        dict(validation_fraction=0),
        dict(max_rows=1),
        dict(strategy="automatic"),
        dict(config=2),
        dict(method=[]),
    ],
)
def test_bad_options(options):
    with pytest.raises(ValueError):
        ms.prune_redundancy(data(), "y", **options)


@pytest.mark.parametrize("effort", ["light", "medium", "heavy"])
def test_auto_checks_tournament_only_and_keeps_audit_separate(effort):
    df = data(3000).rename(columns={"y": "fraud"})
    op = ms.auto_select(df, "fraud", effort=effort)
    check = op.redundancy_
    assert list(check.feature) == list(op.trials_.loc[op.trials_.winner, "features"].iloc[0])
    assert op.selected_features_ == check.loc[check.selected, "feature"].tolist()
    assert op.steps_.method.tolist()[-2] == "redundancy"
    assert list(op.transform(df)) == op.selected_features_
    assert check.dropped.dtype == bool
    if effort == "light":
        assert op.cleaning_.set_index("feature").loc["copy", "duplicate_of"] == "a"
        assert "copy" not in set(check.feature)
        legacy = ms.auto_select(df, "fraud", effort=effort, tabular=False)
        assert legacy.redundancy_.dropped.any()
        assert "redundant" in set(legacy.report_.reason)
    changed = df.copy()
    changed.iloc[2400:, -1] = 0
    with pytest.warns(ms.UnconfirmedSelectionWarning):
        later = ms.auto_select(changed, "fraud", effort=effort)
    pd.testing.assert_frame_equal(later.redundancy_, check)
    assert "Проверка избыточности" in op.to_html()


def test_unseen_representative_levels_keep_numeric_candidate():
    df = data(1200)
    df["month"] = np.where(df.a > 0, "Jan", "Feb")
    df["rate"] = np.where(df.a > 0, 0.1, 0.2)
    df.iloc[900:, df.columns.get_loc("month")] = "Mar"
    report = ms.prune_redundancy(df, "y", "rate", conditional="month", method="eta")
    row = report.iloc[0]
    assert row.strength == 1 and row.unseen_share == 1
    assert row.selected and row.reason == "unseen_levels"


def test_auto_protects_late_block_against_overall_tuning_gain(monkeypatch):
    from mifsift.auto_search import _Probe
    from mifsift.redundancy import _Check, _reduce

    frame = data(1200)
    p = _Probe({"a": frame.a, "copy": frame["copy"]}, frame.y.to_numpy(), 600, 900, 1 << 20)

    def score(names, residual=None, *, include_blocks=False):
        assert include_blocks
        if len(names) == 2:
            return 0.3, 0.3, np.array([0.3, 0.3, 0.3])
        return 0.4, 0.4, np.array([0.6, 0.4, 0.2])

    monkeypatch.setattr(p, "evaluate", score)
    result = _reduce(
        frame[["a", "copy"]].iloc[:600],
        set(),
        dict(methods=("pearson",), threshold=0.95, vif_threshold=10.0),
        ["a", "copy"],
        set(),
        _Check(p, automatic=True),
        "cluster",
        lambda names: {},
        0.0,
    )
    assert result.selected.all()
    assert result.reason.iloc[-1] == "block_loss"
    assert result.worst_block_loss.iloc[-1] == pytest.approx(0.1)
