"""Public contracts for history discovery, scoring and reproducible transformation."""

import pickle
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import false_discovery_control
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline

from mifsift import Config, SequenceSelector, select, select_sequences
from mifsift.sequence_plan import generate, materialize, sources_for

CFG = Config(iterations=5, bins=5, feature_batch_size=3)
SMALL = dict(config=CFG, device="cpu", windows=[2, 4], aggregations=["mean", "max", "std"])


def arrays(n=900):
    rng = np.random.default_rng(744)
    x = rng.normal(size=(n, 8))
    old = rng.normal(size=n)
    y = (x[:, -4:].sum(axis=1) + old + rng.normal(size=n) > 1.5).astype(int)
    return pd.DataFrame(dict(x=list(x), old=old, now=x[:, 0])), y


def test_information_grid_matches_tabular_including_fdr_and_intervals(capsys):
    frame, y = arrays()
    frame.index = 3 + np.arange(len(y)) // 2
    kw = dict(
        conditional=["old"],
        method="mi",
        top_k=None,
        p_value=True,
        n_bootstrap=49,
        alpha=0.1,
        filter_by_q=True,
    )
    table = select_sequences(frame, y, "x", **SMALL, **kw)
    assert capsys.readouterr().out.count("p-value") == 1
    expanded = {}
    x = np.stack(frame.x)
    for n in (2, 4):
        for agg in ("mean", "max", "std"):
            expanded[f"x__{agg}__{n}"] = getattr(np, agg)(x[:, -n:], axis=1)
    direct = select(
        pd.DataFrame(expanded).assign(old=frame.old.to_numpy()), y, **kw, device="cpu", config=CFG
    )
    for field in ("score", "mi", "p_value", "q_value", "ci_low", "ci_high", "selected"):
        np.testing.assert_allclose(
            table.set_index("feature")[field].sort_index(),
            direct.set_index("feature")[field].sort_index(),
        )
    np.testing.assert_allclose(table.q_value, false_discovery_control(table.p_value))
    assert table.iloc[0].feature == "x__mean__4"
    assert table.attrs["n_candidates"] == 6
    row = table[table.feature == "x__mean__4"].iloc[0]
    simple = select(
        pd.DataFrame(expanded).assign(old=frame.old.to_numpy()),
        y,
        features=["x__mean__4"],
        conditional=["old", "x__mean__2"],
        device="cpu",
        config=CFG,
    )
    assert row.incremental_mi == pytest.approx(simple.mi.iloc[0])
    assert row.previous_window == 2


def test_incremental_given_multiple_domains_and_reset():
    frame, y = arrays(420)
    frame["ts"] = pd.date_range("2020", periods=len(frame), freq="h")
    frame["past"] = [ts - pd.to_timedelta(np.arange(8, 0, -1), unit="h") for ts in frame.ts]
    frame["z"] = frame.x
    r = select_sequences(
        frame,
        y,
        ["x", "z"],
        time="ts",
        timestamps="past",
        method="conditional_mi",
        windows=["5h", 3, 5, "3h"],
        aggregations="mean",
        device="cpu",
    )
    assert len(r) == 8
    for _, rows in r.groupby("sequence"):
        a = rows.set_index("window")
        assert a.loc[5, "incremental_mi"] == pytest.approx(a.loc["5h", "incremental_mi"])
        assert a.loc["5h", "previous_window"] == "3h"
        assert np.isnan(a.loc[3, "incremental_mi"]) and np.isnan(a.loc["3h", "incremental_mi"])
    limited = select_sequences(
        frame,
        y,
        "x",
        method="mi",
        windows=[3, 5],
        aggregations="mean",
        config=Config(max_strata=2),
        device="cpu",
    )
    assert limited.incremental_mi.isna().all()


def test_window_shift_and_duration_boundaries_including_missing_values():
    now = pd.Timestamp("2024-01-03T15:00:00Z")
    f = pd.DataFrame(
        dict(
            x=[[77, 2, 4, 10, 20], [np.nan, 1.0, 2.0, 3.0], [0, 0, 1, 1]],
            now=[now] * 3,
            current=[60, 6, 2],
        )
    )
    f["past"] = [now - pd.to_timedelta(np.arange(len(a), 0, -1), unit="h") for a in f.x]
    sources = sources_for(f, "x", None, "now", "past", "oldest_first", "current")
    names = ["mean", "mean_shift", "mean_ratio", "current_delta", "current_ratio"]
    recipes = [
        r
        for r, _, _ in generate(
            f, sources, [2, "2h", None], names, "interpretable", np.arange(3), 2
        )
    ]
    out = materialize(f, recipes, 2)
    assert not any("mean_shift__all" in key for key in out)
    np.testing.assert_allclose(out["x__mean_shift__2h"], [12, 1.5, 1])
    np.testing.assert_allclose(out["x__mean_ratio__2"], [5, 2.5, np.nan])
    np.testing.assert_allclose(out["x__current_delta__2"], [45, 3.5, 1])
    np.testing.assert_allclose(out["x__current_ratio__2"], [4, 2.4, 2])
    for agg in names:
        np.testing.assert_allclose(out[f"x__{agg}__2"], out[f"x__{agg}__2h"])
    rev = f.copy()
    for c in ("x", "past"):
        rev[c] = rev[c].map(lambda v: v[::-1])
    reverse = [replace(r, source=replace(r.source, order="newest_first")) for r in recipes]
    pd.testing.assert_frame_equal(out, materialize(rev, reverse, 3))


def test_history_transform_is_frozen_and_uses_no_future_rows():
    f, y = arrays(480)
    sel = SequenceSelector(
        ["x"], method="mi", conditional=["old"], keep_conditional=True, top_k=2, **SMALL
    )
    assert clone(sel).get_params()["sequences"] == ["x"]
    got = sel.fit_transform(f, y)
    assert (
        got.columns.tolist()
        == list(sel.get_feature_names_out())
        == ["old", *sel.selected_features_]
    )
    assert "x__mean__4" in got
    np.testing.assert_allclose(got["x__mean__4"], np.stack(f.x)[:, -4:].mean(1))
    other = f.iloc[:20].copy()
    other["x"] = [[1.0, 3.0, 5.0, 7.0]] * 20
    frozen = pickle.loads(pickle.dumps(sel))
    assert (frozen.transform(other)["x__mean__4"] == 4).all()
    assert not any(isinstance(v, pd.DataFrame) and len(v) == len(f) for v in vars(frozen).values())
    pipe = make_pipeline(clone(sel), SimpleImputer(), LogisticRegression()).fit(f[:320], y[:320])
    assert pipe.predict_proba(f[320:]).shape == (160, 2)
    with pytest.raises(ValueError, match="input_features"):
        sel.get_feature_names_out(["bad"])
    with pytest.raises(ValueError):
        sel.fit(f, np.ones(len(y)))
    assert not hasattr(sel, "selected_features_")


def test_duration_and_entity_context_equal_one_pass():
    n = 630
    rng = np.random.default_rng(90)
    f = pd.DataFrame(
        dict(
            value=rng.normal(size=n),
            entity=np.arange(n) % 3,
            ts=pd.date_range("2024", periods=n, freq="h"),
        )
    )
    f.index = np.arange(n)[::-1]
    y = (f.value.shift(3).fillna(0) + rng.normal(size=n) > 0.5).astype(int)
    kw = dict(
        entity="entity",
        time="ts",
        current=True,
        method="mi",
        windows=[3, "12h"],
        aggregations=["mean", "current_delta", "last", "mean_ratio"],
        top_k=None,
        device="cpu",
    )
    sel = SequenceSelector("value", **kw).fit(f[:420], y.iloc[:420])
    got = sel.transform(f[420:], context=f[:420])
    assert "value__last__3" in got
    pd.testing.assert_frame_equal(got, sel.transform(f).iloc[420:])
    changed = f.copy()
    changed.iloc[480:, 0] = 1e6
    pd.testing.assert_frame_equal(sel.transform(changed)[:480], sel.transform(f)[:480])
    mixed = sel.transform(f.sample(frac=1, random_state=4)).loc[f.index]
    pd.testing.assert_frame_equal(mixed, sel.transform(f))
    with pytest.raises(ValueError, match="earlier"):
        sel.transform(f[420:], context=f[:421])


def test_window_discovery_and_inclusion_of_kernels():
    frame, y = arrays(360)
    opts = dict(method="mi", current={"x": "now"}, device="cpu")
    plain = select_sequences(frame, y, "x", **opts)
    all_features = select_sequences(frame, y, "x", feature_set="all", **opts)
    assert plain.interpretable.all() and set(plain.window) == {3, 5, "all"}
    assert set(plain.feature) < set(all_features.feature)
    assert all_features[~all_features.interpretable].aggregation.str.startswith("conv_").all()
    assert set(plain[plain.aggregation.str.startswith("current_")].aggregation) == {
        "current_delta",
        "current_ratio",
        "current_zscore",
        "current_robust_zscore",
    }
    selected = select_sequences(
        frame,
        y,
        "x",
        method="mi",
        aggregations=["mean"],
        windows=[4],
        columns=["feature", "coverage"],
        selected_only=True,
        device="cpu",
    )
    assert list(selected) == ["feature", "coverage"] and len(selected) == 1
    assert selected.attrs["features_to_add"] == ["x__mean__4"]


def test_auto_locked_audit_and_no_history_depth_lookahead():
    frame, y = arrays(1300)
    n = len(frame)
    opts = dict(
        method="auto",
        windows="auto",
        aggregations=["mean", "last", "std"],
        device="cpu",
        config=CFG,
        top_k=3,
        shortlist_size=6,
        final_methods=["mi", "anova"],
        on_failure="reject",
    )
    model = SequenceSelector(
        "x",
        options=dict(shortlist_size=6, final_methods=["mi", "anova"], on_failure="reject"),
        device="cpu",
        top_k=3,
        config=CFG,
        aggregations=["mean", "last", "std"],
    ).fit(frame, y)
    table = model.report_
    assert model.recommendation_ is not None
    assert table.attrs["audit"]["n_scored"] == 260 and table.attrs["n_discovery"] == 780
    assert table.attrs["audit"]["gain"] > 0
    assert set(model.selected_features_) == set(model.recommendation_.features_to_add)
    assert table.reason.eq("duplicate_window").sum() == 2
    assert table.shortlisted.sum() <= 6
    changed = frame.copy()
    changed.loc[n * 4 // 5 :, "x"] = pd.Series(
        [[4.0] * 140] * (n // 5), index=changed.index[-n // 5 :]
    )
    y2 = y.copy()
    y2[-n // 5 :] = 1 - y2[-n // 5 :]
    altered = select_sequences(changed, y2, "x", **opts)
    assert set(table.feature) == set(altered.feature)
    assert set(table[table.proposed].feature) == set(altered[altered.proposed].feature)
    assert not altered.selected.any()


def test_final_metric_and_margin_follow_sorted_events():
    f, y = arrays(720)
    f["ts"] = pd.date_range("2025", periods=len(y), freq="h")
    f["cost"] = 1 + np.arange(len(y))
    f["target"] = y
    f["score"] = f.old * 0.08
    frame = f.sample(frac=1, random_state=123)
    calls = []

    def weighted(y_true, y_score, *, amount):
        calls.append(len(amount))
        np.testing.assert_array_equal(y_true, y[amount - 1])
        return log_loss(y_true, y_score, sample_weight=amount)

    table = select_sequences(
        frame,
        "target",
        "x",
        baseline="score",
        metric=weighted,
        metric_data={"amount": "cost"},
        greater_is_better=False,
        method="auto",
        time="ts",
        final_methods=["mi", "anova"],
        label_delay="2h",
        **SMALL,
    )
    assert calls and table.attrs["audit"]["metric"] == "custom"
    assert table.attrs["audit"]["n_screen"] == 430
    assert table.attrs["audit"]["n_tune"] == 142
    assert table.attrs["audit"]["n_scored"] == 144


def test_sparse_and_empty_data_do_not_produce_spurious_selections():
    frame, y = arrays(250)
    frame["x"] = [[]] * len(frame)
    out = select_sequences(frame, y, "x", method="auto", min_coverage=0.5, **SMALL)
    assert out.reason.eq("low_coverage").all()
    assert not out.selected.any() and out.attrs["audit"]["decision"] == "empty"
    s = SequenceSelector("x", method="mi", **SMALL).fit(frame, y)
    assert s.transform(frame).shape == (250, 0)


@pytest.mark.parametrize(
    "opts",
    [
        dict(windows=[0]),
        dict(windows=[3, 3]),
        dict(windows=["1h", "60min"]),
        dict(windows=["3M"]),
        dict(aggregations=["mean_ratio"], windows=[None]),
        dict(feature_set="unknown"),
        dict(aggregations=["conv_rise_d1_max"]),
        dict(aggregations=["current_ratio"]),
        dict(order="unsorted"),
        dict(min_coverage=1.1),
        dict(filter_by_q=True),
        dict(current=True),
        dict(target_history="x"),
        dict(label_lags=0),
        dict(columns=["undefined"]),
    ],
)
def test_bad_options(opts):
    frame, y = arrays(150)
    with pytest.raises(ValueError):
        select_sequences(frame, y, "x", method="mi", device="cpu", **opts)


def test_long_history_can_add_to_current_amount_and_ignore_unselected_inputs():
    rng = np.random.default_rng(42)
    f = pd.DataFrame(
        dict(
            s=rng.normal(size=500),
            client=np.arange(500) % 7,
            at=pd.date_range("2020", periods=500, freq="h"),
        )
    )
    y = (f.s.shift(7).fillna(0) + rng.normal(size=500) > 0.7).astype(int)
    s = SequenceSelector(
        "s",
        entity="client",
        time="at",
        method="mi",
        conditional=["s"],
        keep_conditional=True,
        current=True,
        windows=[5],
        aggregations=["last"],
        device="cpu",
    )
    values = s.fit_transform(f, y)
    assert list(values) == ["s", "s__last__5"]
    np.testing.assert_allclose(values["s__last__5"], f.s.shift(7))
    assert s.report_.aggregation_ms.ge(0).all()
    f, y = arrays()
    fs = SequenceSelector("x", method="mi", current="now", **SMALL).fit(f, y)
    pd.testing.assert_frame_equal(fs.transform(f), fs.transform(f.drop(columns="now")))


def test_targets_are_protected_and_label_availability_is_opt_in():
    f, y = arrays()
    f["label"] = y
    with pytest.raises(ValueError, match="current"):
        select_sequences(f, "label", "x", method="mi", current="label", **SMALL)
    with pytest.raises(ValueError, match="current"):
        select_sequences(f, y, "x", method="mi", current="label", **SMALL)
    with pytest.raises(ValueError, match="label_available_at"):
        select_sequences(f, y, "x", method="transfer_entropy", **SMALL)
    f["date"] = pd.date_range("2026", periods=len(f), freq="h")
    f["availability"] = f.date + pd.Timedelta("5h")
    a = select_sequences(
        f, y, "x", method="mi", time="date", label_available_at="availability", **SMALL
    )
    b = select_sequences(f, y, "x", method="mi", time="date", **SMALL)
    pd.testing.assert_frame_equal(
        a.drop(columns="aggregation_ms"), b.drop(columns="aggregation_ms")
    )


def test_scalar_methods_and_multiple_series():
    frame, y = arrays()
    frame["other"] = frame.x.map(lambda x: x[::-1])
    out = select_sequences(frame, y, ["x", "other"], method="anova", top_k=3, **SMALL)
    assert len(out) == 12 and out.selected.sum() == 3
    assert out.sequence.nunique() == 2 and out.method.eq("anova").all()
    assert out.iloc[0].feature == "x__mean__4"
    out = select_sequences(frame, y, "x", method="loco", metric="logloss", cv=2, **SMALL)
    assert out.folds.eq(2).all() and out.metric.eq("delta_logloss").all()
    with pytest.raises(ValueError, match="collision"):
        select_sequences(frame.assign(x__mean__2=0), y, "x", method="mi", **SMALL)


def test_full_catalogue_from_public_function():
    f, y = arrays(160)
    table = select_sequences(
        f,
        y,
        "x",
        current="now",
        windows=8,
        aggregations="all",
        feature_set="all",
        method="mi",
        device="cpu",
    )
    assert len(table) == 41 and table.interpretable.sum() == 29
    assert len(set(table.feature)) == 41 and table.score.notna().all()
    assert table.loc[table.aggregation == "conv_peak_d4_max", "coverage"].item() == 0
    assert table.loc[table.aggregation == "conv_peak_d1_ppv", "coverage"].item() == 1


@pytest.mark.parametrize("role", ["sequence", "entity", "conditional"])
def test_delayed_outcome_copy_is_not_a_source(role):
    rng = np.random.default_rng(42)
    y = np.repeat(rng.integers(0, 2, 50), 10)
    df = pd.DataFrame(
        dict(
            y=y, t=pd.date_range("2026", periods=len(y), freq="h"), id=0, x=rng.normal(size=len(y))
        )
    )
    with pytest.raises(ValueError, match="copy of the target"):
        select_sequences(
            df,
            y,
            "y" if role == "sequence" else "x",
            entity="y" if role == "entity" else "id",
            time="t",
            conditional=["y"] if role == "conditional" else None,
            label_delay="30d",
            method="mi",
            windows=[1],
            aggregations="last",
        )


def test_conditional_and_external_score_follow_tabular_contract():
    f, y = arrays()
    f["margin"] = f.old + 3 * y
    kwargs = dict(windows=[4], aggregations="mean", method="mi", device="cpu")
    scores = []
    for given in (["old"], ["old", "margin"], None):
        out = select_sequences(f, y, "x", conditional=given, baseline="margin", **kwargs)
        tabular = f.assign(agg=np.stack(f.x)[:, -4:].mean(axis=1))
        expected = select(
            tabular, y, ["agg"], conditional=given, baseline="margin", method="mi", device="cpu"
        )
        assert out.score.iloc[0] == pytest.approx(expected.score.iloc[0])
        scores.append(out.score.iloc[0])
    assert scores[0] > scores[1]


def test_auto_discovery_is_independent_of_future_reduction_algorithm():
    n = 1175
    frame = pd.DataFrame(
        dict(x=np.resize([0.1, 0.2], n), id=0, t=pd.date_range("2026", periods=n, freq="h"))
    )
    y = np.arange(n) % 2
    kwargs = dict(
        sequences="x",
        entity="id",
        time="t",
        windows=[100],
        aggregations="mean",
        final_methods=["mi"],
        on_failure="reject",
        config=Config(iterations=2),
        device="cpu",
    )
    a = select_sequences(frame, y, **kwargs)
    frame.loc[n * 4 // 5 :, "x"] = np.nan
    b = select_sequences(frame, y, **kwargs)
    assert a.score.iloc[0] == b.score.iloc[0]
    assert a.proposed.iloc[0] == b.proposed.iloc[0]


def test_purged_and_skipped_operations_remain_in_long_history():
    from mifsift.sequence_plan import period

    n = 20
    f = pd.DataFrame(dict(x=np.arange(n), id=0, t=pd.date_range("2026", periods=n, freq="h")))
    f = f.sample(frac=1, random_state=42)
    sources = sources_for(f, "x", "id", "t", None, "oldest_first", None)
    values = np.array([3, 5, 6, 8, 10])
    rows = f.index.get_indexer(values)
    frame, index, context = period(f, sources, f.t.to_numpy(), rows)
    spec = sources[0].build(frame, context=context)
    np.testing.assert_array_equal(spec.lengths[index], values)
    np.testing.assert_array_equal(spec.values[spec.ends[index] - 1], values - 1)
