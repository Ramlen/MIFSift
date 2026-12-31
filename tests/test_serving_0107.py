"""Event replay, co-temporal controls, estimator integration and sealing the audit."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import mifsift as ms


def test_late_event_and_provisional_history():
    start = pd.Timestamp("2025-01-10 09:00", tz="Europe/Moscow")
    event = start + pd.to_timedelta([0, 40, 50, 60, 65, 66, 80], unit="min")
    x = pd.DataFrame(
        dict(person="a", tick=event, seen=event, kind=["X", "X", "Y", "X", "X", "X", "X"])
    )
    x.loc[1, "seen"] = start + pd.Timedelta("65min")
    x.loc[3:, "seen"] = pd.NaT
    op = ms.TemporalFeatures(
        "person",
        "tick",
        available_at="seen",
        event_type="kind",
        types=("X", "Y"),
        transitions=(("X", "Y"),),
        windows=(2,),
        short=600,
    )
    a = op.fit_transform(x)
    assert a["gap__last_gap"].iloc[3:6].tolist() == [3000.0, 3000.0, 600.0]
    assert a["gap__transition__X__Y"].iloc[3:6].tolist() == [3000.0, 3000.0, 600.0]
    assert a["gap__mean__2"].iloc[5] == 1500
    assert a["gap__short_share__2"].iloc[5] == 0.5
    assert a["gap__trend__2"].iloc[5] == -1800
    assert a["gap__since"].iloc[5] == 960
    assert op.get_feature_names_out().tolist() == list(a)
    for boundary in range(1, len(x) - 1):
        train = clone(op).fit(x.iloc[:boundary])
        actual = pd.concat(
            train.transform_batches([x.iloc[boundary : boundary + 1], x.iloc[boundary + 1 :]])
        )
        pd.testing.assert_frame_equal(a.iloc[boundary:], actual)
    shuffled = x.sample(frac=1, random_state=8)
    pd.testing.assert_frame_equal(op.fit_transform(shuffled).sort_index(), a)


def test_same_instant_never_visible_and_revisions():
    t = pd.date_range("2024", periods=5, freq="min", tz="UTC")
    x = pd.DataFrame(
        dict(
            person="x",
            at=t[[0, 0, 1, 2, 3, 4]],
            uid=["a", "b", "d", "a", "q", "r"],
            v=[1, 1, 1, 2, 1, 1],
            kind=["X", "Y", "Z", "Z", "Q", "Q"],
        )
    )
    x["known"] = x["at"].dt.tz_convert("Asia/Shanghai")
    op = ms.TemporalFeatures(
        "person",
        "at",
        available_at="known",
        event_id="uid",
        version="v",
        event_type="kind",
        types=("X", "Y"),
    )
    a = op.fit_transform(x)
    assert a["gap__since"].iloc[:2].isna().all()
    assert a["gap__last_gap"].iloc[2] == 0
    assert a["gap__since__X"].iloc[3] == 120 and pd.isna(a["gap__since__X"].iloc[4])
    b = clone(op).fit(x.iloc[:1])
    pd.testing.assert_frame_equal(
        a.iloc[1:], pd.concat(b.transform_batches([x.iloc[1:3], x.iloc[3:]]))
    )
    with pytest.raises(ValueError, match="timezone"):
        op.fit_transform(x.assign(known=t[[0, 0, 1, 2, 3, 4]].tz_localize(None)))


def test_typed_sphere_and_orthogonal_invariance():
    rng = np.random.default_rng(413)
    x = rng.normal(size=(500, 5))
    u = x / np.linalg.norm(x, axis=1)[:, None]
    y = rng.integers(0, 2, len(x))
    v = u * (2 * y[:, None] - 1)
    rot = np.linalg.qr(rng.normal(size=(5, 5)))[0]
    spec = ms.VectorSpec(5, "embedding", "23")
    b = ms.EmbeddingFeatures(
        {"a": spec, "b": spec},
        pairs=[("a", "b")],
        angles=True,
        coordinates=True,
        anchors={"a": {"north": [1.0, 0, 0, 0, 0]}},
    )

    def build(x, z):
        return clone(b).fit_transform(pd.DataFrame(dict(a=list(x), b=list(z))))

    original = build(u, v)
    rotated = build(u @ rot, v @ rot)
    np.testing.assert_allclose(original.pair__a__b__cos, 2 * y - 1)
    np.testing.assert_allclose(original.pair__a__b__angle, np.pi * (1 - y), atol=5.0e-8)
    np.testing.assert_allclose(original.vec__a__anchor_north__projection, u[:, 0])
    for key in ["pair__a__b__l2", "pair__a__b__cos"]:
        np.testing.assert_allclose(original[key], rotated[key], atol=1.0e-12)
    assert not np.allclose(original.vec__a__phi0, rotated.vec__a__phi0)
    assert ms.select(
        original, y, features=["pair__a__b__cos"], method="raw_ap"
    ).score.item() == pytest.approx(1)


def test_poles_versions_and_past_directions():
    t = pd.date_range("2024", periods=8, freq="h")
    df = pd.DataFrame(
        dict(
            t=t,
            person=1,
            version=["v"] * 6 + ["old", "v"],
            a=[[1, 0, 0], [0, 1, 0], None, [1, 0, 0], [0, 0, 0], [1, 1, 1], [0, 1, 1], [0, 0, 1]],
            ready=t,
        )
    )
    df.loc[1, "ready"] = t[3]
    spec = ms.VectorSpec(3, "s", "v", version_column="version", available_at="ready")
    op = ms.EmbeddingFeatures({"a": spec}, time="t", entity="person", angles=True)
    a = op.fit_transform(df)
    assert np.isnan(a.vec__a__az_cos.iloc[0]) and a.vec__a__phi0.iloc[0] == 0
    assert a.vec__a__norm.iloc[[1, 2, 6]].isna().all()
    assert a.vec__a__previous__cos.iloc[3] == 1
    assert a.vec__a__norm.iloc[4] == 0 and pd.isna(a.vec__a__phi0.iloc[4])
    p = clone(op).fit(df.iloc[:2])
    pd.testing.assert_frame_equal(
        a.iloc[2:], pd.concat(p.transform_batches([df.iloc[2:4], df.iloc[4:]]))
    )
    with pytest.raises(ValueError, match="compatible"):
        ms.EmbeddingFeatures(
            {"a": spec, "b": ms.VectorSpec(3, "other", "v")}, time="t", pairs=[("a", "b")]
        ).fit_transform(df.assign(b=df.a))
    with pytest.raises(ValueError, match="3-vectors"):
        op.fit_transform(df.assign(a=[[1, 2]] * 8))


def test_exact_neighbors_publication_labels_and_entity():
    t = pd.date_range("2025", periods=12, freq="h")
    x = pd.DataFrame(
        dict(
            at=t[:10],
            label=t[:10],
            published=t[:10],
            x=[1, -1, 2, 3, 4, 5, 6, 7, 8, 9],
            who=[0, 1] * 5,
        )
    )
    x.loc[2, "published"] = t[11]
    x.loc[3, "label"] = t[10]
    y = np.array([1, 0, 1, 1, 0, 0, 0, 0, 0, 0])
    base = ms.HistoricalNeighbors(
        ["x"],
        "at",
        entity="who",
        scope="both",
        index_at="published",
        label_available_at="label",
        k=2,
        exchangeable=True,
    )
    train = base.fit_transform(x, y)
    assert train["ref__personal__n"].iloc[0] == 0
    q = pd.DataFrame(dict(at=t[[10, 11]], x=[0, 0], who=[0, 0]))
    out = base.transform(q)
    assert out["ref__personal__n"].tolist() == [4, 4]
    assert out["ref__other__n"].tolist() == [4, 5]
    assert out["ref__personal__p_value"].iloc[0] == pytest.approx(0.25)
    pooled = clone(base).set_params(scope="all").fit(x, y).transform(q)
    assert pooled["ref__all__inside"].iloc[0] == 2
    assert pooled["ref__all__p_value"].iloc[0] == pytest.approx(0.25)
    assert pooled["ref__all__ratio"].iloc[0] == 1
    assert pd.isna(pooled["ref__all__angle_1"].iloc[0])
    y[4:] = 1 - y[4:]
    pd.testing.assert_frame_equal(train.iloc[:5], clone(base).fit_transform(x, y).iloc[:5])


def data(n=1400):
    rng = np.random.default_rng(1023)
    t = pd.date_range("2025", periods=n // 2, freq="min", tz="UTC").repeat(2)
    x = rng.normal(size=n)
    return pd.DataFrame(
        dict(
            at=t,
            known=t + pd.Timedelta("6min"),
            ready=t,
            person=np.arange(n) % 5,
            uid=np.arange(n),
            x=x,
            b=rng.normal(size=n),
            y=rng.binomial(1, np.where(x > 0, 0.6, 0.05)),
        )
    )


def test_plan_purges_ties_late_labels_and_events():
    d = data()
    d.loc[0, "uid"] = d.uid.iloc[-1]
    d.loc[30, "ready"] = d.known.iloc[30]
    d.loc[[600, 1190], "known"] = pd.NaT
    plan = ms.as_of_split(
        d,
        "at",
        label_available_at="known",
        feature_available_at="ready",
        event_id="uid",
        audit_end=d["at"].iloc[-1],
    )
    assert not {0, 30, 600, 1190}.intersection(np.concatenate(plan.parts))
    assert plan.report.used.sum() == sum(map(len, plan))
    for tr, va in plan.cv().split(d.iloc[plan[0]], d.y.to_numpy()[plan[0]]):
        assert d.known.iloc[plan[0][tr]].max() < d["at"].iloc[plan[0][va]].min()
    res = ms.recommend(
        d,
        "y",
        ["x", "b"],
        split=plan,
        strategy="tournament",
        time_windows=3,
        method=["mi", "tree"],
        top_k=1,
    )
    assert res.audit.screen_coverage.item() < 1 and len(plan.history) > 3
    assert any(
        line["used"] < line["candidates"] and line["stage"] == "tournament" for line in plan.history
    )
    assert "x" in ms.quick_select(d, "y", ["x", "b"], split=plan, top_k=1)
    model = ms.auto_select(
        d, "y", split=plan, effort="light", schema={"mode": "table", "features": ["x", "b"]}
    )
    assert model.sample_["discovery"] == len(plan[0])
    change = d.copy()
    change.loc[plan[2], "y"] = 1 - change.loc[plan[2], "y"]
    # Inverting the held-out labels must fail validation without changing the proposal.
    with pytest.warns(ms.UnconfirmedSelectionWarning, match="no_gain"):
        replay = ms.auto_select(
            change,
            "y",
            split=plan,
            effort="light",
            schema={"mode": "table", "features": ["x", "b"]},
        )
    assert not replay.confirmed_features_
    assert model.selected_features_ == replay.selected_features_
    pd.testing.assert_frame_equal(model.trials_, replay.trials_)
    with pytest.raises(ValueError):
        ms.recommend(d.iloc[::-1], "y", split=plan)


def test_sequence_history_with_delayed_labels():
    d = data()
    p = ms.as_of_split(d, "at", label_available_at="known")
    result = ms.select_sequences(
        d,
        "y",
        ["x"],
        time="at",
        entity="person",
        windows=[1, 3],
        aggregations=["mean"],
        final_methods=["mi", "tree"],
        split=p,
    )
    assert result.attrs["n_discovery"] == len(p[0])
    assert result.attrs["coverage"][0]["immature"] > 0


def test_auto_builders_stream_pickle_pipeline():
    d = data()
    d["v"] = [np.array([a, b]) for a, b in zip(d.x, d.b)]
    spec = ms.VectorSpec(2, "xy", "1")
    builders = [
        ms.TemporalFeatures("person", "at", windows=(3,)),
        ms.EmbeddingFeatures({"v": spec}, coordinates=True),
    ]
    op = ms.AutoSelector(
        builders=builders,
        effort="light",
        generation="off",
        schema={"time": "at", "label_available_at": "known"},
    )
    n = 1000
    model = make_pipeline(op, SimpleImputer(), LogisticRegression(max_iter=250))
    model.fit(d.iloc[:n].drop(columns="y"), d.y.iloc[:n])
    assert model.predict_proba(d.iloc[n:]).shape == (400, 2)
    assert set(op.selected_features_) & {"vec__v__x0", "vec__v__u0"}
    future = d.iloc[n:][op.required_features_]
    restored = pickle.loads(pickle.dumps(op))
    pd.testing.assert_frame_equal(
        op.transform(future), pd.concat(restored.transform_batches(future, batch_size=53))
    )
    assert not hasattr(clone(op), "audit_")
    with pytest.raises(ValueError):
        ms.auto_select(d, "y", builders=[ms.HistoricalNeighbors(["x"], "at")])


def test_cards_aggregate_only_and_audit_invariance():
    d = data().drop(columns=["at", "known", "ready", "person", "uid"])
    fit = ms.auto_select(d, "y")
    scores = ms.audit_contributions(
        [0, 1], [0.2, 0.9], pd.DataFrame({fit.selected_features_[0]: [0.5, 0.4]}), independent=True
    )
    html = fit.to_html(contributions=scores, costs={fit.selected_features_[0]: 4.1})
    assert "Внешний аудит" in html and "4.1 мкс" in html and "PSI" in html and "data-jump" in html
    assert np.isfinite(fit.profile_bins_.woe).all()
    assert fit.profile_periods_.groupby("feature").size().eq(4).all()
    d.loc[1150:, "y"] = 1 - d.loc[1150:, "y"]
    with pytest.warns(ms.UnconfirmedSelectionWarning, match="no_gain"):
        other = ms.auto_select(d, "y")
    assert not other.confirmed_features_
    pd.testing.assert_frame_equal(fit.profile_bins_, other.profile_bins_)
    pd.testing.assert_frame_equal(fit.profile_periods_, other.profile_periods_)


def test_frozen_outer_bank_and_training_score_invariance():
    d = data()
    d.loc[45, "known"] = pd.NaT
    d.loc[45, "y"] = np.nan
    split = ms.as_of_split(d, "at", label_available_at="known")
    op = ms.HistoricalNeighbors(
        ["x", "b"], "at", entity="person", scope="both", label_available_at="known", max_refs=160
    )

    def score(y):
        train, validation = op.split_transform(d, y, split)
        assert train.index.equals(d.index[np.r_[split[0], split[1]]])
        model = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=500))
        model.fit(train, y.loc[train.index])
        return train, validation, model.predict_proba(validation)

    first, va, pred = score(d.y)
    y = d.y.copy()
    y.iloc[split[2]] = 1 - y.iloc[split[2]]
    second, vb, changed = score(y)
    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(va, vb)
    np.testing.assert_array_equal(pred, changed)
    assert va.ref__personal__n.max() + va.ref__other__n.min() <= 160
    assert ms.quick_select(d, "y", ["x", "b"], split=split)
    assert ms.recommend(d, "y", ["x", "b"], split=split, method="mi").audit.n_screen.item() == len(
        split[0]
    )
    report = ms.select_sequences(
        d, "y", ["x"], time="at", entity="person", windows=[2], aggregations=["mean"], split=split
    )
    assert report.attrs["n_discovery"] == len(split[0])
    prof = ms.transform_cost({"neighbors": op}, d.iloc[split[2][:8]], repeats=3).iloc[0]
    assert prof.outputs == va.shape[1] and prof.p95_us >= prof.median_us > 0
    assert prof.us_per_row == prof.median_us / 8


def test_direct_screen_asof():
    d = data()
    p = ms.as_of_split(d, "at", label_available_at="known")
    for method in ["tree", "mi"]:
        tab = ms.select(d, "y", ["x"], split=p, method=method)
        seq = ms.select_sequences(
            d,
            "y",
            ["x"],
            entity="person",
            time="at",
            method=method,
            split=p,
            windows=[2],
            aggregations=["mean"],
        )
        assert tab.attrs["mifsift"]["n_rows"] == seq.attrs["n_discovery"] == len(p[0])
        assert tab.attrs["coverage"] == seq.attrs["coverage"]


def test_version_and_encoder_are_jointly_required():
    t = pd.date_range("2025", periods=8, freq="min")
    x = pd.DataFrame(dict(at=t, release=t, encoder=t, a=[[1.0, 0.0]] * 8, v="1"))
    x.loc[0, "encoder"] = t[4]
    x.loc[1, "release"] = pd.NaT
    x.loc[2, "v"] = "0"
    x.at[3, "a"] = [1, None]
    s = ms.VectorSpec(
        2, "directions", "1", available_at="release", encoder_at="encoder", version_column="v"
    )
    y = np.ones(len(x))
    f = ms.HistoricalNeighbors("a", "at", vector_spec=s).fit_transform(x, y)
    assert f.ref__all__n.iloc[:4].isna().all()
    assert f.ref__all__n.iloc[4:6].tolist() == [0, 2]
    op = ms.EmbeddingFeatures({"a": s}, time="at")
    assert op.fit_transform(x).vec__a__norm.iloc[:4].isna().all()


def test_explicit_cuts_with_overlapping_clients_and_manual_gaps():
    d = data()
    d["unit"] = np.arange(len(d))
    d.loc[1180, "unit"] = 7
    d.loc[1030, "known"] = pd.NaT
    d.loc[320, "ready"] = d["at"].iloc[322]
    p = ms.as_of_split(
        d,
        "at",
        split=(range(800), range(830, 1090), range(1100, 1400)),
        feature_available_at="ready",
        label_available_at="known",
        group="unit",
        audit_end=d["at"].iloc[-1],
    )
    assert 7 not in p[0] and 320 not in p[0] and 1030 not in p[1]
    assert p[2][-1] < len(d) - 12
    assert not set(d.unit.iloc[p[0]]) & set(d.unit.iloc[p[2]])
    changed = d.copy()
    changed.loc[0, "known"] = pd.NaT
    with pytest.raises(ValueError, match="metadata changed"):
        ms.select(changed, "y", ["x"], split=p)
    with pytest.raises(ValueError):
        ms.as_of_split(d, "at", split=(range(799), range(799, 1100), range(1100, 1400)))


def test_cli_manual_split(tmp_path, monkeypatch, capsys):
    import json
    import sys

    from mifsift.__main__ import main

    path = tmp_path / "input.csv"
    out = tmp_path / "report.html"
    data()[["x", "b", "y", "at", "known"]].to_csv(path, index=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mifsift",
            str(path),
            "--target",
            "y",
            "--time",
            "at",
            "--labels-at",
            "known",
            "--output",
            str(out),
        ],
    )
    main()
    assert json.loads(capsys.readouterr().out)["version"] == ms.__version__
    assert "card-choice" in out.read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        main()


def test_mature_target_encoding_and_pilot():
    from mifsift.data import Data
    from mifsift.encoding import _pilot, ordered

    d = data()
    d["kind"] = np.where(d.x > 0, "A", "B")
    plan = ms.as_of_split(d, "at", label_available_at="known")
    frame = d.iloc[plan[0]]
    config = ms.Config(cat_encoding="auto")
    design = Data(
        frame, "y", ["kind"], None, None, None, plan.cv(), None, None, "logit", "cpu", 7, config
    )
    tr = np.arange(360)
    scores, _ = ordered(design, "kind", tr)
    freq, _ = ordered(design, "kind", tr, frequency=True)
    for i in [0, 1, 13, 14, 55, 359]:
        available = frame.iloc[tr].known < frame["at"].iloc[i]
        hits = frame.iloc[tr].y[available]
        prior = (hits.sum() + 0.5) / (len(hits) + 1)
        local = hits[frame.loc[hits.index, "kind"] == frame.kind.iloc[i]]
        expected = (local.sum() + config.cat_smoothing * prior) / (
            len(local) + config.cat_smoothing
        )
        assert scores[i, 0] == pytest.approx(expected)
        seen = frame.iloc[tr][frame["at"].iloc[tr] < frame["at"].iloc[i]]
        assert freq[i, 0] == pytest.approx(
            (seen.kind == frame.kind.iloc[i]).sum() / max(1, len(seen))
        )
    inner, a, b = _pilot(design, tr, "kind")
    assert frame.known.iloc[a].max() < frame["at"].iloc[b].min()
    assert len(inner.frame) == len(tr)
    r = ms.recommend(
        d, "y", ["kind", "b"], split=plan, method=["mi", "tree"], config=config, top_k=1
    )
    assert r.audit.n_screen.item() == len(plan[0])
    assert any(h["stage"] == "cat_pilot" and h["used"] < h["candidates"] for h in plan.history)
