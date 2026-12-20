"""Streaming graph features versus a brute-force temporal reference."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

import mifsift as ms
from mifsift import Config
from mifsift._graph_stream import RISK, STRUCTURE, Stream
from mifsift.graphs import GraphSelector, discover_graphs

BASE = dict(entity="u", time="at", links="v", windows=[None], device="cpu")
RISK_OPTIONS = dict(risk_label="y", label_available_at="release")
ALL = (*STRUCTURE, *RISK)


def _random(n=96):
    rng = np.random.default_rng(512)
    frame = pd.DataFrame(
        {
            "u": rng.integers(0, 5, n),
            "v": rng.integers(0, 5, n).astype(float),
            "at": pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 36, n), unit="h"),
            "y": rng.integers(0, 2, n),
        }
    )
    frame["release"] = frame["at"] + pd.to_timedelta(rng.integers(0, 8, n), unit="h")
    frame.loc[::7, "release"] = pd.NaT
    frame.loc[::13, "v"] = np.nan
    return frame


def _motifs(n=32):
    # In each independent group A→p, B→p, B→q, A→q, C→q, C→p.
    entities = np.repeat(np.arange(n), 6) * 10
    frame = pd.DataFrame(
        {
            "u": entities + np.tile([0, 1, 1, 0, 2, 2], n),
            "v": entities + np.tile([0, 0, 1, 1, 1, 0], n),
            "at": pd.date_range("2024-01-01", periods=n * 6, freq="h"),
            "y": np.tile([0, 1, 0, 1, 0, 0], n),
        },
        index=np.arange(1000, 1000 + n * 6),
    )
    frame["release"] = frame["at"] + pd.Timedelta(minutes=30)
    return frame


def _reference(frame, window, cap):
    def recent(events, key, exclude):
        unique = sorted(
            {getattr(e, key) for e in events} - {exclude},
            key=lambda x: (max(e.at for e in events if getattr(e, key) == x), x),
            reverse=True,
        )
        return unique[:cap]

    rows = list(frame.itertuples())
    result = []
    for row in rows:
        if pd.isna(row.v):
            result.append([np.nan] * len(ALL))
            continue
        t, u, v = row.at, row.u, row.v
        left = t - pd.Timedelta(window) if window else pd.Timestamp.min
        past = [e for e in rows if left <= e.at < t and pd.notna(e.v)]
        outgoing = [e for e in past if e.u == u]
        incoming = [e for e in past if e.v == v]
        peers = recent(incoming, "u", u)
        others = recent(outgoing, "v", v)
        shared, ordered = set(), set()
        for mid in past:
            if mid.u not in peers or mid.v not in others:
                continue
            shared.add(mid.u)
            if any(e.v == mid.v and e.at < mid.at for e in outgoing) and any(
                e.u == mid.u and mid.at < e.at for e in incoming
            ):
                ordered.add(mid.u)
        direct = [e.y for e in incoming if e.release < t]
        indirect = [e.y for e in past if e.u in peers and e.v != v and e.release < t]
        result.append(
            [
                sum(e.v == v for e in outgoing),
                len({e.v for e in outgoing}),
                len({e.u for e in incoming}),
                len(shared),
                len(ordered),
                np.mean(direct) if direct else np.nan,
                np.mean(indirect) if indirect else np.nan,
            ]
        )
    return np.asarray(result)


def _all(frame, window=None, cap=32, context=None):
    stream = Stream(frame, context, "u", "at", ("y", "release", (0, 1)))
    return np.column_stack([x for _, _, x in stream.columns("v", {window: ALL}, cap)])


@pytest.mark.parametrize("window", [None, "12h", "3h"])
@pytest.mark.parametrize("cap", [1, 3, 32])
def test_exact_temporal_reference_ties_deletions_and_late_labels(window, cap):
    frame = _random()
    actual = _all(frame, window, cap)
    np.testing.assert_allclose(actual, _reference(frame, window, cap), equal_nan=True)
    rev = frame.iloc[::-1].copy()
    rev["u"] = pd.Categorical(rev.u, categories=[4, 3, 2, 1, 0])
    np.testing.assert_allclose(actual, _all(rev, window, cap)[::-1], equal_nan=True)
    split = frame["at"] < pd.Timestamp("2020-01-01 18:00")
    np.testing.assert_allclose(actual[~split], _all(frame[~split], window, cap, frame[split]))


def test_path_chronology_and_label_release_are_strict():
    f = _motifs(1)
    np.testing.assert_allclose(_all(f)[3], [0, 1, 1, 1, 1, 0, 1])
    f.iloc[1, f.columns.get_loc("release")] = f["at"].iloc[3]
    assert np.isnan(_all(f)[3, -1])
    f.iloc[1, f.columns.get_loc("at")] = f["at"].iloc[0]
    assert _all(f)[3, 3:5].tolist() == [1, 0]
    f.iloc[2, f.columns.get_loc("at")] = f["at"].iloc[3]
    f.iloc[2, f.columns.get_loc("release")] = pd.NaT
    assert _all(f)[3, 2:5].tolist() == [0, 0, 0]


def test_selected_recipe_replay_no_target_required_and_no_history_retained():
    frame = _motifs()
    params = dict(**BASE, aggregations=["temporal_paths"])
    model = discover_graphs(frame, "y", **params)
    assert model.selected_features_ == ["graph__v__temporal_paths__all"]
    assert model.report_.kind.tolist() == ["graph"]
    assert model.get_feature_names_out().tolist() == model.selected_features_
    future = frame.iloc[3:].drop(columns=["y", "release"])
    expected = model.transform(frame).iloc[3:]
    assert expected.iloc[0, 0] == 1 and model.transform(future).iloc[0, 0] == 0
    pd.testing.assert_frame_equal(model.transform(future, context=frame.iloc[:3]), expected)
    pd.testing.assert_frame_equal(
        pickle.loads(pickle.dumps(model)).transform(frame), model.transform(frame)
    )
    with pytest.raises(NotFittedError):
        clone(model).transform(frame)
    with pytest.raises(ValueError, match="strictly earlier"):
        model.transform(future, context=frame.iloc[:4])
    with pytest.raises(ValueError, match="input_features"):
        model.get_feature_names_out(["x"])
    with pytest.raises(ValueError, match="Missing graph"):
        model.transform(future.drop(columns="v"))


def test_frozen_risk_uses_only_explicit_releases_and_positive_label():
    f = _motifs()
    opts = dict(**BASE, **RISK_OPTIONS, aggregations=["neighbor_risk"])
    model = discover_graphs(f, "y", **opts)
    assert model.report_.selected.item()
    unseen = f.iloc[3:].drop(columns=["y", "release"])
    assert model.transform(unseen, context=f.iloc[:3]).iloc[0, 0] == 1
    assert model.transform(unseen).isna().all().all()
    reversed_model = discover_graphs(f, "y", positive_label=0, **opts)
    assert reversed_model.transform(f).iloc[3, 0] == 0
    now = f["at"].iloc[3]
    changed = f.copy()
    changed.loc[changed.release >= now, "y"] = 1 - changed.y[changed.release >= now]
    pd.testing.assert_frame_equal(model.transform(changed).iloc[:4], model.transform(f).iloc[:4])
    with pytest.raises(ValueError, match="label_available_at"):
        model.transform(f.drop(columns="release"))


def test_as_of_purges_unavailable_labels_not_structural_edges():
    f = _random(250)
    cut = pd.Timestamp("2020-01-02")
    visible = (f["at"] < cut) & (f.release < cut)
    opts = dict(**BASE, **RISK_OPTIONS, as_of=cut, top_k=None)
    before = discover_graphs(f, "y", **opts).report_
    f.loc[~visible, "y"] = 1 - f.y[~visible]
    f.loc[f["at"] >= cut, "u"] = 999
    after = discover_graphs(f, "y", **opts).report_
    pd.testing.assert_frame_equal(before, after)
    assert before.n_scored.eq(visible.sum()).all()
    assert set(before.aggregation) == set(ALL)


def test_multiple_links_separate_names_and_rescore_with_baseline():
    f = _random(260)
    f["other id"] = f.u % 3
    fit = discover_graphs(
        f,
        "y",
        **(BASE | dict(links=["v", "other id"], windows=["2h", "120min", None])),
        top_k=None,
        baseline=np.zeros(len(f)),
        config=Config(bias_correction=False),
    )
    assert len(fit.report_) == 2 * 2 * len(STRUCTURE)
    assert fit.report_.method.eq("bias_scan").all() and fit.report_.feature.is_unique
    assert all("risk" not in metric for metric in fit.report_.aggregation)
    assert "other%20id" in " ".join(fit.report_.feature)
    assert fit.transform(f).columns.tolist() == fit.selected_features_


@pytest.mark.parametrize(
    "invalid",
    [
        {"links": "y"},
        {"links": "u"},
        {"links": []},
        {"windows": [-1]},
        {"windows": []},
        {"max_neighbors": 0},
        {"min_support": False},
        {"risk_label": "y"},
        {"risk_label": "u", "label_available_at": "release"},
        {"aggregations": ["link_risk"]},
        {"links": "inverted"},
        {"risk_label": "inverted", "label_available_at": "release"},
    ],
)
def test_invalid_options_and_proxy_guards(invalid):
    f = _motifs()
    f["inverted"] = 1 - f.y
    with pytest.raises(ValueError):
        GraphSelector(**(BASE | invalid)).fit(f, "y")


def test_release_must_not_precede_transaction_and_refit_clears_old_state():
    f = _motifs()
    selector = GraphSelector(**BASE, **RISK_OPTIONS).fit(f, "y")
    f.loc[1000, "release"] = f["at"].iloc[0] - pd.Timedelta("1h")
    with pytest.raises(ValueError, match="precede"):
        selector.fit(f, "y")
    with pytest.raises(NotFittedError):
        selector.transform(f)


def test_public_replay_and_discovery_views(tmp_path):
    frame = _motifs(200)
    history, future = frame.iloc[:600], frame.iloc[600:]
    model = ms.discover_graphs(history, "y", **BASE)
    assert isinstance(model, ms.GraphSelector)
    expected = model.transform(future.drop(columns="y"), context=history)
    args = dict(discovery=model, context=history, device="cpu")
    actual = ms.select(future, "y", method="mi", **args)
    pd.testing.assert_frame_equal(actual, ms.select(expected, future.y, method="mi", device="cpu"))
    with pytest.raises(ValueError, match="Sort"):
        ms.select(future.iloc[::-1], "y", method="mi", **args)
    with pytest.raises(ValueError, match="chronological"):
        ms.quick_select(future, "y", chronological=False, **args)
    view = ms.visualize(model)
    page = view.to_html()
    assert "temporal_paths" in page and page == ms.visualize(model.report_).to_html()
    assert "temporal_paths" not in ms.visualize(model, mask_categories=True).to_html()
    pytest.importorskip("matplotlib")
    assert view.save(tmp_path / "graph.svg", "observed").is_file()


def test_replayed_risk_never_uses_selection_outcomes():
    from mifsift.discovery_input import replay

    frame = _motifs(30)
    model = ms.GraphSelector(**BASE, **RISK_OPTIONS, aggregations=["neighbor_risk"])
    model.fit(frame.iloc[:60], "y")
    # Split just before a path closure, so the first query has a known neighbor
    # outcome but no later query can acquire a fresh label from the input.
    context, queries = frame.iloc[:63], frame.iloc[63:]
    expected = model.transform(queries.drop(columns="y"), context=context)
    assert expected.iloc[0, 0] == 1 and expected.iloc[3:].isna().all().all()
    for target in ("y", queries.y, queries.y.to_numpy()):
        expanded, names, times = replay(queries, target, None, model, context)
        assert "at" in times
        pd.testing.assert_frame_equal(expanded[names], expected)
