"""Frozen, bounded, temporally safe state transforms and numerical references."""

import pickle
from itertools import product

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from mifsift import Config
from mifsift.history import build_history
from mifsift.state_models import (
    Hidden,
    alphabet,
    fit_hidden,
    fit_markov,
    hidden_features,
    markov_features,
    samples,
    shapelet_distance,
)
from mifsift.states import StateSelector, discover_states

BASE = dict(entity="id", time="t", device="cpu")


def _journal(n=600):
    rng = np.random.default_rng(345)
    event = rng.choice(["A", "B", "C", "D"], size=n)
    target = (np.roll(event, 1) == "A") & (np.roll(event, 2) == "C")
    return pd.DataFrame(
        dict(
            id=1,
            t=pd.date_range("2022", periods=n, freq="min", tz="UTC"),
            event=event,
            value=rng.normal(size=n),
            y=target.astype(int),
        ),
        index=np.arange(n) // 2,
    )


def test_markov_reference_counts_and_restarted_history():
    # Independent runs 010 and 11. No transition between the two.
    runs = [np.array([0, 1]), np.array([1, 1]), np.array([0])]
    transition = fit_markov(runs, 2)
    np.testing.assert_allclose(transition, [[0.25, 0.75], [0.5, 0.5]])
    x = markov_features(
        np.array([0, 1, 0, 1]), transition, np.array([0, 1, 2, 0]), np.array([0, 2, 4, 3])
    )
    np.testing.assert_allclose(
        x["mean_surprisal"], [np.nan, np.nan, -np.log(0.75), -np.log(0.75 * 0.5) / 2]
    )
    np.testing.assert_allclose(x["last_surprisal"], [np.nan, np.nan, -np.log(0.75), -np.log(0.5)])
    np.testing.assert_allclose(x["next_entropy"][1:3], np.log(2))
    assert np.isnan(x["switch_rate"][1])
    assert x["switch_rate"][-1] == 1


def _enumerate(obs, model):
    p = np.zeros(len(model.initial))
    for path in product(range(len(p)), repeat=len(obs)):
        v = model.initial[path[0]] * model.emission[path[0], obs[0]]
        for j in range(1, len(obs)):
            v *= model.transition[path[j - 1], path[j]] * model.emission[path[j], obs[j]]
        p[path[-1]] += v
    return p


def test_hmm_filter_against_exhaustive_hidden_paths():
    model = Hidden(
        np.array([0.3, 0.7]),
        np.array([[0.98, 0.02], [0.15, 0.85]]),
        np.array([[0.8, 0.2], [0.3, 0.7]]),
        (),
    )
    obs = np.array([1, 1, 0, 0, 0, 1, 0])
    lo = np.array([0, 3, 0, 2, 3, 6])
    hi = np.array([0, 4, 4, 5, 7, 7])
    out = hidden_features(obs, model, lo, hi)
    for i, (a, b) in enumerate(zip(lo, hi)):
        if a == b:
            assert all(np.isnan(x[i]) for x in out.values())
            continue
        probs = _enumerate(obs[a:b], model)
        post = probs / probs.sum()
        prior = _enumerate(obs[a : b - 1], model).sum() if b - a > 1 else 1
        np.testing.assert_allclose([out["state_0"][i], out["state_1"][i]], post, rtol=1e-13)
        assert out["last_surprisal"][i] == pytest.approx(-np.log(probs.sum() / prior))
        assert out["mean_surprisal"][i] == pytest.approx(-np.log(probs.sum()) / (b - a))
        assert out["state_entropy"][i] == pytest.approx(-np.sum(post * np.log(post)))


def test_hmm_learns_a_hidden_process_with_ragged_runs():
    rng = np.random.default_rng(72)
    state = rng.integers(2, size=250)
    obs = []
    for t in range(32):
        state ^= rng.random(len(state)) < 0.025
        obs.append((state ^ (rng.random(len(state)) < 0.07))[: 250 - t])
    model = fit_hidden(obs, 2, 2, 18, rng)
    assert model.log_likelihood[-1] > model.log_likelihood[0] + 200
    assert np.min(np.diag(model.transition)) > 0.88
    assert np.ptp(model.emission[:, 0]) > 0.65
    for values in (model.initial, model.transition, model.emission):
        np.testing.assert_allclose(values.sum(axis=-1), 1, atol=1e-13)
        assert np.all(values > 0)


def test_samples_are_bounded_and_exclude_current_or_unexposed_rows():
    f = _journal(500)
    h = build_history(f, "value", entity="id", time="t")
    rows = np.array([2, 50, 340])
    for limit in (1, 25, 275, 340, 5000):
        parts = samples(h, rows, limit, np.random.default_rng(24))
        positions = np.concatenate(parts)
        assert len(positions) == len(np.unique(positions)) == min(340, limit)
        assert max(positions) < 340
        for prev, nxt in zip(parts, parts[1:]):
            np.testing.assert_array_equal(prev[: len(nxt)] + 1, nxt)
    arrays = pd.DataFrame(dict(x=[[], [1, 2, 3], [], [4, 5], []]))
    h = build_history(arrays, "x")
    loc = samples(h, np.array([0, 2, 3]), 100, np.random.default_rng(13))
    np.testing.assert_array_equal(np.concatenate(loc), [3, 4])


def test_discrete_alphabet_unseen_symbol_and_missing():
    raw = np.array(["A", "A", "B", None, "C"], object)
    vocab = alphabet(raw, True, 3)
    np.testing.assert_array_equal(
        vocab.encode(np.array(["C", "unknown", "A", pd.NA], object)), [1, 1, 2, 0]
    )
    raw = np.array([0, 1, 2, np.nan])
    vocab = alphabet(raw, False, 32)
    np.testing.assert_array_equal(vocab.encode(np.array([-42, 1, 50, np.nan])), [1, 2, 3, 0])


def test_shapelet_distance_from_scratch_and_no_cross_array_matches():
    arrays = [[], [0], [1, 2], [1, 1, 1], [1, 1, np.nan, 0], [5, 2, 7, 3, 6], [11, 12, 13]]
    h = build_history(pd.DataFrame(dict(x=arrays)), "x")
    pattern = np.array([-1.0, 0.0, 1.0]) * np.sqrt(1.5)
    lo, hi = h.bounds(4)
    result = shapelet_distance(h, lo, hi, pattern)
    expected = []
    for a in arrays:
        matches = []
        x = np.asarray(a[-4:])
        for i in range(len(x) - 2):
            v = x[i : i + 3]
            if np.isfinite(v).all() and np.std(v) > 0:
                matches.append(np.sqrt(np.mean(((v - v.mean()) / v.std() - pattern) ** 2)))
        expected.append(min(matches, default=np.nan))
    np.testing.assert_allclose(result, expected, atol=1e-14)


def test_supervised_shapelet_and_frozen_replay():
    rng = np.random.default_rng(74)
    x = rng.normal(size=(500, 8))
    y = rng.random(500) < 0.08
    x[y, -3:] = [0, 2, 0]
    frame = pd.DataFrame(dict(x=list(x), label=y))
    model = discover_states(
        frame,
        "label",
        values="x",
        method="shapelets",
        windows=(3,),
        shapelet_lengths=(3,),
        budget=15,
        top_k=1,
        device="cpu",
    )
    row = model.report_.iloc[0]
    assert row.kind == "shapelet" and row.score > 0.5 and len(row.template) == 3
    output = model.transform(pd.DataFrame(dict(x=[[10, 13, 10], [], [1, np.nan, 1], [1, 1, 1]])))
    np.testing.assert_allclose(output.iloc[:, 0], [0, np.nan, np.nan, np.nan], atol=1e-13)


@pytest.mark.parametrize("method", ["markov", "hmm", "shapelets", "auto"])
def test_fit_transform_context_order_and_no_ties(method):
    frame = _journal(580)
    frame["t"] = frame.t.dt.floor("2min")
    frame["id"] = np.arange(len(frame)) // 20 % 3
    train = frame.iloc[:460].sample(frac=1, random_state=12)
    future = frame.iloc[460:].sample(frac=1, random_state=2)
    params = dict(
        **BASE,
        method=method,
        events="event",
        values="value",
        windows=[5, 10, "1h"],
        budget=15,
        config=Config(bias_correction=False),
        max_train_events=150,
    )
    selector = StateSelector(**params)
    with pytest.raises(NotFittedError):
        selector.transform(train)
    model = clone(selector).fit(train, train.y)
    assert not hasattr(selector, "report_")
    assert 1 <= len(model.selected_features_) <= 5
    assert len(model.report_) <= 15
    assert model.report_.train_events.max() <= 150
    assert model._keys_ == ("id", "t")
    assert model.get_feature_names_out().tolist() == model.selected_features_
    model = pickle.loads(pickle.dumps(model))
    a = model.transform(future, context=train)
    assert a.index.equals(future.index)
    b = model.transform(pd.concat([train, future])).iloc[len(train) :]
    pd.testing.assert_frame_equal(a, b)
    for _, grp in future.reset_index(drop=True).groupby(["id", "t"]):
        assert len(grp) == 2
        i, j = grp.index
        np.testing.assert_allclose(a.iloc[i], a.iloc[j], equal_nan=True)
    changed = future.copy()
    pivot = future.t.sort_values().iloc[50]
    changed.loc[changed.t >= pivot, "event"] = "new"
    changed.loc[changed.t >= pivot, "value"] = 1e6
    out = model.transform(changed, context=train)
    pd.testing.assert_frame_equal(a[future.t <= pivot], out[future.t <= pivot])
    assert model.transform(future.assign(id=919).iloc[:1], context=train).isna().all().all()
    with pytest.raises(ValueError, match="earlier"):
        model.transform(future, context=frame)
    with pytest.raises(ValueError):
        model.fit(train, np.zeros(len(train)))
    assert not hasattr(model, "report_")


def test_label_cutoff_freezes_training_population():
    frame = _journal(600)
    frame["known"] = frame.t + pd.Timedelta("4min")
    frame.loc[frame.event == "D", "known"] = pd.NaT
    cutoff = frame.t.iloc[450]
    options = dict(
        **BASE,
        events="event",
        values="value",
        as_of=cutoff,
        label_available_at="known",
        score="mi",
        budget=18,
    )
    a = discover_states(frame, "y", **options)
    modified = frame.copy()
    modified.loc[~(frame.known < cutoff), "y"] = 9
    modified.loc[frame.t >= cutoff, "value"] = 12345
    modified.loc[frame.t >= cutoff, "event"] = "future"
    b = discover_states(modified, "y", **options)
    pd.testing.assert_frame_equal(a.report_, b.report_)
    assert a.report_.n_scored.eq((frame.known < cutoff).sum()).all()
    pd.testing.assert_frame_equal(a.transform(frame), b.transform(frame))


def test_reversed_array_histories_timestamps_cap_and_unknown_values():
    rng = np.random.default_rng(10)
    t = pd.Timestamp("2023")
    history = [["a", "b", "c", rng.choice(list("abc"))] for _ in range(140)]
    times = [t - pd.Timedelta(minutes=i) for i in (4, 3, 2, 1)]
    d = pd.DataFrame(dict(now=t, x=history, at=[times] * 140))
    labels = np.array([row[-1] == "a" for row in history], int)
    opts = dict(
        time="now",
        timestamps="at",
        events="x",
        windows=["5min"],
        max_history=3,
        method=["markov", "hmm"],
        device="cpu",
        top_k=None,
    )
    fitted = discover_states(d, labels, **opts)
    assert fitted._keys_ == (None, "now")
    reversed_frame = d.assign(x=[r[::-1] for r in history], at=[times[::-1]] * 140)
    rev = discover_states(reversed_frame, labels, order="newest_first", **opts)
    assert fitted.selected_features_
    pd.testing.assert_frame_equal(rev.report_, fitted.report_)
    pd.testing.assert_frame_equal(fitted.transform(d), rev.transform(reversed_frame))
    altered = d.assign(x=[["novel", *r[1:]] for r in history])
    pd.testing.assert_frame_equal(fitted.transform(d), fitted.transform(altered))
    with pytest.raises(ValueError, match="context"):
        rev.transform(reversed_frame, context=d)
    bad = d.assign(at=[[*times[:-1], t]] * 140)
    with pytest.raises(ValueError, match="earlier"):
        fitted.transform(bad)


@pytest.mark.parametrize("score", ["auto", "mi", "mdl", "bias_scan"])
def test_score_contract_and_baseline_alignment(score):
    d = _journal()
    prob = np.full(len(d), 0.02)
    opts = dict(**BASE, events="event", method="markov", score=score)
    model = discover_states(d, "y", baseline=prob, baseline_kind="probability", **opts)
    other = StateSelector(**opts).fit(d, d.y, baseline=np.log(prob / (1 - prob)))
    np.testing.assert_allclose(model.report_.score, other.report_.score)
    assert model.report_.method.eq("bias_scan" if score == "auto" else score).all()
    assert model.baseline is None


def test_empty_history_output():
    d = _journal().assign(id=np.arange(600))
    model = discover_states(d, "y", **BASE, values="value")
    assert model.report_.empty and not model.selected_features_
    assert model.transform(d).shape == (len(d), 0)


@pytest.mark.parametrize(
    "options",
    [
        dict(events=None),
        dict(method="shapelets"),
        dict(windows=[]),
        dict(max_history=0),
        dict(n_states=0),
        dict(max_symbols=1),
        dict(n_iter=0),
        dict(max_train_events=0),
        dict(top_k=-1),
        dict(shapelet_lengths=[2]),
        dict(positive_label=8),
        dict(time=None),
        dict(label_delay="1d"),
        dict(events="t"),
        dict(events="y"),
        dict(score="bias_scan"),
        dict(budget=True),
    ],
)
def test_input_validation(options):
    with pytest.raises(ValueError):
        discover_states(_journal(), "y", **(BASE | dict(events="event") | options))


def test_one_em_step_matches_posterior_counts_from_all_hidden_paths():
    # Unequal lengths force the shorter runs to leave the backward pass early.
    observations = [[0, 1, 0], [1, 1], [0]]
    runs = [np.array([obs[t] for obs in observations if t < len(obs)]) for t in range(3)]
    rng = np.random.default_rng(106)
    emission = rng.gamma(1.0, 1.0, (2, 2)) + 0.1
    emission /= emission.sum(axis=1, keepdims=True)
    transition = np.array([[0.8, 0.2], [0.2, 0.8]])
    starts = np.full(2, 0.01)
    moves = np.full((2, 2), 0.01)
    counts = np.full((2, 2), 0.01)
    for obs in observations:
        likelihood = {}
        for path in product((0, 1), repeat=len(obs)):
            prob = 0.5 * emission[path[0], obs[0]]
            for i in range(1, len(obs)):
                prob *= transition[path[i - 1], path[i]] * emission[path[i], obs[i]]
            likelihood[path] = prob
        for path, prob in likelihood.items():
            weight = prob / sum(likelihood.values())
            starts[path[0]] += weight
            for i in range(len(obs)):
                counts[path[i], obs[i]] += weight
                if i:
                    moves[path[i - 1], path[i]] += weight
    model = fit_hidden(runs, 2, 2, 1, np.random.default_rng(106))
    for got, reference in (
        (model.initial, starts),
        (model.transition, moves),
        (model.emission, counts),
    ):
        expected = reference / reference.sum(axis=-1, keepdims=True)
        np.testing.assert_allclose(got, expected, rtol=1e-13)


def test_public_replay_and_html_match_frozen_transform():
    from mifsift import select, visualize

    data = _journal(1000)
    train, future = data.iloc[:500], data.iloc[500:]
    model = discover_states(train, "y", **BASE, events="event", values="value", budget=24)
    generated = model.transform(future, context=train)
    report = select(future, "y", discovery=model, context=train, device="cpu", method="mi")
    direct = select(generated, future.y, device="cpu", method="mi")
    assert report.feature.tolist() == direct.feature.tolist()
    np.testing.assert_allclose(report.score, direct.score)
    assert visualize(model).to_html() == visualize(model.report_).to_html()
    assert visualize(model, mask_categories=True).to_html()
