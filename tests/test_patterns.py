"""Public pattern discovery, control of label availability, and reproducible replay."""

import pickle
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from mifsift import Config
from mifsift.pattern_events import Limits, Matcher
from mifsift.pattern_plan import Feature, layout, materialize
from mifsift.patterns import PatternSelector, discover_sequences

BASE = dict(entity="client", time="at", device="cpu")


def _fixture(n=1800):
    rng = np.random.default_rng(814)
    events = rng.choice(list("ABCDE"), size=n)
    y = np.array(["ABC" in "".join(events[max(0, i - 10) : i]) for i in range(n)], dtype=int)
    frame = pd.DataFrame(
        dict(
            client=1,
            at=pd.date_range("2020", periods=n, freq="s", tz="UTC"),
            event=events,
            amount=rng.normal(size=n),
            y=y,
            group=rng.choice(["east", "west"], size=n),
        ),
        index=np.arange(n) // 2,
    )
    return frame


def test_recovers_template_and_replays_frozen_recipe_with_and_without_context():
    f = _fixture()
    opts = dict(
        events="event", windows=[5, 10, 20], pattern_features=["presence"], budget=150, top_k=1
    )
    selector = PatternSelector(**BASE, **opts)
    train = f.iloc[:1300]
    with pytest.raises(NotFittedError):
        selector.transform(f)
    fitted = clone(selector).fit(train, "y")
    row = fitted.report_.iloc[0]
    assert row.kind == "pattern" and row.pattern == ("A", "B", "C")
    assert row.window == 10 and row.aggregation == "presence" and row.score > 0.9
    assert row.support == row.positives == train.y.sum()
    assert row.method == "mi" and row.selected
    assert fitted.get_feature_names_out().tolist() == [row.feature]
    assert fitted.selected_features_ == [row.feature]
    assert len(fitted.report_) <= 150 and not hasattr(selector, "report_")
    assert not any(
        isinstance(v, pd.DataFrame) and len(v) == len(train) for v in vars(fitted).values()
    )

    fitted = pickle.loads(pickle.dumps(fitted))
    only_inputs = f[["event", "client", "at"]]
    known = fitted.transform(only_inputs.iloc[1300:], context=only_inputs.iloc[:1300])
    assert known.index.equals(f.index[1300:])
    np.testing.assert_array_equal(known.iloc[:, 0], f.y.iloc[1300:])
    pd.testing.assert_frame_equal(known, fitted.transform(only_inputs).iloc[1300:])
    unseen = only_inputs.iloc[1300:].assign(event="novel")
    assert fitted.transform(unseen).to_numpy().sum() == 0
    with pytest.raises(ValueError, match="earlier"):
        fitted.transform(only_inputs.iloc[1300:], context=only_inputs.iloc[:1301])
    with pytest.raises(ValueError):
        fitted.fit(train, np.ones(len(train)))
    assert not hasattr(fitted, "selected_features_")


def test_displaced_interval_and_automatic_dispatch():
    f = _fixture()
    delayed = f.amount.shift(6).rolling(5).mean()
    target = delayed.fillna(0).to_numpy() > 0.35
    opts = dict(
        **BASE,
        values=["amount"],
        events=["event"],
        windows=[5, 10, 20],
        aggregations=["mean"],
        pattern_features="presence",
        budget=50,
        top_k=1,
    )
    a = discover_sequences(f, target, **opts)
    b = PatternSelector(**opts, method=["patterns", "intervals"]).fit(f, target)
    pd.testing.assert_frame_equal(a.report_, b.report_)
    best = a.report_.iloc[0]
    assert best.kind == "interval" and best.window == 10 and best.offset == 5
    assert "mean" in best.distill and best.score > 0.65
    np.testing.assert_allclose(a.transform(f).iloc[10:, 0], delayed.iloc[10:], atol=1e-12)
    assert set(a.report_.kind) == {"interval", "pattern"}
    small = discover_sequences(f, target, **(opts | {"budget": 4}))
    assert len(small.report_) <= 4 and set(small.report_.kind) == {"interval", "pattern"}


def test_mixed_duration_and_event_intervals_leave_ties_out():
    frame = pd.DataFrame(
        dict(
            client=["a", "b", "a", "a", "a", "a", "b", "a"],
            amount=[40, 41, 20, 1, 30, 10, 5, 21],
            at=pd.Timestamp("2020") + pd.to_timedelta([4, 4, 2, 0, 3, 1, 2, 2], unit="s"),
        )
    )
    recipes = [Feature("amount", "sum", "4s", "2s"), Feature("amount", "mean", 4, 2)]
    h = layout(frame, "client", "at")
    result = {
        r.name: x
        for r, x, _, _ in materialize(frame, None, h, recipes, Limits.parse(None, None), 64)
    }
    # At t=4 the earlier half of the duration [0s,2s) contains 1 and 10.
    # Among the previous four events, positions 3 and 4 back contain 10 and 20.
    assert result[recipes[0].name][0] == 11
    assert result[recipes[1].name][0] == 15
    for values in result.values():
        np.testing.assert_array_equal(values[2], values[7])


@pytest.mark.parametrize("gap,span", [(None, None), (1, None), (3, 4), ("3s", "4s"), ("2s", 5)])
def test_exact_matching_against_exhaustive_subsequence_enumeration(gap, span):
    rng = np.random.default_rng(12)
    n = 48
    ts = rng.integers(10, size=n)
    labels = rng.integers(-1, 2, size=n)
    client = rng.integers(5, size=n)
    f = pd.DataFrame(dict(client=client, at=pd.Timestamp("2020") + pd.to_timedelta(ts, unit="s")))
    h = layout(f, "client", "at")
    matcher = Matcher(h, Limits.parse(gap, span))
    for pattern in ((0, 1), (0, 0), (1, 0, 1)):
        occ = matcher.occurrences(labels[h._perm], pattern)
        for width in (None, 5, "5s"):
            expected = []
            for key, now in zip(client, ts):
                idx = np.flatnonzero((client == key) & (ts < now))
                idx = idx[np.argsort(ts[idx], kind="stable")]
                if width == 5:
                    idx = idx[-5:]
                if width == "5s":
                    idx = idx[ts[idx] >= now - 5]
                hits = set()
                for path in combinations(range(len(idx)), len(pattern)):
                    match = idx[list(path)]
                    if tuple(labels[match]) != pattern:
                        continue
                    diffs = np.diff(ts[match])
                    if min(diffs) <= 0:
                        continue
                    if isinstance(gap, str):
                        if max(diffs) > int(gap[:-1]):
                            continue
                    elif max(np.diff(path)) > 1 + (gap or 0):
                        continue
                    if isinstance(span, str) and sum(diffs) > int(span[:-1]):
                        continue
                    if isinstance(span, int) and path[-1] - path[0] + 1 > span:
                        continue
                    hits.add(match[-1])
                expected.append(
                    [bool(hits), len(hits), now - max(ts[list(hits)]) if hits else np.nan]
                )
            got = np.column_stack(
                [x for _, x, _ in matcher.features(occ, width, ["presence", "count", "recency"])]
            )
            np.testing.assert_array_equal(got, expected)


def test_repeated_prefixes_are_one_match_per_endpoint_and_ties_are_unordered():
    f = pd.DataFrame(
        dict(client=1, at=pd.Timestamp("2020") + pd.to_timedelta([0, 1, 2, 2, 3, 4], unit="s"))
    )
    codes = np.array([0, 0, 1, 1, 1, 0])
    h = layout(f, "client", "at")
    matcher = Matcher(h, Limits.parse("5s", None))
    occ = matcher.occurrences(codes, (0, 1))
    count = next(matcher.features(occ, None, ["count"]))[1]
    np.testing.assert_array_equal(count, [0, 0, 0, 0, 2, 3])
    x = next(matcher.features(matcher.occurrences(codes, (1, 1)), None, ["count"]))[1]
    np.testing.assert_array_equal(x, [0, 0, 0, 0, 0, 1])


def test_noncontiguous_pattern_discovered_with_gap_and_duration():
    f = _fixture(1200)
    events = f.event.to_numpy()
    y = np.zeros(len(f), dtype=int)
    y[3:] = (events[:-3] == "A") & (events[2:-1] == "C")
    model = discover_sequences(
        f,
        y,
        **BASE,
        events="event",
        max_length=2,
        max_gap=1,
        max_span="2s",
        pattern_features="presence",
        windows=[3],
        budget=50,
    )
    assert model.report_.iloc[0].pattern == ("A", "C")
    assert model.report_.iloc[0].score > 0.2
    before = model.transform(f)
    changed = f.copy()
    changed.iloc[700:, f.columns.get_loc("event")] = "other"
    pd.testing.assert_frame_equal(model.transform(changed).iloc[:701], before.iloc[:701])


@pytest.mark.parametrize("strategy", ["mi", "mdl", "bias_scan", "auto"])
def test_scoring_modes_and_alignment(strategy):
    f = _fixture()
    f["prob"] = np.where(f.group == "east", 0.01, 0.04)
    opts = dict(
        **BASE,
        events="event",
        windows=[10],
        pattern_features="presence",
        conditional=["group"],
        budget=40,
        score=strategy,
    )
    baseline = f.prob.to_numpy()
    one = discover_sequences(f, "y", **opts, baseline="prob", baseline_kind="probability")
    two = PatternSelector(**opts).fit(f, f.y, baseline=np.log(baseline / (1 - baseline)))
    name = one.report_.iloc[0].feature
    assert name == two.report_.iloc[0].feature
    np.testing.assert_allclose(one.report_.score, two.report_.score, rtol=1e-10, atol=1e-10)
    best = one.report_.iloc[0]
    assert best.pattern == ("A", "B", "C")
    if strategy in ("auto", "bias_scan"):
        assert best.method == "bias_scan"
        assert best.expected == pytest.approx(baseline[f.y == 1].sum())
        assert best.score == pytest.approx(-np.log(baseline[f.y == 1]).sum())
    else:
        rates = f.groupby("group").y.transform("mean").to_numpy()
        assert best.expected == pytest.approx(rates[f.y == 1].sum())
        assert best.conditioning == "joint_bins"
        if strategy == "mdl":
            assert best.score == pytest.approx(best.mi * len(f) - best.penalty)
    assert one.baseline is None


def test_as_of_only_uses_known_labels_and_retains_history():
    f = _fixture(800)
    cutoff = f["at"].iloc[700]
    f["known"] = f["at"] + pd.Timedelta(seconds=2)
    f.loc[f.y.eq(0) & (np.arange(len(f)) % 5 == 1), "known"] = pd.NaT
    exposed = f.known < cutoff
    altered = f.copy()
    altered.loc[~exposed, "y"] = 1 - altered.y.loc[~exposed]
    altered.iloc[700:, altered.columns.get_loc("event")] = "novel"
    kwargs = dict(
        **BASE,
        events="event",
        windows=[10],
        pattern_features="presence",
        budget=50,
        as_of=cutoff,
        label_available_at="known",
    )
    result = discover_sequences(f, "y", **kwargs)
    y = altered.y.to_numpy(dtype=float)
    y[~exposed] = np.nan
    second = discover_sequences(altered, y, **kwargs)
    pd.testing.assert_frame_equal(result.report_, second.report_)
    assert result.report_.n_scored.eq(exposed.sum()).all()
    assert result.report_.iloc[0].positives == f.loc[exposed, "y"].sum()
    assert result.report_.iloc[0].support == f.loc[exposed, "y"].sum()
    fixed = discover_sequences(f, f.y, **(kwargs | dict(label_available_at=None, label_delay="2s")))
    assert fixed.report_.n_scored.eq(698).all()


def test_rank_limits_duplicates_and_empty_pattern_bank():
    f = _fixture(450)
    f["copy"] = f.amount
    opts = dict(
        **BASE,
        values=["amount", "copy"],
        windows=[3],
        aggregations=["mean"],
        config=Config(bias_correction=False),
        top_k=None,
    )
    estimator = discover_sequences(f, "y", **opts)
    assert len(estimator.selected_features_) == 1
    assert estimator.report_.reason.tolist() == ["selected", "duplicate"]
    absent = discover_sequences(f.assign(event=None), "y", **BASE, events="event")
    assert absent.report_.empty and not absent.selected_features_
    assert absent.transform(f).shape == (len(f), 0)


@pytest.mark.parametrize(
    "options",
    [
        dict(events=None),
        dict(values="amount", method="unknown"),
        dict(aggregations=["bad"]),
        dict(pattern_features=[]),
        dict(method="intervals"),
        dict(windows=[0]),
        dict(max_length=1),
        dict(max_gap=-1),
        dict(max_span=1),
        dict(min_support=0),
        dict(budget=False),
        dict(top_k=-3),
        dict(events="client"),
        dict(events="y"),
        dict(events="missing"),
        dict(score="bias_scan"),
        dict(as_of="2018-01-01T10:00Z"),
        dict(label_delay="1d"),
        dict(label_available_at="missing", as_of="2020-02-01T00:00Z"),
    ],
)
def test_bad_options_raise(options):
    f = _fixture(100)
    with pytest.raises(ValueError):
        discover_sequences(f, "y", **(BASE | dict(events="event") | options))


def test_aligned_target_copy_and_baseline_safeguards():
    f = _fixture(200)
    with pytest.raises(ValueError, match="copies"):
        discover_sequences(f, f.y.to_numpy(), **BASE, events="y")
    with pytest.raises(ValueError, match="index"):
        discover_sequences(f, f.y.reset_index(drop=True), **BASE, events="event")
    with pytest.raises(ValueError, match="baseline"):
        PatternSelector(**BASE, events="event", baseline="amount").fit(f, "y", baseline="amount")


def test_new_clients_and_old_clients_with_only_simultaneous_events():
    train = _fixture(800)
    selector = discover_sequences(
        train,
        "y",
        **BASE,
        events="event",
        values="amount",
        windows=[10, "20s"],
        aggregations=["mean", "count"],
        max_gap="2s",
        max_span="5s",
        budget=40,
        top_k=None,
        config=Config(bias_correction=False),
    )
    cold = train.iloc[-4:].copy()
    cold["client"] = [2, 2, 3, 3]
    cold["at"] = train["at"].max() + pd.Timedelta(seconds=1)
    cold["event"] = pd.Categorical(["A", None, "B", "new"])
    result = selector.transform(cold, context=train)
    metadata = selector.report_.query("selected")
    assert set(metadata.aggregation) == {"presence", "count", "recency", "mean"}
    assert result.index.equals(cold.index)
    for row in metadata.itertuples(index=False):
        if row.aggregation in ("count", "presence"):
            assert result[row.feature].eq(0).all()
        else:
            assert result[row.feature].isna().all()


def test_no_prior_events_in_training_leaves_a_typed_empty_output():
    f = _fixture(100)
    f["client"] = np.arange(len(f))
    model = discover_sequences(f, "y", **BASE, events="event", values="amount")
    assert set(model.report_.kind) == {"interval"}
    assert model.report_.reason.eq("constant").all()
    assert model.selected_features_ == []
    assert model.transform(f).shape == (len(f), 0)
