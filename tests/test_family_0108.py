"""Forward family comparison, chronological holdout and serving contracts."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

import mifsift as ms
from mifsift.auto_families import compete
from mifsift.auto_search import Tournament


def example(kind, n=2400):
    rng = np.random.default_rng(12803)
    x = rng.normal(size=n)
    u = rng.normal(size=(n, 4))
    v = rng.normal(size=(n, 4))
    time = np.cumsum(rng.integers(1, 10, n))
    df = pd.DataFrame(
        dict(
            raw=x,
            noise=rng.normal(size=n),
            owner=0,
            at=pd.to_datetime(time, unit="s"),
            src=list(u),
            dst=list(v),
        )
    )
    spec = ms.VectorSpec(4, "abc", "v1")
    gap = np.diff(time, prepend=0) > 6
    pair = (u * v).sum(axis=1) > 0
    sig = {
        "temporal": gap,
        "pair": pair,
        "clean_pair": pair,
        "raw": x > 0.5,
        "mix": gap & pair,
        "raw_pair": (x > 0) & pair,
        "noise": np.zeros(n, dtype=bool),
    }[kind]
    y = sig.astype(int) if kind == "clean_pair" else rng.binomial(1, np.where(sig, 0.82, 0.039))
    builders = [
        ms.EmbeddingFeatures({"src": spec, "dst": spec}, pairs=[("src", "dst")]),
        ms.TemporalFeatures("owner", "at", windows=(3,)),
    ]
    kw = dict(
        effort="medium", schema={"features": ["raw", "noise"]}, builders=builders, generation="off"
    )
    return df, y, kw


@pytest.mark.parametrize(
    "kind,families",
    [
        ("raw", set()),
        ("temporal", {"temporal"}),
        ("clean_pair", {"embeddings"}),
        ("mix", {"embeddings", "temporal"}),
    ],
)
def test_family_choices_and_minimal_replay(kind, families):
    x, y, kw = example(kind)
    selector = ms.AutoSelector(**kw)
    train = selector.fit_transform(x, y)
    assert train.columns.tolist() == selector.selected_features_
    results = selector.family_tournament_
    assert results.iloc[0].families == ()
    assert results.attrs["rows"] == selector.sample_["tuning"]
    assert results.winner.sum() == results.selected.sum() == 1
    assert (results.winner == results.selected).all()
    assert results.block_ap.map(len).eq(3).all()
    assert set(results.loc[results.winner, "families"].item()) == families
    assert len(selector.builders_) == len(families)
    if not families:
        assert selector.required_features_ == ["raw"]
    else:
        assert results.loc[results.winner, "delta"].item() > 0.2
        assert results.loc[results.winner, "last_delta"].item() > 0
    future = x.iloc[:80].copy()
    future["at"] += pd.Timedelta(days=1)
    reduced = future[selector.required_features_]
    replay = pickle.loads(pickle.dumps(selector))
    pd.testing.assert_frame_equal(
        selector.transform(future), pd.concat(replay.transform_batches(reduced, batch_size=7))
    )
    assert "Турнир семейств генераторов" in replay.to_html()


def test_noisy_pair_requires_evidence_to_keep_extra_family():
    # Different sklearn versions give six or seven wins on this noisy
    # validation period. Only a unanimous vote can reverse simplification.
    x, y, kw = example("pair")
    op = ms.auto_select(x, y, **kw)
    report = op.family_tournament_
    winner = report.loc[report.winner].iloc[0]
    assert "embeddings" in winner.families and winner.delta > 0.2
    assert ("at" in op.required_features_) == ("temporal" in winner.families)
    checked = report.loc[report.permutations > 0]
    assert len(checked) == 1
    row = checked.iloc[0]
    assert row.permutations == 7
    assert (row.reason == "protected") == (row.permutation_wins == 7)
    assert bool(row.winner) == (row.permutation_wins == 7)


def test_final_outcomes_never_select_a_family():
    x, y, kw = example("mix")
    plan = ms.as_of_split(x, "at")
    model = ms.auto_select(x, y, split=plan, **kw)
    y[plan[2]] = 1 - y[plan[2]]
    with pytest.warns(ms.UnconfirmedSelectionWarning):
        replay = ms.auto_select(x, y, split=plan, **kw)
    assert replay.selected_features_ == model.selected_features_
    assert replay.required_features_ == model.required_features_
    pd.testing.assert_frame_equal(replay.family_tournament_, model.family_tournament_)
    assert replay.audit_.score.item() != model.audit_.score.item()


def test_diagnostics_and_off_mode_do_not_change_transform():
    x, y, kw = example("mix")
    op = ms.AutoSelector(**kw, family_tournament="report")
    a = op.fit_transform(x, y)
    old = clone(op).set_params(family_tournament="off")
    b = old.fit_transform(x, y)
    assert old.family_tournament_.empty
    assert op.family_tournament_.attrs["mode"] == "report"
    assert "Режим отчёта" in op.to_html()
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(op.trials_, old.trials_)
    pd.testing.assert_frame_equal(op.audit_, old.audit_)
    del old.family_tournament
    assert clone(old).family_tournament == "off"
    with pytest.raises(ValueError, match="family_tournament"):
        op.set_params(family_tournament=True).fit_transform(x, y)
    with pytest.raises(NotFittedError):
        op.transform(x)


def test_noise_and_single_class_tuning():
    x, y, kw = example("noise")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
        model = ms.auto_select(x, y, **kw)
        assert not model.builders_
        assert model.family_tournament_.iloc[0].winner
        y[1320:1920] = 0
        new = ms.auto_select(x, y, **kw)
        assert new.family_tournament_.attrs["status"] == "no_tuning"


def test_skip_expensive_allocations():
    n = 600
    labels = np.arange(n) % 2
    raw = pd.Series(np.arange(n))
    s = Tournament({"a": raw, "b": raw**2}, labels, 300, 500, 1000)
    names, table = compete(
        s,
        ["a"],
        {"a": "input", "b": "input"},
        {},
        {"b": ("embeddings", 0, 10)},
        set(),
        "light",
        "auto",
        1000,
    )
    assert names == ["a"] and table.attrs["status"] == "memory" and s.probe.fits == 0


def test_standard_generators_and_blockwise_guards():
    rng = np.random.default_rng(952)
    x = pd.DataFrame(rng.normal(size=(2800, 4)), columns=list("abcd"))
    y = rng.binomial(1, np.where(x.a * x.b > 0, 0.78, 0.01))
    fit = ms.auto_select(x, y, effort="heavy", generation="always")
    t = fit.family_tournament_
    assert any("formulas" in fs for fs in t.families)
    assert any("rules" in fs for fs in t.families)
    assert all(len(set(fields)) == len(fields) for fields in t.features)
    passed = t.query("reason=='passed'")
    assert (passed.delta > passed.threshold).all()
    assert (passed.last_delta >= 0).all()
    assert fit.audit_.features.item() == tuple(fit.selected_features_)
    assert fit.transform(x[fit.required_features_]).columns.tolist() == fit.selected_features_


def test_skip_large_explicit_outputs_before_fit(monkeypatch):
    x, y, kw = example("temporal")
    monkeypatch.setattr("mifsift.compose.memory_limit", lambda: 1024)
    monkeypatch.setattr(
        ms.TemporalFeatures, "fit_transform", lambda *args: pytest.fail("unexpected fit")
    )
    monkeypatch.setattr(
        ms.EmbeddingFeatures, "fit_transform", lambda *args: pytest.fail("unexpected fit")
    )
    with pytest.raises(MemoryError, match="Combined builder outputs"):
        ms.auto_select(x, y, **kw)


def test_frozen_recipe_for_class_geometry_still_gets_its_clock(monkeypatch):
    # Force selection of an actual neighbour recipe so the replay test does
    # not depend on whether a sklearn version prefers the proxy model.
    def geometry_only(search, proposed, origins, *args):
        chosen = next(name for name, family in origins.items() if family.startswith("geometry_"))
        return [chosen], pd.DataFrame()

    monkeypatch.setattr("mifsift.auto.compete", geometry_only)
    x, y, kw = example("raw")
    kw["generation"] = "always"
    op = ms.AutoSelector(**kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
        train = op.fit_transform(x.iloc[:2000], y[:2000])
    assert "at" in op.required_features_
    assert train.columns[0].startswith("geometry_")
    future = x.iloc[2000:]
    pd.testing.assert_frame_equal(
        op.transform(future),
        pd.concat(op.transform_batches(future[op.required_features_], batch_size=65)),
    )


def test_dominated_wider_reference_is_not_a_free_simplification(monkeypatch):
    y = np.arange(900) % 2
    s = Tournament({c: pd.Series(y) for c in "abc"}, y, 600, 900, 2**24)

    def score(names, *, include_blocks=False):
        if not names:
            return 0.5, 0.5
        raw = "c" not in names
        result = (
            (0.6, 0.6, np.array([0.6, 0.6, 0.6])) if raw else (0.7, 0.7, np.array([0.7, 0.9, 0.5]))
        )
        return result if include_blocks else result[:2]

    monkeypatch.setattr(s.probe, "evaluate", score)
    features, table = compete(
        s,
        ["c"],
        dict.fromkeys("abc", "input"),
        {},
        {"c": ("temporal", 0, 3)},
        set(),
        "light",
        "auto",
        2**24,
    )
    assert features == ["c"]
    assert table.loc[table.winner, "reason"].item() == "compact_incumbent"
    assert table.iloc[0]["size"] == 2
