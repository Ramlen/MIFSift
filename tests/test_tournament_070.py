"""Policy, fit budget, cutoff ties, prefix selection and independent checks."""

from importlib import import_module

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.metrics import average_precision_score, log_loss

from mifsift import Config, quick_select, recommend, visualize
from mifsift.tournament import _leaders, _prefixes, _prune


def data():
    rng = np.random.default_rng(591)
    x = rng.normal(size=(2400, 7))
    y = rng.binomial(1, expit(-1.6 + x[:, 0] + 1.8 * x[:, 1] + 1.3 * (x[:, 2] ** 2 > 1.8)))
    return pd.DataFrame(x, columns=["base", "a", "b", "c", "d", "e", "f"]).assign(y=y)


def full(df, **kwargs):
    opts = dict(
        device="cpu",
        top_k=3,
        strategy="conditional_tournament",
        final_model="boost",
        config=Config(iterations=9),
        method=["mi", "anova", "jmi"],
    )
    return recommend(df, "y", **(opts | kwargs))


@pytest.mark.parametrize("budget", [1, 3, 5, 6])
def test_budgeted_single_screen_and_cached_identical_sets(budget):
    df = data()
    r = quick_select(
        df,
        "y",
        features=["a"],
        return_report=True,
        device="cpu",
        budget=budget,
        strategy="tournament",
    )
    assert r.audit.strategy.item() == "tournament"
    assert r.audit.budget.item() == budget == len(r.search) == r.report.method.nunique()
    assert r.audit.n_subsets_evaluated.item() == 2  # the base and only one unique nonempty set
    assert r.audit.n_selector_evaluations.item() == budget
    assert r.audit.winner.item() in set(r.report.method)
    assert r.report.n_scored.eq(1440).all()
    assert r.features_to_add == ["a"]
    assert r.overview.winner.sum() == 1
    assert all(len(entry) == 3 for entry in r.search.window_gains)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"budget": 0},
        {"budget": 7, "strategy": "tournament"},
        {"budget": 8},
        {"budget": True},
        {"budget": 1.1},
        {"strategy": "bad"},
    ],
)
def test_invalid_quick_tournament_controls(kwargs):
    with pytest.raises(ValueError):
        quick_select(data(), "y", device="cpu", **kwargs)


def test_quick_legacy_and_budgeted_share_return_contract():
    df = data()
    for strategy in ["tournament", "search"]:
        opts = dict(device="cpu", strategy=strategy, on_failure="reject")
        r = quick_select(df, "y", return_report=True, **opts)
        assert r.features_to_add == quick_select(df, "y", **opts)
        assert r.audit.strategy.item() == strategy
        if strategy == "search":
            assert "final" in set(r.overview.method)
        else:
            assert r.audit.n_subsets_evaluated.item() <= 6


def test_halving_keeps_cutoff_ties_and_two_finalists():
    leaders = [dict(penalized_gain=x, mean_size=3) for x in (4, 3, 3, 1)]
    assert _prune(leaders, 1) == [leaders[-1]]
    assert leaders[-1]["eliminated_after"] == 1
    assert not _prune(leaders[:2], 2)
    assert not _prune([leaders[0]] * 5, 1)
    assert _prefixes(5) == (1, 2, 4, 5)


def test_halving_skips_losers_on_future_windows_and_refit(monkeypatch):
    module = import_module("mifsift.recommend")
    original = module.select
    calls = []

    def select(*args, **kw):
        report = original(*args, **kw)
        methods = report.method.unique().tolist()
        calls.append(methods)
        # Force three distinct slates, one deliberately uninformative.
        for method, name in {"mi": "a", "anova": "c", "jmi": "b"}.items():
            mask = report.method == method
            report.loc[mask, "selected"] = report.loc[mask, "feature"] == name
        return report

    monkeypatch.setattr(module, "select", select)
    r = full(data(), strategy="tournament", elimination=True)
    assert list(map(len, calls)) == [3, 2, 2, 2]
    assert r.audit.n_selector_evaluations.item() == sum(map(len, calls))
    loser = r.overview.loc[r.overview.eliminated].iloc[0]
    assert loser.eliminated_after == 1 and loser.time_windows == 1
    assert loser.method not in set(r.report.method) and not loser.winner
    assert all(loser.method not in methods for methods in calls[1:])
    assert r.search.loc[r.search.method == loser.method, "eliminated"].tolist() == [True]
    assert r.audit.n_eliminated.item() == 1 and len(r.search) == 7
    pytest.importorskip("matplotlib")
    view = visualize(r, data(), "y")
    assert "Выбыл после окна" in view.to_html()
    assert "Финалисты турнира" in {x.get_text() for x in view.plot("methods").texts}


def test_one_window_never_drops_a_selector():
    r = full(data(), conditional=["base"], time_windows=1, elimination=True)
    assert r.audit.n_eliminated.item() == 0
    assert set(r.report.method) == set(r.overview.method)
    assert r.audit.n_selector_evaluations.item() == 6


def test_conditional_requires_a_reference_and_valid_controls():
    with pytest.raises(ValueError, match="baseline"):
        full(data())
    with pytest.raises(ValueError, match="elimination"):
        full(data(), strategy="search", elimination=True)
    with pytest.raises(ValueError, match="boolean"):
        full(data(), conditional=["base"], elimination=1)


def test_prefix_is_selected_globally_instead_of_peeking_within_each_window():
    rows = {}
    for prefix, gains in [(1, [0.1, 0.2]), (2, [0.3, -0.1])]:
        rows["mi", prefix] = [
            dict(
                method="mi",
                prefix=prefix,
                features=tuple(range(prefix)),
                baseline=0.3,
                gain=delta,
                score=0.3 + delta,
                penalized_gain=delta,
                n_scored=20,
                positives=7,
            )
            for delta in gains
        ]
    result = _leaders(rows, ["mi"], "ap", "boost", 0)[0]
    assert result["prefix"] == 1
    assert result["gain"] == pytest.approx((0.1 + 2 * 0.2) / 3)


@pytest.mark.parametrize("metric", ["ap", "logloss"])
def test_conditional_competes_with_stronger_reference_and_never_uses_audit_to_fit(metric):
    df = data()
    opts = dict(baseline="base", final_metric=metric, elimination=True)
    r = full(df, **opts)
    assert "base" not in set(r.report.feature)
    assert set(r.search.prefix) == {1, 2, 3}
    for row in r.search.itertuples():
        lo = row.n_train
        test = df.iloc[lo : lo + row.n_scored]
        fun = log_loss if metric == "logloss" else average_precision_score
        ref = fun(test.y, expit(test.base))
        assert row.frozen_score == pytest.approx(ref)
        expected = (min if metric == "logloss" else max)(ref, row.refitted_baseline)
        assert row.baseline == pytest.approx(expected)
        assert row.gain == pytest.approx(
            (expected - row.score) if metric == "logloss" else (row.score - expected)
        )
    changed = df.copy()
    changed.loc[1920:, "y"] = 1 - changed.loc[1920:, "y"]
    updated = full(changed, **opts)
    for field in ("overview", "ranking", "search", "report"):
        pd.testing.assert_frame_equal(getattr(r, field), getattr(updated, field))
    assert updated.selected_features == r.selected_features
    assert not updated.features_to_add and not updated.audit.fallback.item()


def test_conditional_protected_columns_and_inference():
    r = full(data(), conditional=["base"], p_value=True, n_bootstrap=9, method=["mi", "anova"])
    assert "base" not in set(r.report.feature) and "base" not in r.selected_features
    assert r.features_to_add == r.confirmed_features
    assert not r.audit.fallback.item()
    assert r.report.q_value.between(0, 1).all()
    assert len(r.selected_features) <= r.audit.winning_prefix.item() <= 3
    assert r.audit.p_value.between(0, 1).all()


def test_profile_preserves_screen_type_when_audit_contains_strings():
    df = data()
    df["a"] = df.a.astype(object)
    r = quick_select(df, "y", ["a"], return_report=True, device="cpu")
    df.loc[len(df) - 1, "a"] = "new text"
    assert visualize(r, df, "y").profiles["a"].kind == "numeric"


def test_conditional_fitted_model_matches_frozen_probabilities():
    from sklearn.linear_model import LogisticRegression

    df = data()
    classifier = LogisticRegression().fit(df.iloc[:400][["base"]], df.y.iloc[:400])
    history = df.iloc[400:]
    reference = classifier.predict_proba(history[["base"]])[:, 1]
    a = full(history, conditional=["base"], baseline=classifier)
    b = full(history, conditional=["base"], baseline=reference, baseline_kind="probability")
    assert a.selected_features == b.selected_features
    np.testing.assert_allclose(a.search.gain, b.search.gain)
    np.testing.assert_allclose(a.audit.gain_vs_frozen, b.audit.gain_vs_frozen)
