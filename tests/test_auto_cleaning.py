"""Default three-stage cleaning, cross-family comparisons and validation gates."""

import numpy as np
import pandas as pd
import pytest

import mifsift as ms
from mifsift import auto_search
from mifsift.auto_cleaning import CandidateScreen, _information


def test_full_screen_reports_representatives_and_distinguishes_monotonicity():
    rng = np.random.default_rng(42)
    a = rng.lognormal(size=4000)
    y = rng.binomial(1, np.where(a > 4, 0.7, 0.01))
    x = pd.DataFrame(dict(amount=a, copy=a, empty=np.nan, one=1))
    fs = ms.auto_select(x, y, generation="always")
    assert fs.selected_features_ == ["amount"]
    assert fs.geometry_ == {"medium": "no_time"}
    stages = fs.funnel_.set_index("stage")
    assert stages.index.tolist() == [
        "input",
        "generation",
        "post_generation",
        "tournament",
        "redundancy",
    ]
    assert stages.loc["input", "excluded"] == 3
    assert stages.loc["tournament", "candidates"] == (
        stages.loc["input", "retained"]
        + stages.loc["post_generation", "retained"]
        + (fs.generated_cleaning_.reason == "group_alternative").sum()
    )
    assert (stages.excluded == stages.candidates - stages.retained).all()
    assert (stages.excluded >= 0).all()
    report = fs.generated_cleaning_
    absolute = report[report.feature.str.contains("gen__abs__")].iloc[0]
    assert absolute.reason == "duplicate" and absolute.representative == "amount"
    assert ((report.reason == "monotone_alternative") & (report.representative == "amount")).any()
    assert fs.funnel_.attrs["avoided_cells"] >= len(x)
    html = fs.to_html()
    assert "Путь признаков до модели" in html and "Очистка после генерации" in html
    off = fs.set_params(tabular=False).fit(x, y)
    assert not hasattr(off, "cleaning_")
    assert not any(c.startswith("tabular_") for c in off.generation_)
    assert not off.input_groups_.size and off.geometry_ == {}


def test_default_formulas_win_on_interaction_and_replay_without_unused_fields():
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(2, 3000))
    y = (a * b + rng.normal(0, 0.35, len(a)) > 1.3).astype(int)
    x = pd.DataFrame(dict(a=a, b=b, copy=a, one=1, empty=np.nan))
    fs = ms.AutoSelector().fit(x, y)
    # Different sklearn versions can also admit a sum alongside the product.
    (product,) = [c for c in fs.selected_features_ if "gen__product__" in c]
    assert not set(fs.selected_features_).intersection({"copy", "one", "empty"})
    assert fs.audit_.score.iloc[0] > 0.75
    data = x[["a", "b"]]
    result = fs.transform(data)
    np.testing.assert_allclose(result[product], a * b, rtol=1e-6)
    pd.testing.assert_frame_equal(result, pd.concat(fs.transform_batches(data, batch_size=107)))
    changed = y.copy()
    changed[-500:] = 1 - changed[-500:]
    with pytest.warns(ms.UnconfirmedSelectionWarning):
        again = ms.auto_select(x, changed)
    assert again.selected_features_ == fs.selected_features_
    pd.testing.assert_frame_equal(again.generated_cleaning_, fs.generated_cleaning_)


def test_group_planning_and_cross_family_exact_match():
    a, b = np.random.default_rng(7).normal(size=(2, 2000))
    bank = pd.DataFrame(dict(a=a, reverse=-a, b=b)).to_dict("series")
    screen = CandidateScreen(bank, np.arange(len(a)) % 2, 1 << 20)
    assert screen.sources(list(bank), "light", 2) == ["a", "b"]
    assert screen.planning[1]["deferred"]
    first = pd.Series(a * b)
    assert screen.inspect("light", "history", "h", first, False)[0]
    bank["h"] = first
    assert screen.inspect("medium", "formulas", "f", first.copy(), False) == (
        False,
        "duplicate of h",
        "h",
    )
    assert screen.inspect("medium", "formulas", "leak", first, True)[1] == "target_proxy"


@pytest.mark.parametrize("difference", [np.nan, 2.0])
def test_unseen_disagreement_does_not_count_as_monotone(difference):
    raw = pd.Series(np.arange(6000, dtype=float))
    screen = CandidateScreen({"x": raw}, np.arange(len(raw)) % 2, 1 << 20)
    altered = raw.copy()
    outside = np.setdiff1d(np.arange(len(raw)), np.union1d(screen.rows, screen.probe))
    altered.iloc[outside[-1]] = difference
    assert screen.inspect("medium", "rules", "r", altered, False) == (True, "near_match", "x")


def test_rare_disagreement_is_preserved_and_conditional_information_is_in_nats():
    y = np.arange(2000) % 2
    z = np.arange(len(y)) // 2 % 2
    x = z.copy()
    x[10] ^= 1
    screen = CandidateScreen({"z": pd.Series(z)}, y, 1 << 20)
    assert screen.inspect("heavy", "rules", "flag", pd.Series(x), False) == (
        True,
        "near_match",
        "z",
    )
    assert _information(z, y, z) == pytest.approx(0)
    assert _information(y ^ z, y, z) == pytest.approx(np.log(2) - 1 / len(y))


def test_formula_must_beat_constant_even_if_incumbent_is_worse(monkeypatch):
    y = np.tile([0, 1, 0, 1], 120)
    tournament = auto_search.Tournament({}, y, 120, len(y), 1 << 20)

    def predict(names):
        if not names:
            score = np.full(360, 0.5)
        elif tuple(names) == ("formula",):
            score = np.tile([1.0, 0.6, 0.8, 0.2, 0.4, 0.0], 60)
        else:
            score = np.tile([1.0, 0.4, 0.8, 0.2, 0.6, 0.0], 60)
        return np.column_stack((1 - score, score))

    monkeypatch.setattr(tournament.probe, "predict", predict)
    monkeypatch.setattr(auto_search, "_paired_error", lambda *args: 0.0)
    tournament.offer(["raw"], "incumbent")
    tournament.challenge(["formula"], {})
    original, trial = tournament.trials[:2]
    assert original["tune_ap"] < trial["tune_ap"] < 0.5
    assert trial["advance_gain"] > 0
    assert not trial["advanced"] and tournament.best is original


@pytest.mark.parametrize("late_drop", [False, True])
def test_formula_join_is_checked_against_already_scored_subsets(monkeypatch, late_drop):
    y = np.tile([0, 1], 240)
    tournament = auto_search.Tournament({}, y, 120, len(y), 1 << 20)
    probe = tournament.probe
    subset, base = ("signal",), ("signal", "noise")
    joined = (*base, "product")
    # Reproduce the situation after an earlier challenger failed its paired
    # test. The incumbent may have a lower score than an evaluated subset.
    scores = {subset: 0.85, base: 0.60, joined: 0.80, (): 0.50}

    def predict(names):
        labels = y[120:]
        score = np.full(len(labels), 0.5)
        if tuple(names) in (subset, joined):
            score[:] = labels
        if tuple(names) == subset and late_drop:
            # The last block has reversed ordering with few ties.
            score[-120:] = np.tile([1.0, 0.3, 0.7, 0.0], 30)
        return np.column_stack((1 - score, score))

    monkeypatch.setattr(probe, "predict", predict)
    monkeypatch.setattr(probe, "score", lambda names: (scores.get(tuple(names), 0.1),) * 2)
    monkeypatch.setattr(auto_search, "_paired_error", lambda *args: 0.01)
    tournament.offer(base, "mi+anova")
    tournament.offer(subset, "single")
    tournament.best = tournament.trials[0]
    tournament.challenge(["product"], {})
    assert tournament.best["features"] == (joined if late_drop else subset)
    assert tournament.best["advanced"]
    assert tournament.trials[-1]["advanced"] == late_drop
