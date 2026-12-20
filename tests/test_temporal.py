"""Policy, chronological scoring and locked-audit regression tests."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mifsift import Config, UnconfirmedSelectionWarning, quick_select, recommend, visualize
from mifsift.temporal import periods
from mifsift.validation import Evaluator


def sample(reverse=False):
    rng = np.random.default_rng(349)
    y = np.arange(1500) % 2
    x = y + rng.normal(0, 0.15, len(y))
    if reverse:
        x[1200:] = 1 - x[1200:]
    return pd.DataFrame(dict(signal=x, noise=rng.normal(size=len(y)), y=y))


def run(frame, route, **kw):
    if route == "quick":
        return quick_select(frame, "y", return_report=True, device="cpu", **kw)
    return recommend(
        frame,
        "y",
        strategy=route,
        method=["mi", "anova"],
        final_model="boost",
        device="cpu",
        config=Config(iterations=6),
        **kw,
    )


@pytest.mark.parametrize("route", ["quick", "search", "tournament"])
def test_locked_audit_and_provisional_policy(route):
    strong = run(sample(), route, features=["signal"])
    with pytest.warns(UnconfirmedSelectionWarning, match="unconfirmed") as notices:
        weak = run(sample(True), route, features=["signal"])
    assert len(notices) == 1
    assert strong.selected_features == weak.selected_features == ["signal"]
    assert strong.confirmed_features == ["signal"]
    assert weak.confirmed_features == [] and weak.features_to_add == ["signal"]
    assert weak.audit.fallback.item() and weak.audit.decision.item() == "provisional"
    strict = run(sample(True), route, features=["signal"], on_failure="reject")
    assert strict.features_to_add == strict.confirmed_features == []
    assert strict.audit.decision.item() == "rejected"
    for field in ("report", "ranking", "overview", "search"):
        pd.testing.assert_frame_equal(getattr(strong, field), getattr(weak, field))
    pytest.importorskip("matplotlib")
    view = visualize(weak, sample(True), "y")
    html = view.to_html()
    assert "Предварительный набор" in html and "вернул пустой список" not in html
    assert "Не подтверждён" in html
    assert view.plot("ranking").axes and view.plot("methods").axes


@pytest.mark.parametrize("route", ["quick", "search", "tournament"])
@pytest.mark.parametrize("kwargs", [{"conditional": ["noise"]}, {"baseline": "noise"}])
def test_additions_are_never_provisional(route, kwargs):
    r = run(sample(True), route, features=["signal"], **kwargs)
    assert not r.audit.fallback.item()
    assert r.features_to_add == r.confirmed_features
    assert not r.features_to_add and not r.audit.confirmed.item()
    assert r.audit.decision.item() in ("rejected", "empty")
    if r.audit.gain.item() > 0:
        assert r.audit.decision_reason.item() in ("unstable_gain", "no_gain_vs_frozen")


def test_chronological_period_weights_are_applied_before_audit():
    df = sample()
    r = run(df, "search", time_windows=3)
    assert r.audit.chronological.item() and r.audit.time_windows.item() == 3
    for row in r.overview.itertuples():
        np.testing.assert_allclose(row.window_weights, np.array([1, 2, 3]) / 6)
        assert row.gain == pytest.approx(np.dot(row.window_gains, row.window_weights))
    pooled = run(df, "search", time_windows=1)
    assert pooled.audit.time_windows.item() == 1
    assert "within_time_mi" not in pooled.ranking
    assert run(df, "search", chronological=False).audit.time_windows.item() == 1


def test_time_confounder_and_future_tuning_reversal():
    # A time indicator predicts the pooled target, but has no within-period signal.
    rng = np.random.default_rng(6)
    period = np.repeat(np.arange(6), 300)
    y = rng.binomial(1, np.where(period % 2, 0.9, 0.1))
    frame = pd.DataFrame(dict(clock=period, signal=y + rng.normal(0, 0.22, len(y)), y=y))
    r = run(
        frame,
        "search",
        split=(np.arange(1200), np.arange(1200, 1500), np.arange(1500, 1800)),
        time_windows=2,
    )
    ranking = r.ranking.set_index("feature")
    assert ranking.loc["clock", "within_time_mi"] == pytest.approx(0, abs=1e-10)
    assert ranking.loc["signal", "within_time_mi"] > 0
    assert "signal" in r.features_to_add


def test_periods_do_not_split_interleaved_groups_or_single_class():
    g = np.repeat(np.arange(12), 20)
    g[75], g[85] = g[85], g[75]
    data = SimpleNamespace(temporal=True, y=np.arange(240) % 2, groups=g)
    blocks = periods(data, np.arange(240), 3)
    assert len(blocks) == 3
    np.testing.assert_array_equal(np.concatenate(blocks), np.arange(240))
    assert sum(len(set(g[b])) for b in blocks) == len(set(g))
    data.y[:230] = 0
    assert not periods(data, np.arange(240), 3)


def test_tournament_uses_expanding_training_and_refits_before_audit(monkeypatch):
    sizes = []
    original = Evaluator.predict

    def spy(self, names):
        sizes.append((self.rows[self.tr].max(), self.rows[self.va].min(), self.rows[self.va].max()))
        return original(self, names)

    monkeypatch.setattr(Evaluator, "predict", spy)
    frame = sample()
    r = run(frame, "tournament", time_windows=3)
    assert all(x < y for x, y, _ in sizes)
    assert set(sizes) == {
        (899, 900, 999),
        (999, 1000, 1099),
        (1099, 1100, 1199),
        (1199, 1200, 1499),
    }
    assert sum(end == 1499 for _, _, end in sizes) == 2
    assert len(r.search) == 6 and r.overview.winner.sum() == 1
    assert r.audit.winner.item() in ("mi", "anova")
    assert r.audit.winner.item() == r.overview.loc[r.overview.winner, "method"].item()
    assert r.report.n_scored.eq(1200).all()
    assert visualize(r, frame, "y").profiles["signal"].n == 1200
    for row in r.overview.itertuples():
        assert row.gain == pytest.approx(np.dot(row.window_gains, row.window_weights))


def test_tournament_handles_constant_and_copy_of_target():
    frame = sample()
    frame["proxy"] = 1 - frame.y
    frame["blank"] = None
    r = run(frame, "tournament", features=["proxy", "blank"])
    assert not r.features_to_add and not r.audit.fallback.item()
    assert r.ranking.set_index("feature").loc["proxy", "decision"] == "target_proxy"
    r = recommend(
        frame,
        "y",
        features=["proxy", "signal"],
        method="jmi",
        device="cpu",
        final_model="boost",
        top_k=1,
        shortlist_size=1,
    )
    assert r.features_to_add == ["signal"]


@pytest.mark.parametrize(
    "opt",
    [
        {"time_windows": 0},
        {"time_windows": False},
        {"time_windows": 33},
        {"chronological": "y"},
        {"on_failure": "accept"},
    ],
)
def test_invalid_options(opt):
    with pytest.raises(ValueError):
        run(sample(), "search", **opt)
    with pytest.raises(ValueError):
        run(sample(), "quick", **opt)


def test_invalid_tournament_and_temporal_cv():
    with pytest.raises(ValueError, match="chronological"):
        run(sample(), "tournament", chronological=False)
    with pytest.raises(ValueError, match="strategy"):
        recommend(sample(), "y", strategy="future")
    with pytest.raises(ValueError, match="Temporal"):
        recommend(
            sample(),
            "y",
            method="newton",
            device="cpu",
            chronological=True,
            cv=[(np.arange(400, 800), np.arange(400))],
        )


def test_tuning_constraint_never_bypassed_but_positive_penalty_allows_warning():
    with pytest.warns(UnconfirmedSelectionWarning):
        r = run(sample(True), "search", features=["signal"], min_gain=0.001)
    assert r.audit.fallback.item()
    for route in ["search", "tournament"]:
        assert not run(sample(), route, min_gain=5).features_to_add


def test_sparse_audit_only_returns_unconfirmed_proposal():
    x = sample()
    x.loc[1200:, "y"] = 0
    x.loc[1201, "y"] = 1
    with pytest.warns(UnconfirmedSelectionWarning):
        q = quick_select(x, "y", features=["signal"], return_report=True, device="cpu")
    assert not q.confirmed_features and q.features_to_add == ["signal"]


def test_frozen_baseline_is_an_additional_guard():
    from mifsift.temporal import decision

    row = dict(status="improved", features=["x"], gain=0.01, gain_vs_frozen=-0.01)
    decision(row, allow_fallback=False, weak_tuning=False)
    assert row["decision"] == "rejected"
    assert row["decision_reason"] == "no_gain_vs_frozen"


def test_tournament_inference_and_visualization():
    frame = sample()
    result = run(frame, "tournament", p_value=True, n_bootstrap=9)
    assert result.report.p_value.between(0, 1).all()
    assert result.report.q_value.between(0, 1).all()
    assert result.audit.p_value.between(0, 1).all()
    pytest.importorskip("matplotlib")
    view = visualize(result, frame, "y")
    assert "Турнир на прошлых окнах" in view.to_html()
    assert view.plot("methods").axes
