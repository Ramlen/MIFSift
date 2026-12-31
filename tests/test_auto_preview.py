"""Preview proposals never supply reported model quality or audit predictions."""

import numpy as np
import pandas as pd
import pytest

import mifsift as ms
from mifsift.auto_preview import _sample, promote, ranked_signals
from mifsift.auto_search import Tournament


def test_keep_scarce_class_and_restore_mass():
    y = np.r_[np.zeros(54000, dtype=int), np.ones(120, dtype=int)]
    for labels in (y, 1 - y):
        rows, w = _sample(labels, 6144)
        assert np.all(np.diff(rows) > 0)
        assert np.bincount(labels[rows]).min() == 120
        np.testing.assert_allclose(np.bincount(labels[rows], weights=w), np.bincount(labels))


def test_preview_only_promotes_finalists_and_cannot_see_audit():
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(17300, 11))).add_prefix("x")
    y = (x.x0 + x.x2 * x.x1 + rng.normal(size=len(x)) > 1.5).to_numpy(dtype=int, copy=True)
    weights = rng.uniform(0.3, 2, size=len(x))

    def contest(limit=256 << 20):
        return Tournament(x, y, 13000, 16000, limit, weights=weights)

    game = contest()
    game.offer(["x0"], "incumbent")
    result = promote(game, list(x), 4, 20)
    assert 0 < len(result) <= 4
    assert len(game.trials) == game.probe.fits == 1
    assert game.preview_fits > 4
    assert all(p["train_rows"] == 6144 and p["tune_rows"] == 3000 for p in game.previews)
    assert {t["features"] for t in game.previews if t["promoted"]} == set(result)
    y[16000:] = 1 - y[16000:]
    x.iloc[16000:] = 1e6
    other = contest()
    other.offer(["x0"], "incumbent")
    assert result == promote(other, list(x), 4, 20)
    assert other.previews == game.previews
    assert promote(contest(1 << 20), list(x), 4, 20) is None
    for names in result:
        game.offer(names, "pareto")
        assert game.trials[-1]["tune_ap"] == pytest.approx(other.probe.score(names)[1])


def test_fast_search_falls_back_to_full_at_low_support():
    rng = np.random.default_rng(782)
    x = pd.DataFrame(rng.normal(size=(900, 7))).add_prefix("x")
    y = (x.x1 + rng.normal(size=len(x)) > 1).to_numpy(int)
    game = Tournament(x, y, 600, 800, 128 << 20)
    game._explore(list(x), 4)
    assert not game.previews and game.preview_fits == 0
    assert "pareto" in {r["method"] for r in game.trials}
    with pytest.raises(ValueError, match="search_mode"):
        ms.auto_select(x, y, search_mode="quickest")


def test_nonlinear_discovery_with_mature_earlier_period():
    rng = np.random.default_rng(528)
    x = pd.DataFrame({"n": rng.normal(size=2100), "u": rng.uniform(size=2100)})
    y = (np.sin(x.u * 24 * np.pi) > 0).to_numpy(dtype=int, copy=True)
    t = np.arange(len(y))
    t[760:800] = 800
    release = t.copy()
    release[:240] = 1020

    def signals():
        game = Tournament(x, y, 1600, 2000, 128 << 20)
        return ranked_signals(game, list(x), t, release)

    before = signals()
    assert before.attrs["early_rows"] == 520
    assert before.loc[before.proposed, "feature"].tolist() == ["u"]
    y[:240] = 1 - y[:240]
    y[760:800] = 1 - y[760:800]
    y[1600:] = 1 - y[1600:]
    pd.testing.assert_frame_equal(signals(), before)


def test_periodic_signal_outside_marginal_top_k():
    rng = np.random.default_rng(99)
    x = pd.DataFrame(rng.uniform(size=(6400, 96))).add_prefix("x")
    y = (np.sin(x.x92 * np.pi * 24) > 0).to_numpy(int)
    x.iloc[:, :64] = x.iloc[:, :64].to_numpy() + 0.08 * y[:, None]
    op = ms.auto_select(x, y, effort="heavy", generation="off")
    assert op.nonlinear_report_.feature.iloc[0] == "x92"
    assert op.nonlinear_report_.proposed.iloc[0]
    assert "x92" in op.selected_features_
    assert op.audit_.score.iloc[0] > 0.95


@pytest.mark.parametrize("event_ap,expected", [(0.65, "core"), (0.9, "nonlinear")])
@pytest.mark.parametrize("reverse", [False, True])
def test_one_specialist_cannot_weaken_the_family_reference(event_ap, expected, reverse):
    from types import SimpleNamespace

    from mifsift.auto_families import _pool

    trials = [
        dict(method="mi", score=0.5, tune_ap=0.8, features=("core",)),
        dict(method="replicated_xi", score=0.6, tune_ap=event_ap, features=("nonlinear",)),
    ]
    if reverse:
        trials.reverse()
    diag = {}
    game = SimpleNamespace(records=[], trials=trials)
    groups = {"core": (), "nonlinear": (), "other": ("rules",)}
    pool = list(_pool(game, ("other",), groups, "heavy", set(), diag))
    assert pool[0] == ("reference", (expected,))
    if event_ap < 0.8:
        assert diag["protected_references"] == [("mi", "replicated_xi", 0.8, event_ap)]
