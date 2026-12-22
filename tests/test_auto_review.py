"""Separate stability, ablation and deployment checks for automatic review."""

import pickle
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.metrics import mutual_info_score

import mifsift as ms
from mifsift.auto_passport import _lineage
from mifsift.auto_review import _eligible, _recent_probe, review
from mifsift.auto_search import _Probe
from mifsift.auto_stability import _information, _shadow_table, _windows, temporal_screen
from mifsift.history import _NAT


def example():
    rng = np.random.default_rng(855)
    x = pd.DataFrame(rng.normal(size=(5000, 8)), columns=list("abcdefgh"))
    y = rng.binomial(1, np.where(x.a > 1, 0.82, 0.03))
    return x, y


def test_review_does_not_read_audit():
    x, y = example()
    op = ms.auto_select(x, y, effort="light")
    y[-1000:] = 0
    with pytest.warns(ms.UnconfirmedSelectionWarning):
        other = ms.auto_select(x, y, effort="light")
    for a in (
        "stability_",
        "stability_blocks_",
        "family_loco_",
        "shadow_report_",
        "validation_blocks_",
    ):
        pd.testing.assert_frame_equal(getattr(op, a), getattr(other, a))
    pd.testing.assert_frame_equal(
        op.passport_.drop(columns="family_seconds"), other.passport_.drop(columns="family_seconds")
    )
    assert op.stability_.set_index("feature").loc["a", "status"] == "stable"
    assert op.selected_features_ == other.selected_features_
    assert op.review_budget_["comparisons"] <= 1 and op.review_budget_["reused"] > 0
    assert (op.shadow_report_.expected_false > 0).all()
    assert op.shadow_report_.estimated_fdp.between(0, 1).all()
    assert "Паспорта финалистов" in op.to_html()
    assert "Теневые признаки" in op.to_html()
    assert "Перестановок на блок" in op.to_html()
    restored = pickle.loads(pickle.dumps(op))
    pd.testing.assert_frame_equal(op.transform(x), restored.transform(x[op.required_features_]))


def test_separate_report_and_no_change_modes():
    x, y = example()
    old = ms.auto_select(x, y, review="off")
    check = ms.auto_select(x, y, review="report")
    assert old.review_budget_["reason"] == "disabled"
    assert old.stability_.empty and old.family_loco_.empty and old.shadow_report_.empty
    assert len(check.stability_) and not check.family_loco_.accepted.any()
    pd.testing.assert_frame_equal(old.trials_, check.trials_)
    pd.testing.assert_frame_equal(old.transform(x), check.transform(x))
    assert clone(check).review == "report"
    del check.review
    assert clone(check).review == "off"
    with pytest.raises(ValueError, match="review"):
        ms.auto_select(x, y, review=False)


def test_segments_name_the_condition_as_a_parent():
    r = pd.DataFrame(dict(feature=["f"], sequence=["amount"], segment_by=[("channel", "city")]))
    src, text = _lineage(
        "segments__f",
        "segments",
        {"segments": SimpleNamespace(columns=("user", "time", "amount", "channel", "city"))},
        {"segments": r},
    )
    assert src == ("amount", "channel", "city") and text == "f"


def test_reversal_and_emergence_with_unknown_categories_and_missingness():
    x, y = example()
    rng = np.random.default_rng(173)
    late = np.arange(len(y)) >= 2750
    x["direction"] = np.where(late, -1, 1) * y + rng.normal(scale=0.25, size=len(y))
    x["fresh"] = np.where(late, y, np.where(np.arange(len(y)) < 1375, 0.25, 0.75))
    x["fading"] = np.where(late, 0.5, y + rng.normal(scale=0.25, size=len(y)))
    x["category"] = pd.Categorical(np.where(late, "new", np.where(x.b > 0, "A", "B")))
    x.loc[late, "c"] = np.nan
    op = ms.auto_select(x, y, effort="medium")
    st = op.stability_.set_index("feature")
    assert st.at["direction", "status"] == "reversed"
    assert st.at["fresh", "status"] == "emerging"
    assert st.at["fading", "status"] == "fading"
    assert st.at["c", "recent_missing"] == 1
    assert st.at["category", "distribution_tv"] == pytest.approx(1)
    assert len(op.stability_blocks_) == 4 * len(st)
    assert set(op.selected_features_) == set(op.passport_.query("selected").feature)


def test_strict_release_mask_and_equal_times_in_each_recent_model():
    y = np.arange(2000) % 2
    x = pd.DataFrame({"n": np.arange(len(y))})
    clock = np.arange(len(y)) // 4
    known = clock + 3
    known[::19] = _NAT
    s = SimpleNamespace(probe=_Probe(x, y, 950, 1900, 2**24), y=y[:950], values=x)
    rows = list(_windows(s.probe, clock, known))
    assert len(rows) == 4
    for (_, _, first), (_, _, last) in [(rows[0], rows[1]), (rows[2], rows[3])]:
        assert clock[first].max() < clock[last].min()
        assert known[first].max() < clock[last].min()
        assert not np.any(known[first] == _NAT)
    for late in (False, True):
        recent = _recent_probe(s, clock, known, 2**24, late)
        ids = recent.values["n"].to_numpy()
        assert known[ids[: recent.start]].max() < clock[ids[recent.start :]].min()
        assert (ids < 1900).all()
        assert not np.any(known[ids] == _NAT)
    assert temporal_screen(s, ["n"], "light", clock, known, 128)[-1]["reason"] == "memory"


def test_shadow_information_and_threshold_counts_including_ties():
    x = np.array([[0, 1, 1, 1, 2, 2], [0, 2, 1, 0, 1, 0]], dtype=np.int32)
    y = np.array([0, 2, 1, 2, 1, 2], dtype=np.int32)
    perms = [np.arange(len(y)), np.arange(len(y))[::-1]]
    got = _information(x, y, 3, perms)
    expected = [[len(y) * mutual_info_score(c, y[ix]) for c in x] for ix in perms]
    np.testing.assert_allclose(got, expected, atol=1e-10)
    r = _shadow_table(["a", "b", "c"], np.array([[5, 5, 3], [2, 5, 1], [3, 4, 0]]))
    assert r.discoveries.tolist() == [2, 2, 3]
    assert r.expected_false.tolist() == [1, 1, 2]
    assert r.shadow_tail.tolist() == pytest.approx([1 / 3, 2 / 3, 1 / 3])


def test_guard_keeps_coherent_loss_and_never_uses_empty_replacement():
    row = dict(candidate=("x",), block_se=0.04, candidate_ap=0.6, contribution=0.005)
    assert _eligible(row, np.array([-0.002, 0, 0.001]), 0.02, True) == "persistent_gain"
    assert _eligible(row, np.array([-0.002, 0, -0.001]), 0.02, True) == "simplify"
    assert _eligible(row, np.array([np.nan, 0, np.nan]), 0.02, True) == "limited"
    assert _eligible(dict(candidate=()), np.zeros(3), 0.02, True) == "reference"


def test_multiclass_shadows_do_not_invent_direction():
    x, _ = example()
    y = np.digitize(x.a, [-0.5, 0.5])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        op = ms.auto_select(x, y, effort="light")
    assert op.stability_blocks_.direction.isna().all()
    assert op.passport_.mi.notna().any()
    assert not op.stability_.direction_change.any()


def test_prediction_cache_respects_order_and_fit_boundary():
    x, y = example()
    p = _Probe(x, y, 2300, 3600, 1 << 26)
    p.evaluate(["a", "b"])
    assert p.fits == 1
    p.evaluate(["a", "b"], include_blocks=True)
    list(p.shuffled(["a", "b"], ["b"], repeats=1))
    assert p.fits == 1
    p.evaluate(["b", "a"])
    assert p.fits == 2
    assert len(p.y) == 3600


def test_refresh_switches_to_new_source_only_after_recent_refit():
    # Each period has a balanced Cartesian grid. A finite random sample
    # could leave an accidental marginal association after the switch.
    i = np.arange(4000)
    x = pd.DataFrame({"old": (i // 10) % 10, "new": i % 10}) / 10
    y = (np.where(np.arange(len(x)) < 2000, x.old, x.new) > 0.6).astype(int)
    policy = SimpleNamespace(pair=(), supported=(), trends=(), kind="single_signal")
    search = SimpleNamespace(
        values=x, probe=_Probe(x, y, 2000, 4000, 1 << 26), y=y[:2000], shortlist=[]
    )
    for mode in ("auto", "report"):
        proposal, state, _, _, checks, budget = review(
            search, ["old"], dict.fromkeys(x, "input"), policy, "medium", mode, None, None, 1 << 26
        )
        assert state.set_index("feature").status.to_dict() == {"old": "fading", "new": "emerging"}
        first = checks.iloc[0]
        assert state.set_index("feature").at["new", "late_peak"]
        assert first.kind == "refresh" and first.rows == 250 and first.contribution < -0.4
        assert bool(first.accepted) == (mode == "auto")
        assert proposal == (["new"] if mode == "auto" else ["old"])
        assert budget["recent_fits"] == 2


def test_family_refit_preserves_signal_and_skips_weighted_sample():
    rng = np.random.default_rng(290)
    x = pd.DataFrame(rng.normal(size=(4000, 3)), columns=["a", "b", "c"])
    y = (x.a > 0).astype(int).to_numpy()
    policy = SimpleNamespace(pair=(), supported=("a",), trends=(), kind="single_signal")
    for weights in (None, np.ones(len(y))):
        search = SimpleNamespace(
            values=x,
            probe=_Probe(x, y, 2000, 4000, 1 << 26, weights=weights),
            y=y[:2000],
            shortlist=[],
        )
        proposal, _, _, _, checks, budget = review(
            search,
            list(x),
            dict(a="input", b="windows", c="windows"),
            policy,
            "medium",
            "auto",
            None,
            None,
            1 << 26,
        )
        if weights is None:
            assert checks.iloc[0].kind == "family" and checks.iloc[0].removed == ("b", "c")
            assert checks.iloc[0].accepted and proposal == ["a"]
        else:
            assert checks.empty and budget["reason"] == "weighted_sample"
            assert proposal == list(x)
