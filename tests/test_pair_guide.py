"""A small generation budget must be able to reach interactions outside a column prefix."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

import mifsift as ms
from mifsift.auto_policy import _gain
from mifsift.pair_guide import _pair_scores, guide


def _wide(seed=42, n=4200, p=79):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"x{i}" for i in range(p)])
    y = ((x.x52 > 0) ^ (x.x73 > 0)).to_numpy(int)
    return x, y


def test_crossproducts_equal_literal_cell_fit():
    rng = np.random.default_rng(42)
    x = rng.integers(2, size=(2267, 18), dtype=np.int32)
    y = (rng.random(len(x)) < 0.037).astype(np.int32)
    cut = 1201
    prior = np.bincount(y[:cut]) / cut
    joint, extra = _pair_scores(x.astype(np.float32), y, cut)
    for i, a in enumerate(x.T):
        for j, b in enumerate(x.T):
            v = _gain(a * 2 + b, y, cut, prior)
            base = max(0, _gain(a, y, cut, prior), _gain(b, y, cut, prior))
            assert joint[i, j] == pytest.approx(v, abs=1e-10)
            assert extra[i, j] == pytest.approx(v - base, abs=1e-10)


@pytest.mark.parametrize("effort", ["light", "medium", "heavy"])
def test_wide_xor_survives_tiny_budget(effort):
    x, y = _wide()
    guided = ms.FeatureGenerator(effort=effort, top_k=1, budget=4, pair_search="guided")
    got = guided.fit_transform(x, y)
    assert guided.report_.attrs["prioritized_pairs"][0] == ("x52", "x73")
    assert guided.report_.score.max() > 0.80
    assert guided.report_.query("selected").sources.iloc[0] == ("x52", "x73")
    assert guided.pair_report_.attrs["screened"] == 79
    assert guided.report_.attrs["n_evaluated"] == 4
    pd.testing.assert_frame_equal(got, pickle.loads(pickle.dumps(guided)).transform(x))
    ordered = clone(guided).set_params(pair_search="ordered").fit(x, y)
    assert ordered.report_.score.max() < 0.05


def test_auto_wide_outside_original_shortlist_and_audit_invariance():
    x, y = _wide()
    fit = ms.auto_select(x, y, effort="light")
    assert fit.confirmed_features_ == fit.selected_features_
    assert set(fit.required_features_) == {"x52", "x73"}
    assert fit.pair_report_.supported.iloc[0]
    assert set(fit.pair_report_.iloc[0][["left", "right"]]) == {"x52", "x73"}
    z = fit.transform(x[["x52", "x73"]])
    assert z.shape == (len(x), 1)
    y[-190:] = 1 - y[-190:]
    x.iloc[-190:] = 999
    again = ms.auto_select(x, y, effort="light")
    pd.testing.assert_frame_equal(fit.pair_report_, again.pair_report_)


def test_purge_tied_clock_and_late_labels_before_inner_fit():
    x, y = _wide(n=2000)
    t = np.arange(len(y))
    t[990:1000] = 1000
    release = t.copy()
    release[:100] = 1001
    args = dict(effort="light", clock=t, released=release, memory=2**28)
    report, splits = guide(x, list(x), y, **args)
    assert report.attrs["early_rows"] == 890
    y[:100] = 1 - y[:100]
    y[990:1000] = 1 - y[990:1000]
    x.iloc[:100] = 1e9
    x.iloc[990:1000] = 1e9
    newer, switches = guide(x, list(x), y, **args)
    assert switches == splits
    pd.testing.assert_frame_equal(report, newer)


def test_categorical_pair_replays_missing_and_unseen_without_evaluation():
    rng = np.random.default_rng(318)
    x = pd.DataFrame(
        {"first": rng.choice(["m", "z"], 3000), "second": rng.choice(["x", "q"], 3000)}
    )
    y = ((x["first"] == "m") ^ (x["second"] == "q")).astype(int)
    g = ms.FeatureGenerator(top_k=1, pair_search="auto", batch_size=2).fit(x, y)
    assert g.report_.query("selected").operation.item() == "xor"
    assert g.report_.score.max() > 0.99
    future = pd.DataFrame({"first": ["NEW", None, "z", "m"], "second": ["NEW", "q", None, "q"]})
    replay = g.transform(future)
    assert replay.iloc[0, 0] == 0
    pd.testing.assert_frame_equal(replay, pd.concat(g.transform_batches(future)))
    assert g.pair_report_.supported.iloc[0]


def test_novel_explicit_operations_are_frozen_and_explained():
    x = pd.DataFrame(
        dict(
            s=pd.Categorical(["m", "z", "m", None]),
            t=pd.Categorical(["m", "m", "k", "a"]),
            a=[0.0, -2.0, 1.0, np.nan],
            b=[0.0, 3.0, 1.0, 4.0],
        )
    )
    got, report = ms.generate_features(
        x, operations=["same", "relative_gap", "log_ratio", "xor", "both"], return_report=True
    )
    assert report.description.notna().all()
    assert report.formula.notna().all()
    np.testing.assert_allclose(got.iloc[:, 0], [1.0, 0.0, 0.0, np.nan])
    np.testing.assert_allclose(got.iloc[:, 1], [np.nan, 1.0, 0.0, np.nan])
    np.testing.assert_allclose(got.iloc[:, 2], np.log1p(x.a.abs()) - np.log1p(x.b.abs()))
    assert not np.isinf(got.to_numpy()).any()


def test_guide_declines_unsupported_cases_and_handles_budget():
    x, y = _wide(n=1200)
    for target, memory, reason in [
        (y, 1000, "memory_budget"),
        (np.arange(len(y)) % 3, 2**28, "binary_only"),
        (np.zeros(len(y), dtype=int), 2**28, "limited_support"),
    ]:
        result, plan = guide(x, list(x), target, "heavy", memory)
        assert not plan and result.empty and result.attrs["reason"] == reason
    with pytest.raises(ValueError, match="requires a target"):
        ms.generate_features(x, pair_search="guided")
    with pytest.raises(ValueError, match="pair_search"):
        ms.FeatureGenerator(pair_search="sometimes").fit(x, y)


def test_negative_control_no_replicated_pair():
    x, y = _wide(seed=224)
    y = np.random.default_rng(315).permutation(y)
    fit = ms.FeatureGenerator(top_k=2, pair_search="guided", effort="light").fit(x, y)
    assert fit.report_.attrs["prioritized_pairs"] == ()
    assert not fit.pair_report_.supported.any()


@pytest.mark.parametrize("with_eligible", [True, False])
@pytest.mark.parametrize("with_dates", [True, False])
def test_bounded_discovery_indices_match_full_reference(with_eligible, with_dates):
    from mifsift.pair_guide import discovery_halves

    rng = np.random.default_rng(42)
    n = 460037
    t = np.arange(n) // 73
    rel = t + rng.integers(1, n // 73, n)
    rel[::5] = np.iinfo(np.int64).min
    rows = np.flatnonzero(rel >= 0) if with_eligible else np.arange(n)
    mid = len(rows) // 2
    cutoff = t[rows[mid]]
    first = rows[:mid]
    first = first[t[first] < cutoff]
    if with_dates:
        first = first[(rel[first] >= 0) & (rel[first] < cutoff)]
    a, b = discovery_halves(n, 500, t, rel if with_dates else None, rows if with_eligible else None)
    for result, source in [(a, first), (b, rows[mid:])]:
        np.testing.assert_array_equal(
            result, source[np.linspace(0, len(source) - 1, 500, dtype=int)]
        )


def test_discovery_works_on_virtual_billion_rows_without_materializing():
    from mifsift.pair_guide import discovery_halves

    early, late = discovery_halves(1_000_000_000, 256)
    assert len(early) == len(late) == 256
    assert (early[0], early[-1], late[0], late[-1]) == (0, 499999999, 500000000, 999999999)


def test_forced_generation_still_uses_pair_evidence():
    x, y = _wide()
    op = ms.auto_select(x, y, effort="light", generation="always")
    assert op.pair_report_.supported.iloc[0]
    assert set(op.required_features_) == {"x52", "x73"}


@pytest.mark.parametrize("invert", [True, False])
@pytest.mark.parametrize("category", [True, False])
def test_rare_conjunction_search_keeps_fitted_thresholds(invert, category):
    rng = np.random.default_rng(954)
    x = pd.DataFrame(rng.random((8000, 32))).add_prefix("x")
    hit = (x.x28 < 0.1) & (x.x31 > 0.8)
    if category:
        x["x31"] = np.where(x.x31 > 0.8, "rare", "usual")
    y = (hit ^ invert).to_numpy(int)
    op = ms.FeatureGenerator(effort="medium", top_k=1, budget=2, pair_search="guided")
    fit = op.fit_transform(x, y)
    pair = op.pair_report_.iloc[0]
    assert pair.left == "x28" and pair.right == "x31"
    assert pair.split == "tail" and pair.supported
    assert op.pair_report_.attrs["tail_candidates"] >= 2
    assert op.report_.query("selected").operation.item() == "both"
    assert "≤" in op.report_.query("selected").formula.item()
    assert op.report_.score.max() > 0.70
    assert (fit.iloc[:, 0] == hit).mean() > 0.985
    payload = op.export_plan().to_json()
    plan = ms.FeaturePlan(payload)
    future = x.iloc[-30:].copy()
    future.loc[future.index[:3], "x28"] = np.nan
    got = plan.transform(future)
    pd.testing.assert_frame_equal(got, op.transform(future))
    assert (got.iloc[:3, 0] == 0).all()


def test_rare_switches_never_select_a_field_twice_and_use_best_single():
    from mifsift.pair_guide import _best

    rng = np.random.default_rng(51)
    x = rng.integers(2, size=(4140, 7)).astype(np.float32)
    y = (rng.random(len(x)) < 0.04).astype(int)
    joint, extra = _pair_scores(x, y, 2000)
    owners = [0, 1, 2, 3, 2, 1, 0]
    keys = list(zip(owners, range(7)))
    got = list(_best(joint, extra, keys, 4, 12))
    assert len(got) == 6
    groups = [np.flatnonzero(np.asarray(owners) == i) for i in range(4)]
    for i, j, gain in got:
        a, b = owners[i], owners[j]
        assert a < b
        expected = joint[np.ix_(groups[a], groups[b])].max()
        single = max(0, np.diag(joint)[np.r_[groups[a], groups[b]]].max())
        assert gain == pytest.approx(expected - single)
    assert np.all(np.diff([g for _, _, g in got]) <= 0)


def test_auto_tail_screen_requires_opt_in_and_respects_legacy_configuration():
    rng = np.random.default_rng(954)
    x = pd.DataFrame(rng.random((8000, 32))).add_prefix("x")
    y = ((x.x28 < 0.1) & (x.x31 > 0.8)).to_numpy(int)
    legacy = ms.AutoSelector(effort="light")
    del legacy.pair_search
    classic = clone(legacy).fit(x, y)
    assert classic.pair_report_.empty
    guard = ms.auto_select(x, y, effort="light", pair_search="guided")
    assert guard.pair_report_.attrs["tail_candidates"] >= 2
    assert guard.pair_report_.split.iloc[0] == "tail"
    default = ms.auto_select(x, y, effort="light")
    assert default.pair_report_.attrs["tail_candidates"] == 0
    with pytest.raises(ValueError, match="pair_search"):
        ms.auto_select(x, y, pair_search="unknown")
