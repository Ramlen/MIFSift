"""Regression coverage for the two-argument shortlist, time order and safety checks."""

import numpy as np
import pandas as pd
import pytest

from mifsift import Config, Recommendation, quick_select, select, visualize
from mifsift.data import Data


def demo(n=3000):
    rng = np.random.default_rng(501)
    y = rng.binomial(1, 0.10, n)
    x = y + rng.normal(0, 0.15, n)
    return pd.DataFrame(
        dict(x=x, duplicate=x.copy(), constant=0, proxy=np.where(y, "b", "a"), event=y)
    )


def test_two_argument_call_and_issue_explanations():
    df = demo()
    original = df.copy()
    assert quick_select(df, "event") == ["x"]
    result = quick_select(df, "event", return_report=True, device="cpu")
    assert isinstance(result, Recommendation)
    assert result.features_to_add == result.selected_features == ["x"]
    assert result.audit.iloc[0].n_used == len(df)
    ranked = result.ranking.set_index("feature")
    assert ranked.loc["proxy", "decision"] == "target_proxy"
    assert ranked.loc["duplicate", "duplicate_of"] == "x"
    assert result.report.loc[result.report.feature == "proxy", "reason"].eq("target_proxy").all()
    assert result.audit.iloc[0].gain > 0
    pd.testing.assert_frame_equal(df, original)


def test_all_numeric_time_order_and_control_never_changes_search():
    df = demo()[["x", "event"]]
    options = dict(device="cpu", return_report=True, max_rows=1200, on_failure="reject")
    a = quick_select(df, "event", **options)
    df.loc[2400:, "x"] = 1 - df.loc[2400:, "x"]
    b = quick_select(df, "event", **options)
    pd.testing.assert_frame_equal(a.search, b.search)
    pd.testing.assert_frame_equal(a.ranking, b.ranking)
    assert a.selected_features == b.selected_features == ["x"]
    assert a.features_to_add == ["x"] and b.features_to_add == []
    assert b.audit.quick_rejected.item() and b.audit.status.item() == "no_gain"
    assert a.audit.n_used.item() == 1200
    assert a.audit.n_input.item() == 3000
    assert (np.diff(a._screen) > 0).all() and a._screen.max() < 1800
    view = visualize(a, df, "event")
    assert view.profiles["x"].n == 720
    assert quick_select(df, "event", max_rows=1200, device="cpu", on_failure="reject") == []


def test_explicit_splits_and_categories_are_training_only():
    df = demo()
    df["merchant"] = np.arange(len(df)) % 100
    df["code"] = np.where(df.x > 0.55, "high", "low")
    # Keep both levels common, but ensure the category is not a copy of the label.
    df.loc[::13, "code"] = None
    df["group"] = np.arange(len(df)) // 10
    parts = np.arange(1500), np.arange(1600, 2100), np.arange(2300, 3000)
    options = dict(
        split=parts,
        groups="group",
        categorical=["merchant"],
        device="cpu",
        return_report=True,
        max_rows=None,
    )
    r = quick_select(df, "event", **options)
    assert "group" not in set(r.ranking.feature)
    assert r.audit.n_used.item() == 2700
    assert np.array_equal(r._screen, parts[0])
    assert visualize(r, df, "event").profiles["merchant"].kind == "categorical"
    with pytest.raises(ValueError, match="chronological"):
        quick_select(df, "event", split=parts[::-1])
    with pytest.raises(ValueError, match="Groups"):
        quick_select(df, "event", groups=np.arange(len(df)) % 10, device="cpu")


def test_numpy_inputs_external_baseline_and_inference(capsys):
    df = demo()
    rng = np.random.default_rng(13)
    data = np.column_stack((df.x, rng.normal(size=len(df)), df.constant))
    r = quick_select(
        data,
        1 - df.event.to_numpy(),
        conditional=[1],
        positive_label=0,
        baseline=np.full(len(df), 0.1),
        baseline_kind="probability",
        chronological=False,
        device="cpu",
        top_k=1,
        return_report=True,
        p_value=True,
        filter_by_q=True,
        n_bootstrap=49,
    )
    assert "p-value" in capsys.readouterr().out
    assert r.features_to_add == [0] and r.audit.gain_vs_frozen.item() > 0
    assert {"p_value", "q_value", "ci_low", "ci_high"} <= set(r.report)
    assert np.isfinite(r.audit.ci_low.item())
    assert not r.audit.chronological.item()


def test_no_information_and_name_validation():
    df = demo()
    assert quick_select(df, "event", ["constant", "proxy"], device="cpu") == []
    with pytest.raises(ValueError, match="distinct"):
        quick_select(df, "event", baseline="event")
    with pytest.raises(ValueError, match="Unknown target"):
        quick_select(df, "bad_target")
    with pytest.raises(ValueError, match="binary"):
        quick_select(df, np.arange(len(df)) % 3)
    with pytest.raises(ValueError, match="both classes"):
        quick_select(df, np.r_[np.zeros(2700), np.ones(300)])


@pytest.mark.parametrize(
    "opts",
    [
        {"top_k": 0},
        {"top_k": True},
        {"return_report": 1},
        {"chronological": "yes"},
        {"max_rows": 6},
        {"max_rows": 123.5},
        {"filter_by_q": True},
    ],
)
def test_bad_options(opts):
    with pytest.raises(ValueError):
        quick_select(demo(), "event", device="cpu", **opts)


def test_rare_observed_values_do_not_merge_after_subsample():
    x = np.full(1200, np.nan)
    x[-4:] = [-np.inf, np.inf, 1, 2]
    frame = pd.DataFrame({"x": x})
    data = Data(
        frame,
        np.arange(len(x)) % 2,
        None,
        None,
        None,
        None,
        2,
        None,
        None,
        "logit",
        "cpu",
        42,
        Config(bin_sample=8),
    )
    assert data.cut(x)[-4:].tolist() == [0, 0, 1, 2]
    assert data.cut(x, fit=np.arange(len(x) - 1))[-4:].tolist() == [0, 0, 1, 1]
    result = select(frame, np.arange(len(x)) % 2, device="cpu", config=Config(bin_sample=8))
    assert np.isfinite(result.score.item())


def test_conditional_risk_uses_the_future_part_of_discovery():
    df = demo()
    rng = np.random.default_rng(17)
    df["z"] = rng.normal(size=len(df))
    df["w"] = rng.normal(size=len(df))
    r = quick_select(df, "event", ["x"], ["z", "w"], return_report=True, device="cpu")
    mi = r.report.loc[r.report.method == "mi"].iloc[0]
    assert mi.conditioning == "holdout_risk_bins" and mi.n_scored == 600
    assert r.features_to_add == ["x"]


def test_block_ap_matches_sklearn_with_ties_and_rejects_empty_class():
    from sklearn.metrics import average_precision_score

    from mifsift.validation import _ap_without_blocks

    rng = np.random.default_rng(42)
    y = rng.binomial(1, 0.1, 500)
    scores = rng.integers(0, 20, len(y)).astype(float)
    blocks = np.array_split(np.arange(len(y)), 9)
    expected = [average_precision_score(np.delete(y, b), np.delete(scores, b)) for b in blocks]
    np.testing.assert_allclose(_ap_without_blocks(y, scores, blocks), expected)
    assert _ap_without_blocks(y, scores, [np.flatnonzero(y)]) is None


def test_few_events_and_concentrated_gain_cannot_be_rubber_stamped():
    df = demo()
    df.loc[2400:, "event"] = 0
    df.loc[2400:, "x"] = 0.0
    df.loc[2400, ["x", "event"]] = 1
    r = quick_select(df, "event", ["x"], return_report=True, device="cpu", on_failure="reject")
    assert r.audit.quick_reason.item() == "insufficient_blocks"
    assert r.selected_features == ["x"] and r.features_to_add == []


def test_high_cardinality_and_named_group_column():
    rng = np.random.default_rng(45)
    vendor = rng.integers(0, 80, 8000)
    y = rng.binomial(1, np.where(vendor % 4, 0.01, 0.88))
    df = pd.DataFrame(dict(shop=vendor, client=np.arange(len(y)) // 4, event=y))
    r = quick_select(
        df, "event", categorical=["shop"], groups="client", return_report=True, device="cpu"
    )
    assert set(r.ranking.feature) == {"shop"}
    assert r.features_to_add == ["shop"] and r.audit.encoders.item() == {"shop": "ordered"}


def test_quick_rejects_inadequate_gain_over_a_frozen_predictor():
    from types import SimpleNamespace

    from mifsift.validation import _quick_check

    row = dict(status="improved", gain=0.1, gain_vs_frozen=-0.01)
    _quick_check(row, SimpleNamespace(), None, None, None)
    assert row["quick_rejected"] and row["quick_reason"] == "no_gain_vs_frozen"
