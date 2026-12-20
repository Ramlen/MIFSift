"""Object column roles are learned once, on the actual discovery rows."""

import numpy as np
import pandas as pd
import pytest

from mifsift import Config, quick_select, recommend, select


def sample():
    rng = np.random.default_rng(42)
    x = rng.normal(size=1200)
    y = (x + rng.normal(size=len(x)) > 0).astype(int)
    return pd.DataFrame(dict(x=x.astype(object), noise=rng.normal(size=len(x)), y=y))


def run(df, route, **kwargs):
    opts = dict(device="cpu", top_k=1, on_failure="reject")
    if route == "quick":
        return quick_select(df, "y", return_report=True, **opts, **kwargs)
    return recommend(
        df,
        "y",
        strategy=route,
        method=["mi", "anova"],
        final_model="boost",
        config=Config(iterations=6),
        **opts,
        **kwargs,
    )


@pytest.mark.parametrize("route", ["quick", "search", "tournament"])
def test_audit_string_cannot_turn_numeric_input_into_a_category(route):
    df = sample()
    before = run(df, route)
    df.loc[1199, "x"] = "unexpected"
    with pytest.warns(UserWarning, match="numeric on discovery") as notices:
        after = run(df, route)
    assert len(notices) == 1
    assert before.selected_features == after.selected_features == ["x"]
    assert after.report.loc[after.report.feature == "x", "kind"].eq("numeric").all()
    for field in ("report", "ranking", "overview", "search"):
        pd.testing.assert_frame_equal(getattr(before, field), getattr(after, field))
    df.loc[1199, "x"] = np.nan
    pd.testing.assert_frame_equal(run(df, route).audit, after.audit)


@pytest.mark.parametrize("route", ["quick", "search", "tournament"])
def test_explicit_categorical_has_priority_over_numeric_values(route):
    df = sample()
    df["x"] = (df.x > 0).astype(int).astype(object)
    df.loc[1199, "x"] = "new_level"
    result = run(df, route, categorical=["x"])
    assert result.report.loc[result.report.feature == "x", "kind"].eq("categorical").all()
    assert result.selected_features == ["x"]
    assert df.loc[1199, "x"] == "new_level"


def test_tournament_retains_discovery_type_when_refitting_on_tuning_periods():
    df = sample()
    df.loc[740, "x"] = "invalid"
    with pytest.warns(UserWarning, match="numeric on discovery") as notices:
        result = run(df, "tournament")
    assert len(notices) == 1
    assert result.report.loc[result.report.feature == "x", "kind"].eq("numeric").all()
    assert result.selected_features == ["x"]
    # Plain select has no held-out rows. Its ordinary inference must be unchanged.
    full = select(df, "y", features=["x"], device="cpu")
    assert full.kind.item() == "categorical"


@pytest.mark.parametrize("route", ["quick", "search", "tournament"])
def test_unused_rows_are_ignored_and_conditional_roles_are_locked(route):
    df = sample()
    df["noise"] = df.noise.astype(object)
    split = (np.arange(100, 700), np.arange(750, 950), np.arange(1000, 1200))
    options = dict(split=split, conditional=["noise"])
    df.loc[0, "x"] = "irrelevant"
    clean = run(df, route, **options)
    df.loc[1199, "noise"] = "invalid"
    with pytest.warns(UserWarning, match="Column 'noise' was numeric on discovery"):
        altered = run(df, route, **options)
    assert altered.report.kind.eq("numeric").all()
    for field in ("report", "ranking", "overview", "search"):
        pd.testing.assert_frame_equal(getattr(clean, field), getattr(altered, field))


def test_quick_learns_roles_only_after_subsampling():
    df = sample()
    ref = run(df, "quick", max_rows=600)
    skipped = np.setdiff1d(np.arange(720), ref._screen)
    df.loc[skipped, "x"] = "not sampled"
    result = run(df, "quick", max_rows=600)
    for field in ("report", "ranking", "overview", "search", "audit"):
        pd.testing.assert_frame_equal(getattr(ref, field), getattr(result, field))
