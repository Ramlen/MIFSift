"""Chronological calibration, delayed feedback and frozen-decision replay."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import mifsift as ms


def hours(values):
    return pd.to_datetime(values, unit="h")


def test_update_uses_only_strictly_prior_mature_negatives():
    at = hours([0, 1, 2, 3, 3, 4, 5, 6])
    label = hours([0, 4, 3, 3, 5, None, 6, 6])
    y = pd.Series([0, 0, 0, 1, 0, None, 1, 0], dtype="Int64")
    score = np.array([10, 70, 30, 21, 100, 54, 100, 200])
    args = dict(time=at, available_at=label, cutoffs=hours([3, 5, 6]), confidence_level=None)
    plan = ms.adaptive_cutoff(y, score, 0, **args)
    assert "recall" not in plan
    assert plan.calibration_negatives.tolist() == [1, 3, 4]
    np.testing.assert_array_equal(plan.threshold, np.nextafter([10.0, 70.0, 100.0], np.inf))
    audit = ms.adaptive_cutoff(y, score, 0, audit_at=hours([7])[0], **args)
    pd.testing.assert_frame_equal(plan, audit[plan.columns])
    assert audit.rows.tolist() == [3, 1, 1]
    assert audit.excluded.tolist() == [1, 0, 0]
    assert audit.tp.tolist() == [1, 1, 0]
    assert audit.fp.tolist() == [1, 0, 1]
    assert np.isnan(audit.fpr[1]) and pd.isna(audit.over_limit[1])
    assert np.isnan(audit.recall[2])
    # The label released at hour five cannot affect that same cutoff.
    y.iloc[4:] = 1
    score[4:] = -100
    changed = ms.adaptive_cutoff(y, score, 0, **args)
    pd.testing.assert_frame_equal(plan.iloc[:2], changed.iloc[:2])
    assert changed.threshold.iloc[-1] != plan.threshold.iloc[-1]


@pytest.mark.parametrize("window", [1, 9, 500, None, "8h", pd.Timedelta(hours=48)])
def test_random_delay_and_ties_match_recalibration_from_scratch(window):
    rng = np.random.default_rng(109102)
    n = 520
    at = hours(rng.integers(0, 120, n))
    release = at + pd.to_timedelta(rng.integers(0, 40, n), unit="h")
    release = release.where(rng.random(n) > 0.1)
    y = rng.integers(0, 2, n)
    scores = rng.integers(0, 8, n)
    cuts = hours(np.arange(0, 160, 10))
    audit_at = hours([165])[0]
    r = ms.adaptive_cutoff(
        y,
        scores,
        0.21,
        time=at,
        available_at=release,
        cutoffs=cuts,
        window=window,
        audit_at=audit_at,
    )
    for i, t in enumerate(cuts):
        current = r.iloc[i]
        eligible = (at < t) & (release < t) & (y == 0)
        if isinstance(window, int) and eligible.sum() >= window:
            eligible &= at >= at[eligible].sort_values()[-window]
        elif isinstance(window, (str, pd.Timedelta)):
            eligible &= at >= t - pd.Timedelta(window)
        assert current.calibration_negatives == eligible.sum()
        expected = ms.calibrate_cutoff(
            scores[eligible], 0.21, confidence_level=0.95, return_report=True
        ).iloc[0]
        assert current.status == expected.status
        end = cuts[i + 1] if i + 1 < len(cuts) else audit_at
        future = (at >= t) & (at < end)
        assert current.rows == future.sum()
        if current.status == "insufficient":
            assert np.isnan(current.threshold) and np.isnan(current.fp)
            continue
        assert current.threshold == expected.threshold
        assert current.allowed_fp == expected.allowed_fp
        if future.any():
            frozen = ms.audit_cutoff(
                y[future],
                scores[future],
                expected.threshold,
                available_at=release[future],
                cutoff=audit_at,
            ).iloc[0]
            assert current.tp == frozen.tp and current.fp == frozen.fp
            assert current.excluded == frozen.excluded


def test_shortfall_and_expiry_do_not_silently_change_policy():
    args = dict(
        time=hours([1, 1, 2, 6]),
        available_at=hours([1, 1, 2, 7]),
        cutoffs=hours([1, 2, 6]),
        audit_at=hours([7])[0],
        window="1h",
        confidence_level=None,
        min_negatives=2,
    )

    def run(**kw):
        return ms.adaptive_cutoff([0, 0, 1, None], [1, 2, 3, 4], 0.1, **args, **kw)

    result = run()
    assert result.status.tolist() == ["insufficient", "ok", "insufficient"]
    assert pd.isna(result.fp[0]) and pd.isna(result.recall[0])
    assert result.negatives[0] == 2 and result.excluded[2] == 1
    carried = run(on_insufficient="hold", initial_threshold=2.0)
    assert carried.status.tolist() == ["held", "ok", "held"]
    assert carried.fp[0] == 1 and carried.tp[1] == 1
    assert carried.threshold[1] == carried.threshold[2]
    assert pd.isna(carried.updated_at[0]) and carried.updated_at[2] == args["cutoffs"][1]
    assert np.isnan(carried.allowed_fp[2])
    assert run(on_insufficient="hold").status[0] == "insufficient"


def test_minimum_and_count_tie_expansion():
    y = np.zeros(3000, int)
    clock = hours(np.repeat([0, 1], [2995, 5]))
    r = ms.adaptive_cutoff(
        y,
        np.arange(len(y)),
        0.001,
        time=clock,
        available_at=clock,
        cutoffs=hours([0, 1, 2]),
        window=6,
    )
    assert r.minimum_negatives.tolist() == [2995] * 3
    assert r.calibration_negatives.tolist() == [0, 2995, 3000]
    assert r.status.tolist() == ["insufficient", "ok", "ok"]
    assert r.threshold[1] == np.nextafter(2994.0, np.inf)


def test_empty_history_and_live_replay_in_different_zones():
    cutoff = pd.Timestamp("2026-01-01T04:00+02:00")
    out = ms.adaptive_cutoff([], [], 0.01, time=[], available_at=[], cutoffs=[cutoff])
    assert out.status[0] == "insufficient"
    at = pd.date_range("2026-01-01", periods=10, freq="h", tz="UTC")
    y = np.zeros(10)
    r = ms.adaptive_cutoff(
        y,
        y,
        0.99,
        time=at,
        available_at=at.tz_convert("Europe/Paris"),
        cutoffs=[cutoff],
        audit_at=at[6],
    )
    assert r.calibration_negatives[0] == 2 and r.negatives[0] == 4
    assert r.cutoff[0] == cutoff and not r.over_limit[0]


@pytest.mark.parametrize(
    "bad",
    [
        {"window": -1},
        {"window": False},
        {"window": "NaT"},
        {"window": "0h"},
        {"cutoffs": []},
        {"cutoffs": hours([1, 1])},
        {"cutoffs": hours([3, 1])},
        {"cutoffs": hours([1]).tz_localize("UTC")},
        {"available_at": hours([1])},
        {"min_negatives": True},
        {"on_insufficient": "fallback"},
        {"initial_threshold": 0.2},
        {"audit_at": hours([2])[0]},
        {"available_at": pd.Series(hours([1, 1]), index=[5, 6])},
        {"confidence_level": 1.0},
        {"on_insufficient": "hold", "initial_threshold": np.nan},
    ],
)
def test_invalid_arguments(bad):
    defaults = dict(time=hours([0, 1]), available_at=hours([1, 2]), cutoffs=hours([2]))
    with pytest.raises(ValueError):
        ms.adaptive_cutoff(pd.Series([0, 1]), [1, 2], 0.1, **(defaults | bad))


def test_recorded_drift_and_matched_frozen_start():
    folder = Path(__file__).parents[1] / "benchmarks"
    data = json.loads((folder / "fpr_0109.json").read_text())
    old = json.loads((folder / "fpr_0108.json").read_text())
    assert data["sha256"] == old["sha256"] and data["model"] == old["model"]
    for case in ("bike", "electricity", "creditcard"):
        item = data[case]
        assert item["rolling"]["blocks"][0]["threshold"] == old[case]["guarded"]["threshold"]
        assert item["window"] == old[case]["guarded"]["negatives"]
        for field in ("fp", "tp"):
            assert item["guarded"]["total"][field] == old[case]["future"][field]
            assert item["empirical"]["total"][field] == old[case]["future"]["reference_" + field]
        for rule in ("guarded", "empirical", "rolling", "default_window"):
            result = item[rule]
            total = result["total"]
            assert total["fpr"] == sum(b["fp"] for b in result["blocks"]) / total["negatives"]
            assert total["recall"] == sum(b["tp"] for b in result["blocks"]) / total["positives"]
    series = data["simulation"]["periods"]
    assert series[0]["fpr"]["delta"] == 0
    assert series[5]["recall"]["delta"] < series[-1]["recall"]["delta"]
    assert series[5]["fpr"]["rolling"] < series[5]["fpr"]["fixed"]
