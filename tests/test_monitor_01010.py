"""Drift review must use only evidence available at each period's right edge."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mifsift.monitor import diagnose_drift
from mifsift.operating import audit_cutoff, low_fpr


def hours(t):
    return pd.to_datetime(t, unit="h", utc=True)


def sample(**changes):
    # Three elevated blocks, followed by two blocks of tied scores.
    time = hours(np.repeat(np.arange(7), 2))
    args = dict(
        y=np.tile([0, 1], 7),
        score=[0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 2, 2, 2],
        threshold=0.5,
        time=time,
        available_at=time,
        cutoffs=hours(range(1, 7)),
        audit_at=hours([7])[0],
        max_fpr=0,
        min_recall=1,
        min_audit_negatives=1,
        min_positives=1,
        window="1h",
        confidence_level=None,
    )
    return args | changes


def test_common_shift_then_rank_loss():
    f = diagnose_drift(**sample())
    assert f.action.tolist() == [
        "keep",
        "watch",
        "review_threshold",
        "recalibrate",
        "watch",
        "review_model",
    ]
    assert f.streak.tolist() == [1, 1, 2, 3, 1, 2]
    assert f.adaptive_successes.tolist() == [0, 0, 1, 2, 0, 0]
    assert f.best_recall.tolist() == [1, 1, 1, 1, 0, 0]
    assert f.adaptive_recall.tolist() == [1, 1, 1, 1, 0, 0]
    assert f.adaptive_fpr.tolist() == [0, 1, 0, 0, 0, 0]
    assert f.fixed_fpr.tolist() == [0, 1, 1, 1, 1, 1]
    assert f.decision_at.tolist() == list(hours(range(2, 8)))


def test_late_labels_never_revise_the_past_but_inform_future_calibration():
    # The label with score 50 arrives exactly at t=3. It cannot change
    # either the action at t=3 or the threshold applied starting at t=3.
    at = hours([0, 1, 1, 2, 2, 2, 2, 3, 3, 4, 4, 5])
    seen = hours([0, 1, 1, 2, 2, 3, None, 3, 3, 4, 5, 5])
    y = pd.Series([0, 0, 1, 0, 1, 0, None, 0, 1, 0, None, None], dtype="Int64")
    opts = sample(
        y=y,
        score=[0, 1, 2, 1, 2, 50, 50, 1, 2, 1, 2, 3],
        time=at,
        available_at=seen,
        cutoffs=hours([1, 2, 3, 4]),
        audit_at=hours([5])[0],
        window=None,
    )
    f = diagnose_drift(**opts)
    assert f.excluded.tolist() == [0, 2, 0, 1]
    assert f.action.tolist() == ["watch", "insufficient", "watch", "insufficient"]
    assert f.streak.tolist() == [1, 0, 1, 0]
    assert np.isnan(f.best_recall.iloc[-1])
    y.iloc[5] = 1
    updated = diagnose_drift(**opts)
    pd.testing.assert_frame_equal(updated.iloc[:3], f.iloc[:3])
    assert f.adaptive_threshold.iloc[-1] > 50 > updated.adaptive_threshold.iloc[-1]


def test_unsorted_with_delays_matches_independent_prefix_replay():
    rng = np.random.default_rng(101010)
    n = 900
    at = hours(rng.integers(0, 80, n))
    seen = at + pd.to_timedelta(rng.integers(0, 10, n), unit="h")
    seen = seen.where(rng.random(n) > 0.1)
    y = rng.integers(0, 2, n)
    scores = rng.integers(0, 5, n)
    cuts = hours(range(10, 90, 10))
    opts = sample(
        y=y,
        score=scores,
        time=at.tz_convert("Europe/London"),
        available_at=seen,
        threshold=3,
        cutoffs=cuts[:-1],
        audit_at=cuts[-1],
        max_fpr=0.2,
        min_recall=0.5,
        window=50,
        min_coverage=0.3,
    )
    f = diagnose_drift(**opts)
    for i, row in f.iterrows():
        block = (at >= row.cutoff) & (at < row.decision_at) & (seen < row.decision_at)
        assert row.rows - row.excluded == block.sum()
        expected = low_fpr(y[block], scores[block], grid=[0.2]).tpr.iloc[0]
        assert row.best_recall == expected
        for field in ("fixed", "adaptive"):
            measured = audit_cutoff(y[block], scores[block], row[field + "_threshold"]).iloc[0]
            assert measured.fpr == row[field + "_fpr"]
            assert measured.recall == row[field + "_recall"]
        past = at < row.decision_at
        visible = np.where(seen < row.decision_at, y, np.nan)
        prefix = diagnose_drift(
            **(
                opts
                | dict(
                    y=visible[past],
                    score=scores[past],
                    time=at[past],
                    available_at=seen[past],
                    cutoffs=cuts[: i + 1],
                    audit_at=row.decision_at,
                )
            )
        )
        pd.testing.assert_frame_equal(f.iloc[: i + 1], prefix)


def test_empty_period_and_missing_rolling_threshold():
    f = diagnose_drift(
        **sample(min_negatives=50, cutoffs=hours(range(1, 9)), audit_at=hours([9])[0])
    )
    assert f.calibration_status.eq("insufficient").all()
    assert f.adaptive_fpr.isna().all()
    assert f.action.tolist() == [
        "keep",
        "watch",
        "review_threshold",
        "review_threshold",
        "watch",
        "review_model",
        "insufficient",
        "insufficient",
    ]
    assert f.coverage.iloc[-2:].isna().all()
    assert f.rows.iloc[-1] == 0
    assert diagnose_drift(**sample(min_positives=2)).action.eq("insufficient").all()


@pytest.mark.parametrize(
    "change",
    [
        dict(min_recall=np.nan),
        dict(max_fpr=-1),
        dict(threshold=True),
        dict(threshold=None),
        dict(threshold=np.nan),
        dict(patience=0),
        dict(min_audit_negatives=False),
        dict(min_coverage=1.1),
        dict(min_positives=2.5),
        dict(audit_at=hours([6])[0]),
        dict(audit_at="2026-01-02"),
        dict(audit_at=None),
        dict(cutoffs=hours([2, 1])),
        dict(y=[0, 1] * 6 + [0, 2]),
        dict(available_at=hours([0])),
    ],
)
def test_invalid_options_and_final_labels(change):
    with pytest.raises(ValueError):
        diagnose_drift(**sample(**change))


def test_benchmark_reuses_actual_0109_thresholds():
    base = Path(__file__).parent.parent / "benchmarks"
    result = json.loads((base / "monitor_01010.json").read_text())
    earlier = json.loads((base / "fpr_0109.json").read_text())
    for key in ("creditcard", "bike", "electricity"):
        saved = pd.DataFrame(result[key]["blocks"])
        prior = pd.DataFrame(earlier[key]["rolling"]["blocks"])
        np.testing.assert_array_equal(saved.adaptive_threshold, prior.threshold)
        assert saved.fixed_threshold.eq(prior.threshold.iloc[0]).all()
        assert saved.excluded.sum() == result[key]["released_late"] > 0
        assert (saved.positives + saved.negatives + saved.excluded == saved.rows).all()
        for rule in ("fixed", "adaptive"):
            valid = saved[rule + "_fpr"] <= saved.max_fpr
            assert (saved[rule + "_recall"][valid] <= saved.best_recall[valid]).all()
