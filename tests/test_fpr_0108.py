"""Frozen operating decisions, finite calibration support and future drift."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom, binomtest

import mifsift as ms


def calibration(scores, limit=0.001, confidence=0.95, **kw):
    return ms.calibrate_cutoff(
        scores, limit, confidence_level=confidence, return_report=True, **kw
    ).iloc[0]


def test_fpr_minimum_support_failure_is_visible():
    s = np.linspace(0, 1, 2995)
    bad = calibration(s[:-1])
    assert bad.status == "insufficient" and bad.minimum_negatives == 2995
    assert np.isnan(bad.threshold) and np.isnan(bad.calibration_fpr)
    with pytest.raises(ValueError, match="2995"):
        ms.calibrate_cutoff(s[:-1], 0.001, confidence_level=0.95)
    good = calibration(s)
    assert good.status == "ok" and good.allowed_fp == good.fp == 0
    assert good.threshold > s.max() and good.violation_bound == pytest.approx(0.999**2995)
    assert calibration([], 0.01).status == "insufficient"
    assert np.isinf(calibration(s, 0).minimum_negatives)
    with pytest.raises(ValueError, match="zero"):
        ms.calibrate_cutoff(s, 0, confidence_level=0.95)
    endpoint = calibration(s, 1)
    assert endpoint.threshold == -np.inf and endpoint.violation_bound == 0
    assert endpoint.fp == endpoint.negatives
    assert ms.calibrate_cutoff(s, 0) > 1


def test_fpr_exact_cdf_boundary_included():
    # log(2**-29)/log(.5) rounds up on some platforms.
    report = calibration(np.arange(29), 0.5, 1 - 2.0**-29)
    assert report.allowed_fp == 0 and report.minimum_negatives == 29
    assert report.violation_bound == 2.0**-29
    assert calibration(np.arange(2), 0.5, 0.75).allowed_fp == 0


def test_fpr_empirical_legacy_and_confidence_counts():
    rng = np.random.default_rng(108)
    for n in (1, 37, 100, 10000):
        s = rng.integers(-20, 21, n).astype(float)
        for limit in (0, 0.001, 0.1, 0.29, 0.8, 1):
            k = np.searchsorted(np.arange(n + 1) / n, limit, side="right") - 1
            old = -np.inf if k == n else np.nextafter(np.sort(s)[-1 - k], np.inf)
            assert ms.calibrate_cutoff(s, limit) == old
            for confidence in (0.25, 0.95):
                report = calibration(s, limit, confidence)
                if report.status == "insufficient":
                    assert n < report.minimum_negatives
                    continue
                count = int(report.allowed_fp)
                assert report.fp <= count <= k
                assert report.threshold >= old
                assert report.calibration_fpr == (s >= report.threshold).mean()
                if limit < 1:
                    assert binom.cdf(count, n, limit) <= 1 - confidence + 1e-14
                    assert count == k or binom.cdf(count + 1, n, limit) > 1 - confidence


def test_fpr_duplicates_keep_design_rank():
    s = np.ones(10000, dtype=np.float32)
    result = calibration(s)
    assert result.allowed_fp == 4 and result.fp == 0
    assert result.violation_bound == pytest.approx(binom.cdf(4, len(s), 0.001))
    assert ms.audit_cutoff(np.zeros(len(s)), s, result.threshold).fp.item() == 0
    assert calibration([np.finfo(float).max], 0.99).threshold == np.inf


def test_fpr_maturity_and_alignment():
    past = "2020-01-01T04:00+05:00"
    now = "2020-01-01T00:00Z"
    dates = [past] * 2995 + [now, None]
    s = pd.Series(np.r_[np.zeros(2995), 100, 100])
    a = calibration(s, available_at=dates, cutoff=now)
    assert a.excluded == 2 and a.negatives == 2995 and 0 < a.threshold < 1
    assert calibration([1], available_at=[None], cutoff=now).negatives == 0
    with pytest.raises(ValueError, match="timezones"):
        calibration(s, available_at=dates, cutoff="2020-01-01")
    with pytest.raises(ValueError, match="Misaligned"):
        calibration(s, available_at=pd.Series(dates)[::-1], cutoff=now)
    with pytest.raises(ValueError, match="Misaligned"):
        ms.audit_cutoff(s * 0, s, 0, blocks=s[::-1])
    with pytest.raises(ValueError, match="availability"):
        ms.audit_cutoff([1], [0.2], 0.1, available_at=dates[:1])


def test_fpr_blocks_preserve_unobserved_and_one_class_periods():
    y = pd.Series([0, 1, 1, None, None, 0], dtype="Int64")
    d = pd.Timestamp("2022-01-01")
    later = d + pd.Timedelta(days=1)
    t = ms.audit_cutoff(
        y,
        [1.0] * 6,
        0.5,
        available_at=[d, d, d, later, None, d],
        cutoff=later,
        blocks=["b", "b", "a", "a", "d", "c"],
        limit=0.05,
        independent=True,
    )
    assert t.block.tolist() == ["b", "a", "d", "c"]
    assert t.rows.tolist() == [2, 2, 1, 1]
    assert t.excluded.tolist() == [0, 1, 1, 0]
    assert t.negatives.tolist() == [1, 0, 0, 1]
    assert t.positives.tolist() == [1, 1, 0, 0]
    assert t.fpr.isna().tolist() == [False, True, True, False]
    assert t.recall.isna().tolist() == [False, False, True, True]
    assert t.over_limit.isna().equals(t.fpr.isna())
    assert t.alarm.isna().equals(t.fpr.isna())
    assert t.p_adjusted[0] == pytest.approx(0.2)
    assert t.over_limit[0] and not t.alarm[0]
    t = ms.audit_cutoff([0, 1], [1.0, 0.0], 0.5, limit=0.01)
    assert t.over_limit[0] and pd.isna(t.alarm[0]) and pd.isna(t.p_value[0])
    assert pd.isna(t.fpr_low[0])


def test_fpr_temporal_drift_with_paired_recall():
    threshold = ms.calibrate_cutoff(np.linspace(0, 1, 10000), 0.01, confidence_level=0.95)
    y = np.tile(np.r_[np.zeros(1000), np.ones(100)], 3)
    p = np.concatenate([np.r_[np.linspace(0, 1, 1000) + d, np.ones(100)] for d in (0, 0.12, 0)])
    blocks = np.repeat([0, 1, 2], 1100)
    a = ms.audit_cutoff(
        y,
        p,
        threshold,
        reference_score=p,
        reference_threshold=1.1,
        blocks=blocks,
        limit=0.01,
        independent=True,
    )
    assert a.alarm.tolist() == [False, True, False]
    assert a.threshold.nunique() == 1
    assert a.fpr_low[1] > 0.01 and a.gain_low[1] > 0 and a.paired_gain[1] == 1
    for i in range(3):
        part = blocks == i
        comp = ms.audit_cutoff(
            y[part],
            p[part],
            threshold,
            reference_score=p[part],
            reference_threshold=1.1,
            independent=True,
        )
        pd.testing.assert_frame_equal(a.loc[[i], comp.columns].reset_index(drop=True), comp)
        exact = binomtest(int(a.fp[i]), int(a.negatives[i]), 0.01, alternative="greater")
        assert a.p_value[i] == pytest.approx(exact.pvalue)
        assert a.p_adjusted[i] == pytest.approx(min(1.0, 3 * exact.pvalue))


@pytest.mark.parametrize("bad", [np.nan, -0.1, 1.1, "95%", False, np.array([0.95])])
def test_fpr_reject_invalid_settings(bad):
    with pytest.raises(ValueError):
        ms.calibrate_cutoff([0], 0.1, confidence_level=bad)
    with pytest.raises(ValueError):
        ms.audit_cutoff([0], [0], 0.1, limit=bad)
    with pytest.raises(ValueError):
        ms.audit_cutoff([0], [0], 0.1, confidence_level=bad)


def test_fpr_edge_validation():
    with pytest.raises(ValueError):
        ms.calibrate_cutoff([0], 0.1, return_report="false")
    for confidence in [0, 1]:
        with pytest.raises(ValueError):
            ms.calibrate_cutoff([0], 0.1, confidence_level=confidence)
    for blocks in [[1, 2], [None], [[1]]]:
        with pytest.raises(ValueError):
            ms.audit_cutoff([0], [1], 0.1, blocks=blocks)
    with pytest.raises(ValueError):
        ms.audit_cutoff([0], [1], np.nan, blocks=[0])
