"""Acceptance tests for the one-sided paired Brier certificate."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import beta

import mifsift as ms


def test_log_calculation_for_four_distinct_population_pairs():
    y = [0, 1, 0, 1, 1, 1, 0, 1]
    g = [0, 1, 1, 0, 0.3, 0.9, 0.1, 0.5]
    masses = {0: 0.6, 1: 0.2, 2: 0.15, 3: 0.05}
    r = ms.information_loss(
        y, g, np.repeat(np.arange(4), 2), population_weights=masses, independent_audit=True
    ).iloc[0]
    w = np.array(list(masses.values()))
    k = np.array([0.5, -1.5, -0.18, 0.32])
    rate = 0.5 / max(w)
    expected = (np.log(np.prod(1 + rate * w * k)) + np.log(0.05)) / rate
    assert r.bound == "log"
    assert r.observed == pytest.approx(w @ k)
    assert r.observed - r.pair_penalty == pytest.approx(expected)
    assert r.brier_lower == 0
    assert r.mixture_penalty == 0


@pytest.mark.parametrize("bound", ["log", "hoeffding"])
@pytest.mark.parametrize("prior", [None, 0.5])
def test_penalty_and_normalization_with_random_design(prior, bound):
    n = 4001
    y = np.arange(n) % 2
    z = np.arange(n) // 2
    r = ms.information_loss(
        y, y, z, prior=prior, bound=bound, confidence_level=0.9, independent_audit=True
    ).iloc[0]
    p = n // 2
    assert r.pairs == p and r.unmatched == 1
    assert r.matched_mass == pytest.approx(2 * p / n)
    risk = 0.1 / (3 if prior is None else 2)
    if bound == "log":
        expected = 4 / n * (p * np.log1p(0.25) + np.log(risk))
    else:
        expected = p / n - np.sqrt(-2 * p * (2 / n) ** 2 * np.log(risk))
    assert r.observed - r.pair_penalty == pytest.approx(expected)
    assert r.mixture_penalty == pytest.approx(0.25 * np.sqrt(-np.log(risk) / (2 * n)))
    assert r.pearson_lower == pytest.approx(4 * r.brier_lower)
    assert r.bound == bound


def test_legacy_and_log_use_identical_pairs():
    rng = np.random.default_rng(108041)
    n = 12000
    z = rng.integers(10, size=n)
    g = 0.05 + 0.22 * rng.integers(2, size=n)
    y = rng.binomial(1, g)
    options = dict(independent_audit=True, random_state=5)
    new = ms.information_loss(y, g, z, **options).iloc[0]
    old = ms.information_loss(y, g, z, bound="hoeffding", **options).iloc[0]
    assert new.observed == old.observed
    assert new.pairs == old.pairs
    assert old.brier_lower == 0 < new.brier_lower
    upper = beta.ppf(1 - 0.05 / 6, y.sum() + 1, n - y.sum())
    assert new.pearson_lower == pytest.approx(new.brier_lower / (upper * (1 - upper)))
    assert new.brier_lower == pytest.approx(new.observed - new.pair_penalty - new.mixture_penalty)


@pytest.mark.parametrize("bound", ["log", "hoeffding"])
@pytest.mark.parametrize("z", [[0, 1], [0, 0]])
def test_zero_mass_no_pairs_and_no_positive_weights(z, bound):
    row = ms.information_loss(
        [0, 1], [0, 1], z, population_weights={0: 0.0, 1: 1.0}, independent_audit=True, bound=bound
    ).iloc[0]
    assert row.matched_mass == row.observed == row.pair_penalty == 0
    assert row.brier_lower == row.pearson_lower == 0


def test_continuous_different_scales_and_no_unwarranted_confidence():
    z = np.array([[0, 0], [3, 4], [6, 8], [9, 12]], dtype=float)
    y = np.array([0, 1, 1, 0])
    for scale in [1.0, 1e-200, 1e200]:
        row = ms.information_loss(y, y, z * scale, continuous=True, lipschitz=0.1 / scale).iloc[0]
        assert row.matching_penalty == pytest.approx(0.125)
        assert np.isnan(row.brier_lower)
        assert np.isnan(row.pair_penalty)
        assert row["mode"] == "diagnostic"


@pytest.mark.parametrize("bad", [None, "", "oracle", "best", 1, ["log"]])
def test_reject_invalid_bounds(bad):
    with pytest.raises(ValueError, match="bound"):
        ms.information_loss([0, 1], [0, 1], bound=bad)


def test_diagnostic_keeps_same_statistics_and_nan_bounds():
    a = ms.information_loss([0, 1, 1], [0.2, 0.5, 0.7])
    b = ms.information_loss([0, 1, 1], [0.2, 0.5, 0.7], bound="hoeffding")
    pd.testing.assert_frame_equal(a.drop(columns="bound"), b.drop(columns="bound"))
    assert a[["confidence_level", "brier_lower", "pearson_lower"]].isna().all().all()


def test_published_comparisons_and_controls():
    path = Path(__file__).parents[1] / "benchmarks" / "certificate_0108.json"
    results = json.loads(path.read_text(encoding="utf-8"))
    cases = results["cases"]
    for case in cases.values():
        for bound in ("hoeffding", "log"):
            method = case[bound]
            for name in ("detected", "coverage", "simultaneous_coverage"):
                r = method[name]
                assert r["n"] == results["repeats"]
                assert r["ci95"][0] <= r["count"] / r["n"] <= r["ci95"][1]
            assert method["simultaneous_coverage"]["rate"] <= method["coverage"]["rate"]
            if case["theta"] == 0:
                assert method["detected"]["count"] == 0
    for name in ("weak", "rare", "continuous", "stratified"):
        assert cases[name]["log"]["detected"]["rate"] > cases[name]["hoeffding"]["detected"]["rate"]
    assert cases["strong"]["log"]["brier_mean"] < cases["strong"]["hoeffding"]["brier_mean"]
    assert results["wdbc"]["hoeffding"]["observed"] == results["wdbc"]["log"]["observed"]
