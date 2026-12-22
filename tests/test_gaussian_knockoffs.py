"""Known-law knockoff+ checks, independently of automatic shadow diagnostics."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import mifsift as ms
from mifsift.knockoffs import _filter


def test_threshold_matches_knockoff_plus_counting_rule():
    rng = np.random.default_rng(42)
    for _ in range(50):
        w = rng.integers(-4, 8, size=80)
        for q in [0.05, 0.1, 0.2, 0.4]:
            expected = next(
                (
                    v
                    for v in sorted(set(abs(w)) - {0})
                    if (1 + (w <= -v).sum()) / max(1, (w >= v).sum()) <= q
                ),
                np.inf,
            )
            assert _filter(w, q) == expected


def test_centered_projection_against_explicit_conditional_gaussian():
    rng = np.random.default_rng(728)
    mu = np.array([5, -2, 7])
    cov = np.array([[4.0, 1, 1], [1, 2, 0], [1, 0, 1.5]])
    x = rng.multivariate_normal(mu, cov, 700)
    y = (x[:, 1] > -2).astype(int)
    a = ms.gaussian_knockoffs(x, y, mean=mu, covariance=cov, batch_size=53, random_state=10)
    std = np.sqrt(np.diag(cov))
    corr = cov / std[:, None] / std[None, :]
    u = y - y.mean()
    u = u / np.linalg.norm(u)
    if y[0] == 1:
        u = -u
    z = (x - mu) / std
    eig, vec = np.linalg.eigh(corr)
    s = min(1.0, 1.99 * eig.min())
    noise = np.random.default_rng(10).normal(size=len(eig))
    projected_copy = (z @ (np.eye(3) - s * np.linalg.inv(corr))).T @ u + vec @ (
        np.sqrt(2 * s - s * s / eig) * noise
    )
    assert a.attrs["s"] == pytest.approx(s)
    sorted_a = a.sort_values("feature")
    np.testing.assert_allclose(sorted_a.original, np.abs(z.T @ u), atol=1e-10)
    np.testing.assert_allclose(sorted_a.knockoff, np.abs(projected_copy), atol=1e-10)
    assert a.selected.sum() == 0 and np.isinf(a.attrs["threshold"])
    frame = pd.DataFrame(x, columns=["x0", "x1", "x2"]).assign(y=y)
    b = ms.gaussian_knockoffs(frame, "y", mean=mu, covariance=cov, batch_size=400, random_state=10)
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize(
    "bad",
    [
        dict(fdr=0),
        dict(fdr=1),
        dict(batch_size=False),
        dict(covariance=[[1, 1], [1, 1]]),
        dict(covariance=[[1, 1], [0, 1]]),
        dict(covariance=[[1, 0], [0, -1]]),
        dict(covariance=np.eye(3)),
        dict(mean=[0, np.nan]),
        dict(mean=pd.Series([0, 0], index=["b", "a"])),
    ],
)
def test_knockoff_rejects_ambiguous_law(bad):
    options = dict(mean=[0, 0], covariance=np.eye(2))
    options.update(bad)
    with pytest.raises(ValueError):
        ms.gaussian_knockoffs(pd.DataFrame(dict(a=[0, 1], b=[1, 0])), [0, 1], **options)


def test_no_implicit_imputation_or_binary_coercion():
    x = np.arange(20, dtype=float).reshape(10, 2)
    for y in [np.arange(10) % 3, np.ones(10)]:
        with pytest.raises(ValueError, match="binary"):
            ms.gaussian_knockoffs(x, y, mean=[0, 0], covariance=np.eye(2))
    x[2, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        ms.gaussian_knockoffs(x, np.arange(10) % 2, mean=[0, 0], covariance=np.eye(2))


def test_known_law_experiment_aggregates():
    data = json.loads((Path(__file__).parents[1] / "benchmarks/knockoffs_0106.json").read_text())
    assert len(data) == 4
    for case in data:
        assert len(case["records"]) == 120
        count, errors = np.array(case["records"]).T
        assert (count >= errors).all() and (count - errors <= case["active"]).all()
        assert case["mean_fdp"] == pytest.approx(np.mean(errors / np.maximum(count, 1)))
        if case["active"]:
            assert case["recall"] == pytest.approx(np.mean(count - errors) / case["active"])
