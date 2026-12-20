"""These tests run without mocking GPU access. CUDA and Apple MPS are independent."""

import numpy as np
import pandas as pd
import pytest

from mifsift import Config, select
from mifsift.backend import reduce_bins

torch = pytest.importorskip("torch")


@pytest.fixture(params=["mps", "cuda"])
def device(request):
    available = (
        torch.backends.mps.is_available() if request.param == "mps" else torch.cuda.is_available()
    )
    if not available:
        pytest.skip(f"No {request.param} device")
    return request.param


def sample():
    rng = np.random.default_rng(42)
    n = 1200
    y = rng.binomial(1, 0.08, n)
    df = pd.DataFrame(
        {
            "signal": (y + rng.normal(0, 0.15, n)).astype(np.float32),
            "noise": rng.normal(size=n),
            "cat": np.where(y, "hit", "ok"),
            "old": rng.binomial(1, 0.3, n),
        }
    )
    df.loc[::13, "noise"] = np.nan
    return df, y


def test_chunk_hist(device):
    rng = np.random.default_rng(1337)
    a = rng.integers(0, 37, (5, 2097), dtype=np.uint8)
    for w in [None, rng.normal(size=2097)]:
        expected = reduce_bins(a, 37, 97, "cpu", weights=w)
        actual = reduce_bins(a, 37, 97, device, weights=w)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-5)


def test_gpu_methods(device):
    df, y = sample()
    kwargs = dict(
        conditional=["old"],
        method=["mi", "chi2", "g_test", "hellinger", "mrmr", "cmim", "jmi", "newton"],
        cv=2,
        config=Config(row_batch_size=173, feature_batch_size=2, iterations=5),
        top_k=2,
    )
    a = select(df, y, device="cpu", **kwargs).sort_values(["method", "feature"])
    b = select(df, y, device=device, **kwargs).sort_values(["method", "feature"])
    assert (b.device == device).all()
    np.testing.assert_allclose(a.score, b.score, atol=2e-5)


@pytest.mark.parametrize("method", ["mine", "minerva", "masked_mine"])
def test_gpu_neural(device, method):
    df, y = sample()
    cfg = Config(neural_steps=20, gate_steps=10, neural_batch_size=128, hidden=12)
    out = select(df, y, conditional=["old"], method=method, cv=2, config=cfg, device=device)
    assert np.isfinite(out.score).all() and (out.device == device).all()
    assert out.iloc[0].feature != "noise"


def test_real_multi_cuda():
    count = torch.cuda.device_count()
    if count < 2:
        pytest.skip("Requires multiple CUDA devices")
    df, y = sample()
    cfg = Config(
        row_batch_size=79,
        neural_steps=6,
        gate_steps=4,
        neural_batch_size=131,
        hidden=10,
        iterations=4,
    )
    for methods in (
        ["mi", "newton", "mrmr"],
        ["mine", "minerva", "masked_mine"],
        ["raw_ap", "raw_pr_auc", "raw_roc_auc"],
    ):
        kw = dict(conditional=["old"], method=methods, cv=2, config=cfg)
        single = select(df, y, device="cuda:0", **kw).sort_values(["method", "feature"])
        multi = select(df, y, device="auto", **kw).sort_values(["method", "feature"])
        assert multi.loc[multi.score.notna(), "gpu_count"].eq(count).all()
        assert single.loc[single.score.notna(), "gpu_count"].eq(1).all()
        np.testing.assert_allclose(single.score, multi.score, rtol=2e-3, atol=2e-4)
    if pytest.importorskip("catboost.utils").get_gpu_device_count() > 1:
        cat = select(df, y, device="auto", method="catboost_batch", cv=2, config=cfg)
        assert cat.gpu_count.gt(1).all() and np.isfinite(cat.score).all()


@pytest.mark.parametrize("joint", [False, True])
def test_gather_rows_before_critic_objective(joint):
    from types import SimpleNamespace

    from mifsift.neural import Critic, _BatchFirst, objective

    inputs = SimpleNamespace(order=np.arange(4), cat=[])
    critic = Critic(inputs, 3, 2, joint, 6, 73)
    critic.gates.requires_grad_(joint)
    x = torch.linspace(-1, 1, 136).reshape(17, 4, 2)
    labels = torch.arange(17) % 2
    mass, prior = torch.full((17,), 1 / 17), torch.tensor([0.6, 0.4])
    whole = critic(x, None)
    batched = _BatchFirst(critic)
    gathered = torch.cat([batched(chunk, None, None) for chunk in x.split([5, 4, 7, 1])]).transpose(
        0, 1
    )
    torch.testing.assert_close(gathered, whole)
    for loss in ("dv", "nwj", "js"):
        a = objective(gathered, labels, mass, prior, loss)
        b = objective(whole, labels, mass, prior, loss)
        torch.testing.assert_close(a, b)
        params = [critic.w1, critic.gates] if joint else [critic.w1]
        grad_a = torch.autograd.grad(a.sum(), params, retain_graph=True)
        grad_b = torch.autograd.grad(b.sum(), params, retain_graph=True)
        for u, v in zip(grad_a, grad_b):
            torch.testing.assert_close(u, v)


@pytest.mark.parametrize("workers", [1, 2, 5])
def test_direct_range_sorts_preserve_ties_and_tails(workers):
    from mifsift.direct import grouped_scores, partitioned_scores

    rng = np.random.default_rng(42)
    for x in (
        np.ones(791),
        rng.normal(size=70001),
        rng.integers(0, 3, 913).astype(float),
        np.r_[np.zeros(901), np.nextafter(1.0, 0.0), 1.0, 1.0, np.nextafter(1.0, 2.0)],
    ):
        y = rng.integers(0, 2, len(x), dtype=np.int32)
        parts = partitioned_scores(x, y, ("cpu",) * workers)
        expected = grouped_scores(x, y)
        np.testing.assert_array_equal(parts, expected)


def test_native_cuda_direct():
    if not torch.cuda.is_available():
        pytest.skip("No CUDA device")
    df, y = sample()
    kwargs = dict(method=["raw_roc_auc", "raw_pr_auc", "raw_ap"], p_value=True, n_bootstrap=19)
    a = select(df, y, device="cpu", **kwargs)
    b = select(df, y, device="cuda", **kwargs)
    for col in ("score", "score_up", "score_down", "p_value", "q_value", "ci_low", "ci_high"):
        np.testing.assert_allclose(a[col], b[col], atol=1e-14)


def test_sequence_mi(device):
    from mifsift import select_sequences

    rng = np.random.default_rng(42)
    values = rng.normal(size=(800, 12))
    values[::17, 2:9] = np.nan
    frame = pd.DataFrame({"past": list(values)})
    frame["channels"] = list(rng.integers(0, 3, size=values.shape))
    frame["channel"] = rng.integers(0, 3, size=len(frame))
    y = (values[:, -1] > 1.2).astype(int)
    kwargs = dict(
        sequences="past",
        method="mi",
        feature_set="all",
        windows=[3, 8],
        segments={"channels": [1]},
        same_as_current={"channels": "channel"},
        segment_window="both",
        config=Config(feature_batch_size=7, row_batch_size=173),
    )
    a = select_sequences(frame, y, device="cpu", **kwargs).sort_values("feature")
    b = select_sequences(frame, y, device=device, **kwargs).sort_values("feature")
    assert b.device.eq(device).all()
    assert set(b.segment_mode.dropna()) == {"fixed", "current"}
    np.testing.assert_array_equal(a.feature, b.feature)
    np.testing.assert_allclose(a.score, b.score, rtol=1e-5, atol=2e-6)
