import numpy as np
import pandas as pd
import pytest

from mifsift import Config, select

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("loss", ["dv", "js", "nwj"])
def test_exact_label_expectation_and_gradients(loss):
    from mifsift.neural import objective

    vals = torch.tensor([[[1.0, -1.0], [2.0, 1.0], [0.0, 0.0]]], requires_grad=True)
    y = torch.tensor([0, 0, 1])
    v = objective(vals, y, torch.ones(3) / 3, torch.tensor([2.0, 1.0]) / 3, loss)
    exp = vals.detach().numpy()[0]
    full = np.array([exp[i, j] for i in range(3) for j in [0, 0, 1]])
    joint = np.array([1.0, 2.0, 0.0])
    if loss == "dv":
        expected = joint.mean() - np.log(np.exp(full).mean())
    elif loss == "nwj":
        expected = joint.mean() - np.exp(full - 1).mean()
    else:
        expected = -np.logaddexp(0, -joint).mean() - np.logaddexp(0, full).mean()
    assert np.isclose(v.item(), expected, atol=1e-6)
    v.sum().backward()
    assert torch.isfinite(vals.grad).all()


@pytest.mark.parametrize(
    "method,loss",
    [
        ("mine", "dv"),
        ("mine", "js"),
        ("mine", "nwj"),
        ("minerva", "dv"),
        ("masked_mine", "dv"),
        ("masked_mine", "js"),
        ("masked_mine", "nwj"),
    ],
)
def test_rare_signal_with_mixed_inputs_and_determinism(method, loss):
    rng = np.random.default_rng(8)
    y = rng.binomial(1, 0.025, 2200)
    df = pd.DataFrame(
        {
            "x": 3.0 * y + rng.normal(0, 0.15, len(y)),
            "noise": rng.choice(["a", "b", None], len(y)),
            "old": rng.normal(size=len(y)),
        }
    )
    df.loc[::31, "x"] = np.nan
    cfg = Config(neural_steps=60, gate_steps=35, neural_batch_size=128, mine_loss=loss, hidden=16)
    kw = dict(method=method, config=cfg, device="cpu", cv=2, conditional=["old"])
    before = torch.random.get_rng_state()
    r = select(df, y, **kw)
    assert r.iloc[0].feature == "x" and r.iloc[0].score > 0
    assert torch.equal(before, torch.random.get_rng_state())
    assert np.isfinite(r.score).all()
    if method == "minerva":
        assert r.gate_abs.notna().all() and not np.allclose(r.gate_abs, 1.0)
    np.testing.assert_allclose(r.score, select(df, y, **kw).score, atol=1e-7)
