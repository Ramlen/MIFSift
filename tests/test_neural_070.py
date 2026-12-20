"""Gate penalties, diagnostics and numerical scaling for neural screening."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mifsift import Config, select

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("strength", [-1, np.inf, np.nan, True, None, "small"])
def test_invalid_strength(strength):
    with pytest.raises(ValueError, match="interval_strength"):
        Config(interval_strength=strength)


def test_invalid_regularizer():
    with pytest.raises(ValueError, match="gate_regularizer"):
        Config(gate_regularizer="clip")
    with pytest.raises(ValueError, match="project_gates"):
        Config(project_gates=1)


@pytest.mark.parametrize("sparse", [False, True])
def test_raw_interval_formula_and_subgradients(sparse):
    from mifsift.neural import _gate_penalty

    p = torch.tensor([-1.0, 0.0, 0.25, 0.8, 1.0, 1.3], requires_grad=True)
    cfg = Config(
        gate_regularizer="interval_l1" if sparse else "interval",
        interval_strength=0.25,
        sparsity=0.1,
    )
    loss = _gate_penalty(p, cfg)
    expected = 0.25 * (p.abs() + (p - 1).abs()).sum()
    grad = torch.tensor([-0.5, 0.0, 0.0, 0.0, 0.0, 0.5])
    if sparse:
        expected = expected + 0.1 * p.abs().sum()
        grad += 0.1 * p.detach().sign()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    torch.testing.assert_close(p.grad, grad)


def test_default_preserves_ratio_and_radius_penalty():
    from mifsift.neural import _gate_penalty

    p = torch.tensor([-1.3, 0.0, 0.3, 0.8, 1.1], requires_grad=True)
    cfg = Config(sparsity=0.04, drift=0.03, gate_radius=0.8)
    expected = 0.04 * p.abs().sum() / p.norm() + 0.03 * (p.norm() - 0.8) ** 2
    loss = _gate_penalty(p, cfg)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, p)[0], torch.autograd.grad(expected, p)[0])
    assert _gate_penalty(p, replace(cfg, gate_regularizer="none")).item() == 0


@pytest.mark.parametrize("level", [0.0, 0.25, 0.5, 1.0])
def test_segment_minimum_and_subgradient(level):
    from mifsift.neural import _gate_penalty

    p = torch.full((7,), level, dtype=torch.float64, requires_grad=True)
    cfg = Config(gate_regularizer="segment_l2", interval_strength=0.25)
    penalty = _gate_penalty(p, cfg)
    assert penalty.item() == pytest.approx(0.0, abs=1e-14)
    penalty.backward()
    torch.testing.assert_close(p.grad, torch.zeros_like(p))


def test_segment_l2_penalizes_unequal_gates_inside_the_unit_box():
    from mifsift.neural import _gate_penalty

    p = torch.tensor([0.0, 1.0], dtype=torch.float64, requires_grad=True)
    cfg = Config(gate_regularizer="segment_l2", interval_strength=0.25)
    penalty = _gate_penalty(p, cfg)
    assert penalty.item() == pytest.approx(0.25 * (2.0 - np.sqrt(2.0)))
    penalty.backward()
    torch.testing.assert_close(p.grad, p.new_tensor([-0.25, 0.25]))


def test_standardization_handles_extreme_units_without_using_validation():
    from mifsift.neural import Inputs

    x = np.array([-1, -0.5, 0, 0.5, 1.0, np.nan])
    data = {
        "normal": np.r_[x, -100.0],
        "small": np.r_[1e-300 * x, -1e300],
        "large": np.r_[1e308 * x, -1e308],
    }
    d = SimpleNamespace(seed=42, cats=set(), numerical=data.__getitem__)
    inputs = Inputs(d, np.arange(6), list(data))
    values, _ = inputs.batch(np.arange(7), "cpu")
    assert torch.isfinite(values).all()
    torch.testing.assert_close(values[:6, 0], values[:6, 1])
    torch.testing.assert_close(values[:6, 0], values[:6, 2])
    assert values[6, 1, 0] == -8.0
    assert values[5, 0].tolist() == [0.0, 1.0]
    assert data["small"][-1] == -1e300


def _data():
    rng = np.random.default_rng(42)
    y = rng.binomial(1, 0.12, size=640)
    x = pd.DataFrame(
        dict(
            signal=y + rng.normal(0, 0.2, len(y)),
            noise=rng.normal(size=len(y)),
            known=rng.choice(["a", "b", None], size=len(y)),
        )
    )
    return x, y


@pytest.mark.parametrize("mode", ["ratio", "interval", "interval_l1", "segment_l2", "none"])
def test_regularizers_with_conditional_and_paired_inference(mode):
    x, y = _data()
    cfg = Config(
        gate_regularizer=mode,
        neural_steps=25,
        gate_steps=14,
        neural_batch_size=64,
        hidden=12,
    )
    report = select(
        x,
        y,
        conditional=["known"],
        method="minerva",
        device="cpu",
        cv=2,
        config=cfg,
        p_value=True,
        n_bootstrap=29,
    )
    assert set(report.feature) == {"signal", "noise"}
    assert report.gate_regularizer.eq(mode).all()
    assert report.gate_outside_fraction.isin([0.0, 0.5, 1.0]).all()
    assert (report.gate_abs >= report.gate_mean.abs()).all()
    assert report.conditioning.eq("protected_inputs").all()
    assert report.p_value.between(0, 1).all() and report.q_value.between(0, 1).all()
    assert (report.ci_low <= report.ci_high).all()


def test_interval_strength_zero_is_unregularized_and_mine_has_no_gate_penalty():
    x, y = _data()
    cfg = Config(neural_steps=5, gate_steps=12, neural_batch_size=64, hidden=12)

    def run(mode, strength):
        return select(
            x,
            y,
            method=["mine", "minerva"],
            config=replace(cfg, gate_regularizer=mode, interval_strength=strength),
            device="cpu",
            cv=2,
        )

    first, second = run("none", 1.0), run("interval", 0.0)
    pd.testing.assert_frame_equal(
        first.drop(columns="gate_regularizer"), second.drop(columns="gate_regularizer")
    )
    third = run("interval_l1", 0.25)
    mine = first.method == "mine"
    np.testing.assert_array_equal(first.loc[mine, "score"], third.loc[mine, "score"])
    assert not np.allclose(first.loc[~mine, "gate_mean"], third.loc[~mine, "gate_mean"])


def test_projection_applies_after_every_update_and_neutralizes_interval(monkeypatch):
    from mifsift.neural import Critic

    original = Critic.forward
    observed = []

    def checked(self, num, cat, drop=None):
        if self.gates.requires_grad:
            observed.append(self.gates.detach().clone())
        return original(self, num, cat, drop)

    monkeypatch.setattr(Critic, "forward", checked)
    x, y = _data()
    cfg = Config(
        neural_steps=5,
        gate_steps=10,
        neural_batch_size=64,
        gate_lr=1.5,
        hidden=12,
        project_gates=True,
        gate_regularizer="interval",
        interval_strength=1.0,
    )
    opts = dict(device="cpu", method="minerva", cv=2)
    constrained = select(x, y, config=cfg, **opts)
    unpenalized = select(x, y, config=replace(cfg, gate_regularizer="none"), **opts)
    raw = torch.stack(observed)
    assert (raw >= 0).all() and (raw <= 1).all() and (raw < 1).any()
    assert constrained.gate_outside_fraction.eq(0).all() and constrained.project_gates.all()
    pd.testing.assert_frame_equal(
        constrained.drop(columns="gate_regularizer"), unpenalized.drop(columns="gate_regularizer")
    )
