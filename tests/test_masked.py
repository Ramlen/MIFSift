"""Paired validation and independent checks of the masked first projection."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from mifsift import Config, select

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("protected", [0, 2])
def test_masked_forward_matches_dense_masks_and_split_rows(protected):
    from mifsift.masked import _MaskedCritic, _Schedule
    from mifsift.neural import _BatchFirst

    m = 7
    cfg = Config(hidden=5, mask_batch_size=3)
    inputs = SimpleNamespace(order=np.arange(m + protected), cat=[])
    model = _MaskedCritic(inputs, m, 3, cfg, 72).double()
    with torch.no_grad():
        model.absent.copy_(torch.linspace(-1, 1, 5))
    x = torch.linspace(-1, 1, 22 * (m + protected), dtype=torch.double).reshape(11, -1, 2)

    def direct(indices):
        if len(indices) == m and not protected:
            return torch.zeros(11, 3, dtype=x.dtype)
        kept = x.clone()
        kept[:, indices] = 0
        h = kept.flatten(1) @ model.w1[0] + model.b1[0]
        if len(indices):
            h = h + model.absent
        return model._head(h)

    singles, halves = _Schedule(m, cfg, 41, bool(protected))(0)
    masks = [[]] + ([list(range(m))] if protected else [])
    masks += [[i] for i in singles] + [halves[m // 2 :], halves[: m // 2]]
    expected = torch.stack([direct(ix) for ix in masks])
    actual = model(x, None, (singles, halves, False))
    torch.testing.assert_close(actual, expected)
    for param in (model.w1, model.absent):
        a = torch.autograd.grad(actual.sum(), param, retain_graph=True)[0]
        b = torch.autograd.grad(expected.sum(), param, retain_graph=True)[0]
        torch.testing.assert_close(a, b)
    model.eval()
    expected = torch.stack([direct([]), direct(list(range(m))), *(direct([j]) for j in range(m))])
    torch.testing.assert_close(model(x, None, (0, m)), expected)
    gathered = torch.cat([_BatchFirst(model)(a, None, (0, m)) for a in x.split([4, 6, 1])])
    torch.testing.assert_close(gathered.transpose(0, 1), expected)


def test_autocast_does_not_reintroduce_the_hidden_column():
    from mifsift.masked import _MaskedCritic

    inputs = SimpleNamespace(order=np.arange(5), cat=[])
    model = _MaskedCritic(inputs, 5, 2, Config(), 51).eval()
    x = torch.linspace(-1, 1, 1280).reshape(128, 5, 2)
    other = x.clone()
    other[:, 2, :] = torch.tensor([8.0, 1.0])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        a = model(x, None, (2, 3))
        b = model(other, None, (2, 3))
    torch.testing.assert_close(a[2], b[2], atol=2e-6, rtol=1e-6)
    assert not torch.allclose(a[0], b[0])


def test_accumulating_blocks_matches_one_step_with_all_masks():
    from mifsift.masked import _MaskedCritic, _Schedule
    from mifsift.neural import objective

    m = 11
    cfg = Config(hidden=8, mask_batch_size=3, neural_steps=1)
    inputs = SimpleNamespace(order=np.arange(m + 1), cat=[])
    model = _MaskedCritic(inputs, m, 2, cfg, 72).double()
    x = torch.linspace(-1, 1, 30 * (m + 1), dtype=torch.double).reshape(15, -1, 2)
    labels = torch.arange(15) % 2
    args = labels, torch.ones(15) / 15, torch.tensor([0.6, 0.4]), "dv"
    schedule = _Schedule(m, cfg, 83, True)
    schedule.backward(model, 0, (x, None), *args)
    grads = [p.grad.clone() for p in model.parameters() if p.requires_grad]
    model.zero_grad()
    masks = _Schedule(m, cfg, 83, True)(0)
    logits = model(x, None, (*masks, False))
    (-objective(logits, *args).mean()).backward()
    for actual, expected in zip(grads, (p.grad for p in model.parameters() if p.requires_grad)):
        torch.testing.assert_close(actual, expected)


def test_schedule_coverage_and_validation_across_blocks():
    from mifsift.masked import _Schedule

    cfg = Config(mask_batch_size=2, neural_steps=3, neural_batch_size=45)
    schedule = _Schedule(13, cfg, 123, False)
    seen = np.zeros(13)
    for step in range(cfg.neural_steps):
        singles, halves = schedule(step)
        assert len(set(singles)) == len(singles) and sorted(halves) == list(range(13))
        seen[singles] += 1
    assert np.all(seen == 1)
    x = np.random.default_rng(42).normal(size=(310, 129))
    y = np.arange(len(x)) % 3
    kw = dict(method="masked_mine", config=cfg, cv=2, device="cpu")
    scores = select(x, y, **kw).set_index("feature").sort_index()
    tested = select(x, y, p_value=True, n_bootstrap=11, **kw).set_index("feature").sort_index()
    assert len(scores) == 129 and scores.single_mask_steps.eq(1).all()
    assert np.isfinite(tested[["p_value", "q_value", "ci_low", "ci_high"]]).all().all()
    np.testing.assert_allclose(scores.score, tested.score, atol=1e-7)
    np.testing.assert_allclose(scores.critic - scores.reference_critic, scores.masked_delta_nats)
    np.testing.assert_allclose(scores.masked_joint_nats, scores.critic)


@pytest.mark.parametrize("loss", ["dv", "nwj", "js"])
@pytest.mark.parametrize("given", [True, False])
def test_single_candidate_baseline_and_fold_scale(loss, given):
    rng = np.random.default_rng(930)
    x = pd.DataFrame(dict(s=rng.normal(size=300), old=rng.normal(size=300)))
    x.loc[::13, "s"] = np.nan
    y = np.r_[np.arange(180) % 2, np.arange(60) % 4 == 0, np.arange(60) % 6 == 0].astype(int)
    folds = [(np.arange(180), np.arange(i, i + 60)) for i in (180, 240)]
    kw = dict(
        features=["s"],
        conditional=["old"] if given else None,
        method="masked_mine",
        config=Config(mine_loss=loss, neural_steps=8, neural_batch_size=32),
        p_value=True,
        n_bootstrap=39,
        device="cpu",
    )
    out = select(x, y, cv=folds, **kw).iloc[0]
    single = [select(x, y, cv=[f], **kw).iloc[0] for f in folds]
    assert out.score == pytest.approx(
        np.mean([r.masked_delta_nats / r.target_entropy for r in single])
    )
    assert out.masked_joint_nats == pytest.approx(out.masked_delta_nats)
    assert out.single_mask_steps == (8 if given else 0)
    if not given:
        assert out.reference_critic == 0
    assert out.p_method == "paired_stratified_centered_bootstrap"
    assert out.n_scored == 120


def test_pretrained_margin_and_grouped_inference_do_not_modify_other_methods():
    rng = np.random.default_rng(35)
    x = pd.DataFrame(dict(a=rng.normal(size=480), z=rng.normal(size=480)))
    x["cat"] = rng.choice(["one", "two", None], size=len(x))
    x.loc[360:, "cat"] = "new"
    y = (x.a + rng.normal(size=len(x)) > 0).astype(int).to_numpy()
    lr = LogisticRegression().fit(x[["z"]][:120], y[:120])
    opts = dict(
        conditional=["z"],
        groups=np.arange(len(x)) // 10,
        cv=[(np.arange(120, 360), np.arange(360, 480))],
        p_value=True,
        n_bootstrap=29,
        config=Config(neural_steps=5, neural_batch_size=32, mask_batch_size=1),
        device="cpu",
    )
    orig = x.copy()
    both = select(x, y, baseline=lr, method=["masked_mine", "mine"], **opts)
    result = both[both.method == "masked_mine"]
    direct = select(x, y, method="masked_mine", baseline=lr.decision_function(x[["z"]]), **opts)
    pd.testing.assert_frame_equal(x, orig)
    np.testing.assert_allclose(result.score, direct.score, atol=1e-7)
    alone = select(x, y, method="mine", **opts)
    np.testing.assert_allclose(both[both.method == "mine"].score, alone.score, atol=1e-7)
    assert result.conditioning.eq("external_margin").all()
    assert result.p_method.eq("paired_cluster_centered_bootstrap").all()
    assert result.q_value.between(0, 1).all()


def test_baseline_and_one_shot_cv_shared_by_both_selectors():
    x = np.random.default_rng(42).normal(size=(180, 2))
    y = np.arange(180) % 2
    result = select(
        x,
        y,
        method=["masked_mine", "loco"],
        baseline=np.zeros(len(y)),
        cv=iter([(np.arange(100), np.arange(120, 180))]),
        device="cpu",
        config=Config(neural_steps=2, neural_batch_size=32, iterations=2),
    )
    assert len(result) == 4 and result.n_scored.eq(60).all()


@pytest.mark.parametrize("value", [0, -1, True, 0.4])
def test_mask_width(value):
    with pytest.raises(ValueError, match="mask_batch_size"):
        Config(mask_batch_size=value)
