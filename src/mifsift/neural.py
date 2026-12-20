"""PyTorch estimators. Loaded only when a neural method is requested."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import chunks
from .information import ent
from .paired import combine, neural_evidence


def objective(logits, y, mass, prior, loss):
    """logits: (critic, row, class). Integrate product labels exactly; no shuffled negatives."""
    joint = logits.gather(2, y[None, :, None].expand(len(logits), -1, 1)).squeeze(-1)
    if loss == "js":
        return -((F.softplus(-joint) + (F.softplus(logits) * prior).sum(2)) * mass).sum(1)
    positive = (joint * mass).sum(1)
    moment = ((logits.exp() * prior).sum(2) * mass).sum(1)
    return positive - (moment / math.e if loss == "nwj" else moment.log())


def _gate_penalty(gates, cfg):
    """Regularize raw candidate weights. The protected inputs never have gates."""
    if cfg.gate_regularizer == "ratio":
        norm = torch.linalg.vector_norm(gates).clamp_min(1e-8)
        return cfg.sparsity * gates.abs().sum() / norm + cfg.drift * (norm - cfg.gate_radius) ** 2
    if cfg.gate_regularizer == "none":
        return gates.new_zeros(())
    if cfg.gate_regularizer == "segment_l2":
        # Triangle inequality. Only p = t * ones, 0 <= t <= 1, has zero penalty.
        # ReLU suppresses negative roundoff and chooses zero gradient at equality.
        total = torch.linalg.vector_norm(gates) + torch.linalg.vector_norm(gates - 1)
        return cfg.interval_strength * F.relu(total - math.sqrt(gates.numel()))
    # |p| + |p - 1| = 1 + 2 dist(p, [0, 1]). ReLU chooses zero
    # subgradients at BOTH endpoints, including the initial p=1.
    distance = F.relu(-gates) + F.relu(gates - 1)
    penalty = cfg.interval_strength * (gates.numel() + 2 * distance.sum())
    if cfg.gate_regularizer == "interval_l1":
        penalty = penalty + cfg.sparsity * gates.abs().sum()
    return penalty


class Inputs:
    """Keep host columns, materialize only the requested neural minibatch on the device."""

    def __init__(self, d, tr, cols):
        self.cat, self.num, self.center, self.scale = [], [], [], []
        units = []
        self.cat_idx, self.num_idx = [], []
        rng = np.random.default_rng(d.seed)
        ref = tr if len(tr) <= 100_000 else rng.choice(tr, 100_000, replace=False)
        for i, c in enumerate(cols):
            if c in d.cats:
                self.cat_idx.append(i)
                self.cat.append(d.codes(c, fit=tr))
            else:
                x = d.numerical(c)
                v = x[ref]
                v = v[np.isfinite(v)]
                # Normalize the units before squaring very large or tiny values.
                # Learn this factor on exactly the same training rows as mean/std.
                peak = np.max(np.abs(v), initial=0.0)
                unit = peak if peak > 1e150 or 0 < peak < 1e-8 else 1.0
                units.append(unit)
                if unit != 1.0:
                    v /= unit
                self.center.append(v.mean() if len(v) else 0.0)
                self.scale.append(max(v.std(), 1e-8) if len(v) else 1.0)
                self.num.append(x)
                self.num_idx.append(i)
        self.center, self.scale = np.asarray(self.center), np.asarray(self.scale)
        self.units = np.asarray(units) if any(u != 1 for u in units) else None
        self.order = np.argsort(self.num_idx + self.cat_idx)

    def batch(self, rows, device):
        num, cat = None, None
        if self.num:
            v = np.column_stack([a[rows] for a in self.num])
            # A future outlier can exceed the training scale by more than
            # float64 can represent. It still belongs at the clipping boundary.
            with np.errstate(over="ignore"):
                if self.units is not None:
                    v /= self.units
                x = np.clip((v - self.center) / self.scale, -8.0, 8.0)
            x = np.stack([np.nan_to_num(x), np.isnan(v)], axis=2).astype(np.float32)
            num = torch.as_tensor(x, device=device)
        if self.cat:
            v = np.column_stack([a[rows] for a in self.cat]).astype(np.int64)
            v += 256 * np.arange(len(self.cat))
            cat = torch.as_tensor(v, device=device)
        return num, cat


class Critic(nn.Module):
    """Independent MLP heads for MINE, or one joint gated MLP for MINERVA."""

    def __init__(self, inputs, m, k, joint, hidden, seed):
        super().__init__()
        rng = torch.Generator().manual_seed(seed)
        size = len(inputs.order)
        self.joint, self.m = joint, m
        self.register_buffer("order", torch.as_tensor(inputs.order, dtype=torch.long))
        self.embedding = None
        if inputs.cat:
            self.embedding = nn.Embedding.from_pretrained(
                torch.randn((256 * len(inputs.cat), 2), generator=rng) * 0.4, freeze=False
            )
        self.gates = nn.Parameter(torch.ones(m), requires_grad=False)
        heads = 1 if joint else m
        length = 2 * size if joint else 2 * (1 + size - m)

        def weights(a, b):
            return nn.Parameter(torch.randn((heads, a, b), generator=rng) * math.sqrt(1.0 / a))

        self.w1, self.b1 = weights(length, hidden), nn.Parameter(torch.zeros(heads, 1, hidden))
        self.w2, self.b2 = weights(hidden, hidden), nn.Parameter(torch.zeros(heads, 1, hidden))
        self.w3, self.b3 = weights(hidden, k), nn.Parameter(torch.zeros(heads, 1, k))

    def encode(self, num, cat):
        blocks = []
        if num is not None:
            blocks.append(num)
        if cat is not None:
            blocks.append(torch.tanh(self.embedding(cat)))
        return torch.cat(blocks, dim=1).index_select(1, self.order)

    def forward(self, num, cat, drop=None):
        x = self.encode(num, cat)
        candidate, given = x[:, : self.m, :], x[:, self.m :, :]
        if self.joint:
            gate = self.gates
            if drop is not None:
                gate = gate.clone()
                gate[drop] = 0.0
            x = torch.cat([candidate * gate[None, :, None], given], 1).flatten(1).unsqueeze(0)
        else:
            x = torch.cat(
                [candidate.transpose(0, 1), given.flatten(1).unsqueeze(0).expand(self.m, -1, -1)], 2
            )
        h = F.silu(torch.bmm(x, self.w1) + self.b1)
        h = h + F.silu(torch.bmm(h, self.w2) + self.b2)
        # Bounded critic prevents exp overflow in float32.
        return 12 * torch.tanh((torch.bmm(h, self.w3) + self.b3) / 12)


class _BatchFirst(nn.Module):
    """DataParallel must gather rows, not independent MINE heads."""

    def __init__(self, critic):
        super().__init__()
        self.critic = critic

    def forward(self, num, cat, drop):
        return self.critic(num, cat, drop).transpose(0, 1).contiguous()


class _ParallelCritic(nn.Module):
    def __init__(self, critic, devices):
        super().__init__()
        ids = [int(dev.split(":")[1]) for dev in devices]
        self.parallel = nn.DataParallel(_BatchFirst(critic), device_ids=ids, output_device=ids[0])

    @property
    def gates(self):
        return self.parallel.module.critic.gates

    def forward(self, num, cat, drop=None):
        # Apply the nonlinear DV log-moment once, after gathering the complete batch.
        return self.parallel(num, cat, drop).transpose(0, 1)


def _train(d, tr, inputs, net, choose, device, *, masked_backward=None):
    cfg = d.cfg
    rng = np.random.default_rng(d.seed)
    y = d.y[tr]
    by_label = [tr[y == j] for j in range(d.k)]
    prior = np.bincount(y) / len(y)
    # Balanced sampling, natural population weights in BOTH expectations.
    per = max(1, cfg.neural_batch_size // d.k)
    labels = torch.as_tensor(np.repeat(np.arange(d.k), per), device=device)
    mass = torch.as_tensor(np.repeat(prior / per, per).astype(np.float32), device=device)
    pi = torch.as_tensor(prior.astype(np.float32), device=device)
    optim = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=cfg.neural_lr)
    for step in range(cfg.neural_steps + (cfg.gate_steps if choose else 0)):
        if step == cfg.neural_steps:
            net.gates.requires_grad_(True)
            optim.add_param_group(dict(params=[net.gates], lr=cfg.gate_lr))
        idx = np.concatenate([rng.choice(group, per, replace=True) for group in by_label])
        batch = inputs.batch(idx, device)
        optim.zero_grad(set_to_none=True)
        if masked_backward is None:
            loss = -objective(net(*batch), labels, mass, pi, cfg.mine_loss).sum()
            if step >= cfg.neural_steps:
                loss = loss + _gate_penalty(net.gates, cfg)
            loss.backward()
        else:
            masked_backward(net, step, batch, labels, mass, pi, cfg.mine_loss)
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        optim.step()
        if step >= cfg.neural_steps and cfg.project_gates:
            # Keep Adam's parameter and state. Project only the updated gates.
            with torch.no_grad():
                net.gates.clamp_(0.0, 1.0)


@torch.no_grad()
def _estimate(d, va, inputs, net, device, drop=None, capture=None):
    """Average expectations before applying log. JS-trained logits are evaluated by DV."""
    pi = np.bincount(d.y[va], minlength=d.k) / len(va)
    joint, product = 0.0, 0.0
    for idx in chunks(va, d.cfg.neural_batch_size):
        a = net(*inputs.batch(idx, device), drop=drop).cpu().numpy().astype(np.float64)
        if capture is not None:
            capture.append(a)
        joint += a[:, np.arange(len(idx)), d.y[idx]].sum(axis=1)
        product += np.exp(a).sum(axis=1) @ pi
    moment = product / len(va)
    return joint / len(va) - (moment / math.e if d.cfg.mine_loss == "nwj" else np.log(moment))


def neural(d, method, plan):
    device = plan[0] if isinstance(plan, tuple) else plan
    joint = method == "minerva"
    cfg = d.cfg
    outputs = {name: [] for name in d.features}
    evidence = {name: [] for name in d.features}
    for tr, va in d.folds:

        def evaluate_critic(inputs, net, drop=None, va=va):
            capture = [] if d.infer else None
            value = _estimate(d, va, inputs, net, device, drop=drop, capture=capture)
            return value, np.concatenate(capture, axis=1) if d.infer else None

        hy = ent(np.bincount(d.y[va]))

        def fitted(cols, count, together, tr=tr):
            inputs = Inputs(d, tr, cols)
            net = Critic(inputs, count, d.k, together, cfg.hidden, d.seed).to(device)
            if isinstance(plan, tuple) and len(plan) > 1:
                net = _ParallelCritic(net, plan)
            _train(d, tr, inputs, net, together and joint, device)
            net.eval()
            return inputs, net

        # The conditional MINE difference is a score, not a lower bound on CMI.
        ref = 0.0
        reference_logits = None
        if d.given and not joint:
            inputs, base = fitted(d.given, len(d.given), True)
            ref_values, ref_logits = evaluate_critic(inputs, base)
            ref = float(ref_values[0])
            if d.infer:
                reference_logits = ref_logits[0]
        groups = [d.features] if joint else chunks(d.features, cfg.feature_batch_size)
        for names in groups:
            inputs, net = fitted(names + d.given, len(names), joint)
            values, logits = evaluate_critic(inputs, net)
            gates = net.gates.detach().cpu().numpy()
            for j, name in enumerate(names):
                full = values[0 if joint else j]
                without = ref
                if joint:
                    ablated, dropped = evaluate_critic(inputs, net, drop=j)
                    without = ablated[0]
                    if d.infer:
                        reference_logits = dropped[0]
                if d.infer:
                    evidence[name].append(
                        neural_evidence(d, va, logits[0 if joint else j], reference_logits)
                    )
                outputs[name].append(((full - without) / hy, full, without, gates[j], hy))
    out = []
    for c, runs in outputs.items():
        scores = np.asarray(runs)[:, 0]
        score, full, without, gate, hy = np.mean(runs, axis=0)
        raw_gates = np.asarray(runs)[:, 3]
        out.append(
            dict(
                feature=c,
                score=score,
                device=plan,
                critic=full,
                reference_critic=without,
                gate_abs=np.abs(raw_gates).mean() if joint else np.nan,
                target_entropy=hy,
                training_loss=cfg.mine_loss,
                metric="ablation_over_hy"
                if joint
                else "critic_delta_over_hy"
                if d.given
                else "critic_over_hy",
                conditioning="protected_inputs"
                if joint and d.given
                else "critic_difference"
                if d.given
                else "joint_candidates"
                if joint
                else "marginal",
                folds=len(runs),
                positive_folds=int((scores > 1e-12).sum()),
                fold_std=scores.std(ddof=1) if len(scores) > 1 else np.nan,
                n_scored=sum(len(v) for _, v in d.folds),
            )
        )
        if joint:
            out[-1].update(
                gate_regularizer=cfg.gate_regularizer,
                project_gates=bool(cfg.project_gates),
                gate_mean=gate,
                gate_outside_fraction=np.mean((raw_gates < 0) | (raw_gates > 1)),
            )
        if d.infer:
            out[-1].update(combine(d, evidence[c], scores, "neural"))
    return out
