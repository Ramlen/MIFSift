"""One mask-conditioned information critic per fold, with paired held-out ablations."""

from __future__ import annotations

from copy import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .information import ent
from .models import external_margin
from .neural import Critic, Inputs, _estimate, _ParallelCritic, _train, objective
from .paired import combine, neural_evidence


class _Schedule:
    """Cycle through single deletions, plus two complementary views of wide inputs."""

    def __init__(self, m, cfg, seed, protected):
        self.rng = np.random.default_rng(seed)
        self.m = m
        self.width = min(m, cfg.mask_batch_size)
        self.perm = self.rng.permutation(m)
        self.steps = cfg.neural_steps
        self.cycles = max(1, self.steps * self.width // m) if m > 1 else 0
        self.count = self.cycles if m > 1 else self.steps * int(protected)

    def __call__(self, step):
        # The protected-only view already covers the sole deletion at m=1.
        total = self.cycles * self.m
        start = step * total // self.steps
        stop = (step + 1) * total // self.steps
        singles = self.perm[np.arange(start, stop) % self.m]
        # The same mask is shared by all rows and labels within an objective.
        halves = self.rng.permutation(self.m) if self.m >= 4 else None
        return singles, halves

    def backward(self, net, step, batch, labels, mass, pi, loss):
        """One objective per fixed mask and one Adam update per training step."""
        singles, halves = self(step)
        # A very wide input can require multiple blocks for one complete pass.
        # Backpropagate each block separately, counting the common views once.
        for start in range(0, max(1, len(singles)), self.width):
            block = singles[start : start + self.width]
            logits = net(*batch, drop=(block, halves if not start else None, bool(start)))
            if not start:
                count = len(logits) - len(block) + len(singles)
            (-objective(logits, labels, mass, pi, loss).sum() / count).backward()


class _MaskedCritic(Critic):
    """Reuse the full first projection for all the single-column deletions."""

    def __init__(self, inputs, m, k, cfg, seed):
        super().__init__(inputs, m, k, True, cfg.hidden, seed)
        self.width = cfg.mask_batch_size
        self.protected = len(inputs.order) > m
        # A shared flag distinguishes masking from a measured zero or a NaN.
        # No column-specific offsets estimated from just a handful of masks.
        self.absent = nn.Parameter(torch.zeros(cfg.hidden))

    def _head(self, first):
        h = F.silu(first)
        h = h + F.silu(h @ self.w2[0] + self.b2[0])
        return 12 * torch.tanh((h @ self.w3[0] + self.b3[0]) / 12)

    def _singles(self, x, full, ix):
        # Subtract both coordinates (including any NaN flag) as one block.
        values = x[:, ix].transpose(0, 1)
        weights = self.w1[0].view(-1, 2, self.absent.numel())[ix]
        delta = self.absent - torch.bmm(values, weights)
        return self._head(full + delta)

    def forward(self, num, cat, drop):
        # Cancellation in full - contribution needs the same precision in both
        # matrix products, even under an outer mixed-precision training context.
        device = self.w1.device.type
        if device in ("cpu", "cuda"):
            with torch.autocast(device, enabled=False):
                return self._forward(num, cat, drop)
        return self._forward(num, cat, drop)

    def _forward(self, num, cat, drop):
        x = self.encode(num, cat)
        full = x.flatten(1) @ self.w1[0] + self.b1[0]
        if self.training:
            singles, halves, extra = drop
            ix = torch.as_tensor(singles, device=x.device)
            if extra:
                return self._singles(x, full, ix)
        parts = [self._head(full)[None]]
        if self.protected:
            z = x[:, self.m :].flatten(1) @ self.w1[0, 2 * self.m :] + self.b1[0]
            ref = self._head(z + self.absent)[None]
            parts.append(ref)
        else:
            z = self.b1[0]
            # The optimal score of a constant input is known exactly.
            if not self.training:
                parts.append(torch.zeros_like(parts[0]))
        if self.training:
            if len(singles):
                parts.append(self._singles(x, full, ix))
            if halves is not None:
                order = torch.as_tensor(halves, device=x.device)
                a = order[: self.m // 2]
                w = self.w1[0].view(-1, 2, self.absent.numel())
                contribution = x[:, a].flatten(1) @ w[a].flatten(0, 1)
                parts.append(self._head(z + contribution + self.absent)[None])
                parts.append(self._head(full - contribution + self.absent)[None])
        elif self.m == 1:
            parts.append(parts[1])
        else:
            lo, hi = drop
            for j in range(lo, hi, self.width):
                parts.append(self._singles(x, full, slice(j, min(hi, j + self.width))))
        return torch.cat(parts)


def _protected(d):
    """An external score replaces its source inputs for this method alone."""
    margin = external_margin(d)
    if margin is None:
        return d, "protected_inputs" if d.given else "joint_candidates"
    local = copy(d)
    local.frame = d.frame.copy(deep=False)
    key = "__mifsift_masked_margin__"
    while key in local.frame:
        key += "_"
    local.frame[key] = margin
    local.given = [key]
    return local, "external_margin"


def _validation(d, va, inputs, net, device, evidence):
    """Evaluate every deletion, keeping at most one block for bootstrap draws."""
    m = len(d.features)
    without = np.empty(m)
    # Bound returned logits for each minibatch. With inference enabled, also
    # bound the number of entire validation columns retained in host memory.
    width = max(1, 2**22 // (d.k * d.cfg.neural_batch_size))
    if d.infer:
        width = min(width, d.cfg.mask_batch_size)
    for lo in range(0, m, width):
        hi = min(m, lo + width)
        capture = [] if d.infer else None
        values = _estimate(d, va, inputs, net, device, drop=(lo, hi), capture=capture)
        full, ref = values[:2]
        without[lo:hi] = values[2:]
        if not d.given:
            ref = 0.0
            if m == 1:
                without[0] = 0.0
        if d.infer:
            logits = np.concatenate(capture, axis=1)
            del capture
            for j in range(lo, hi):
                reduced = None if m == 1 and not d.given else logits[2 + j - lo]
                evidence[j].append(neural_evidence(d, va, logits[0], reduced))
            del logits, reduced
    return full, ref, without


def masked_mine(d, plan):
    # Materialize a one-shot splitter on the original Data before _protected
    # makes a method-local copy with a different input schema.
    folds = d.folds
    d, conditioning = _protected(d)
    cfg, m = d.cfg, len(d.features)
    device = plan[0] if isinstance(plan, tuple) else plan
    runs = []
    evidence = [[] for _ in range(m)]
    for tr, va in folds:
        inputs = Inputs(d, tr, d.features + d.given)
        schedule = _Schedule(m, cfg, d.seed, bool(d.given))
        net = _MaskedCritic(inputs, m, d.k, cfg, d.seed).to(device)
        if isinstance(plan, tuple) and len(plan) > 1:
            net = _ParallelCritic(net, plan)
        _train(d, tr, inputs, net, False, device, masked_backward=schedule.backward)
        net.eval()
        hy = ent(np.bincount(d.y[va]))
        full, ref, without = _validation(d, va, inputs, net, device, evidence)
        runs.append((full, ref, without, hy, schedule.count))
    full, ref, without, hy, counts = (np.asarray(items) for items in zip(*runs))
    scores = (full[:, None] - without) / hy[:, None]
    rows = []
    for j, name in enumerate(d.features):
        s = scores[:, j]
        row = dict(
            feature=name,
            score=s.mean(),
            metric="masked_delta_over_hy",
            critic=full.mean(),
            reference_critic=without[:, j].mean(),
            masked_delta_nats=(full - without[:, j]).mean(),
            masked_joint_nats=(full - ref).mean(),
            target_entropy=hy.mean(),
            single_mask_steps=counts.mean(),
            training_loss=cfg.mine_loss,
            conditioning=conditioning,
            device=plan,
            folds=len(s),
            positive_folds=int((s > 1e-12).sum()),
            fold_std=s.std(ddof=1) if len(s) > 1 else np.nan,
            n_scored=sum(len(v) for _, v in folds),
        )
        if d.infer:
            row.update(combine(d, evidence[j], s, "neural"))
        rows.append(row)
    return rows
