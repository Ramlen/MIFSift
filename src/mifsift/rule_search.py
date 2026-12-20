"""Bounded search over conjunctions. The caller owns the rows and all scoring."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import combinations
from math import ceil, inf, log, sqrt

import numpy as np

_Key = tuple[int, ...]


class _Space:
    """One ledger shared by all proposals, including rejected intersections."""

    def __init__(self, groups, evaluate, budget, max_depth, rng):
        self.groups = groups.tolist()
        self.depth = min(max_depth, len(set(self.groups)))
        self.evaluate = evaluate
        self.budget = budget
        self.rng = rng
        self.order = rng.permutation(len(groups)).tolist()
        self.scores: dict[_Key, float] = {}
        self.low = self.high = 0.0
        self.has_rejections = False

    def blocked(self, key):
        # Insufficient support is hereditary. Negative gains are not.
        # Avoid an exponential enumeration if called on unusually deep rules.
        sizes = range(1, len(key)) if len(key) <= 6 else (1, len(key) - 1)
        return any(
            self.scores.get(part) == -inf for size in sizes for part in combinations(key, size)
        )

    def score(self, key):
        if key in self.scores:
            return self.scores[key]
        if len(self.scores) >= self.budget or (self.has_rejections and self.blocked(key)):
            return -inf
        value = float(self.evaluate(key))
        self.scores[key] = value
        if value == -inf:
            self.has_rejections = True
        else:
            self.low = min(self.low, value)
            self.high = max(self.high, value)
        return value


def _extensions(space, beam):
    fields = [{space.groups[i] for i in key} for key in beam]
    for atom in space.order:
        for parent, used in zip(beam, fields):
            if space.groups[atom] not in used:
                yield tuple(sorted((*parent, atom)))


def _beam(space, width):
    """Expand promising prefixes round-robin, reserving calls for deeper levels."""
    beam = [()]
    for depth in range(1, space.depth + 1):
        left = space.budget - len(space.scores)
        if not beam or left <= 0:
            break
        quota = ceil(left / (space.depth - depth + 1))
        if depth == 1:
            quota = max(quota, left // 2)
        stop = len(space.scores) + quota
        candidates = []
        for key in _extensions(space, beam):
            if key not in space.scores and space.score(key) != -inf:
                candidates.append(key)
            if len(space.scores) == space.budget or (len(space.scores) >= stop and candidates):
                break
        candidates.sort(key=space.scores.get, reverse=True)
        beam = candidates[:width]
        if depth == 1:
            # Stable sort preserves random tie breaking, even for unseen atoms.
            space.order.sort(key=lambda i: space.scores.get((i,), -inf), reverse=True)


def _project(space, atoms, prefix=()):
    """Random projection onto distinct fields, without enumerating their products."""
    used = {space.groups[i] for i in prefix}
    result = list(prefix)
    for i in space.rng.permutation(len(atoms)):
        atom = int(atoms[i])
        group = space.groups[atom]
        if group not in used:
            result.append(atom)
            used.add(group)
            if len(result) == space.depth:
                break
    return result


def _rit(space, draw, limit):
    """Depth-first binary intersection trees with a bounded no-progress guard."""
    # The number of rows intersected need not equal the target conjunction length.
    levels = min(10, max(2, len(space.order).bit_length()))
    stale = 0
    stack = []
    while len(space.scores) < limit and stale < 128:
        if not stack:
            stack.append((draw(space.rng), 0))
        parent, depth = stack.pop()
        for _ in range(2):
            active = np.intersect1d(parent, draw(space.rng), assume_unique=True)
            before = len(space.scores)
            if active.size:
                projected = _project(space, active)
                # Sample the width of large projections. Retain small
                # intersections as a whole and also examine their subrules.
                if active.size > space.depth:
                    projected = projected[: space.rng.integers(1, len(projected) + 1)]
                while projected:
                    space.score(tuple(sorted(projected)))
                    if len(space.scores) == limit:
                        return
                    if active.size > space.depth:
                        break
                    projected.pop()
                if 1 < active.size < parent.size and depth + 1 < levels:
                    stack.append((active, depth + 1))
            stale = stale + 1 if len(space.scores) == before else 0


@dataclass(slots=True)
class _Node:
    key: _Key
    cursor: int
    children: list[_Node] = field(default_factory=list)
    visits: int = 0
    valid: int = 0
    total: float = 0.0
    best: float = -inf

    def record(self, value):
        self.visits += 1
        if value != -inf:
            self.valid += 1
            self.total += value
            self.best = max(self.best, value)

    def uct(self, low, span, bonus):
        # Normalize at comparison time: scores may be fractions or sample totals.
        # A peak term keeps an infrequent strong interaction worth revisiting.
        reward = 0.0
        if self.valid and span:
            mean = (self.total - self.valid * low) / self.visits
            reward = 0.5 * (mean + (self.best - low)) / span
        return reward + bonus / sqrt(self.visits)


def _expand(space, node):
    """Use one global permutation so every conjunction has just one tree path."""
    used = {space.groups[i] for i in node.key}
    while node.cursor < len(space.order):
        atom = space.order[node.cursor]
        node.cursor += 1
        if space.groups[atom] in used:
            continue
        key = tuple(sorted((*node.key, atom)))
        value = space.score(key)
        if value == -inf and key not in space.scores:
            continue
        if value != -inf and len(key) < space.depth and node.cursor < len(space.order):
            child = _Node(key, node.cursor)
            node.children.append(child)
            return child, value
        return None, value
    return None, None


def _mcts(space):
    """UCT with progressive widening, one expansion and one random completion."""
    # Warm start from RIT: prioritize atoms in the best surviving interactions.
    prior = {}
    for key, value in space.scores.items():
        for atom in key:
            prior[atom] = max(prior.get(atom, -inf), value)
    space.order.sort(key=lambda i: prior.get(i, -inf), reverse=True)
    root = _Node((), 0)
    while len(space.scores) < space.budget:
        path = [root]
        while path:
            node = path[-1]
            if len(node.children) < 1 + 2 * sqrt(node.visits):
                child, value = _expand(space, node)
                if value is not None:
                    if child is not None and len(space.scores) < space.budget:
                        path.append(child)
                        tail = space.order[child.cursor :]
                        rule = _project(space, tail, child.key)
                        if len(rule) > len(child.key):
                            value = max(value, space.score(tuple(sorted(rule))))
                    for visited in path:
                        visited.record(value)
                    break
            if not node.children:
                # The subtree has been exhausted. Never retry a cached terminal.
                path.pop()
                if path:
                    path[-1].children.remove(node)
                continue
            bonus = sqrt(2 * log(node.visits))
            span = space.high - space.low
            path.append(max(node.children, key=lambda x: x.uct(space.low, span, bonus)))
        if not path:
            break


def search(
    groups: np.ndarray,
    evaluate: Callable[[_Key], float],
    positive_atoms: Callable[[np.random.Generator], np.ndarray],
    *,
    strategy: str,
    budget: int,
    max_depth: int,
    beam_width: int,
    random_state: int,
) -> dict[_Key, float]:
    """Return unique sorted keys in evaluation order, including failed supports."""
    space = _Space(groups, evaluate, budget, max_depth, np.random.default_rng(random_state))
    if strategy not in ("beam", "rit", "mcts", "hybrid"):
        raise ValueError(f"Unknown rule search strategy: {strategy!r}")
    if not space.depth or budget <= 0:
        return space.scores
    if strategy == "beam":
        _beam(space, beam_width)
    if strategy in ("rit", "hybrid"):
        limit = budget if strategy == "rit" else 2 * budget // 5
        _rit(space, positive_atoms, limit)
    if strategy in ("mcts", "hybrid"):
        _mcts(space)
    return space.scores
