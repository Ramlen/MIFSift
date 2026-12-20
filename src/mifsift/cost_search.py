"""Bounded, model-independent subset search with one-off shared resource costs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from math import inf, isfinite
from numbers import Integral, Real

import numpy as np


def _names(x, label):
    if isinstance(x, (str, bytes, set, frozenset, Mapping)):
        raise ValueError(f"{label} must be an ordered sequence of unique names")
    try:
        names = tuple(x)
        if len(set(names)) == len(names):
            return names
    except TypeError:
        pass
    raise ValueError(f"{label} must contain unique, hashable names")


def _number(x, label):
    if isinstance(x, (Real, Decimal)) and not isinstance(x, bool):
        try:
            v = float(x)
            if isfinite(v) and (label == "score" or v >= 0):
                return v
        except (OverflowError, ValueError):
            pass
    if label == "score":
        raise ValueError("score must return one finite real number")
    raise ValueError(f"{label} must be finite and non-negative")


def _positive(x, label):
    if isinstance(x, bool) or not isinstance(x, Integral) or x < 1:
        raise ValueError(f"{label} must be a positive integer")


def _mapping(x, label):
    if x is None:
        return {}
    if not isinstance(x, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return x


def _prices(x, label):
    # Add in decimal units so that 0.1 + 0.2 fits a budget of 0.3.
    return {k: Decimal(str(_number(v, label))) for k, v in _mapping(x, label).items()}


class CostModel:
    """Validate the full schema once and price any subset of its candidate columns."""

    def __init__(
        self,
        candidates,
        *,
        costs=None,
        resources=None,
        resource_costs=None,
        max_cost=None,
        conditional=(),
    ):
        self.candidates = _names(candidates, "candidates")
        given = _names(conditional, "conditional")
        known = set(self.candidates).union(given)
        if len(known) != len(self.candidates) + len(given):
            raise ValueError("conditional and candidates must be disjoint")
        prices = _prices(costs, "costs")
        if prices.keys() - known or (costs is not None and set(self.candidates) - prices.keys()):
            raise ValueError("costs must cover all candidates and contain only known features")
        self.max_cost = None if max_cost is None else _number(max_cost, "max_cost")
        self._prices = {c: prices.get(c, Decimal(1)) for c in self.candidates}
        self._shared = _prices(resource_costs, "resource_costs")
        dependencies = {}
        used = set()
        for c, names in _mapping(resources, "resources").items():
            if c not in known:
                raise ValueError(f"Unknown feature in resources: {c!r}")
            if isinstance(names, (str, Integral)):
                names = (names,)
            if isinstance(names, Mapping):
                raise ValueError("resources must map each feature to resource names")
            try:
                dependencies[c] = frozenset(names)
            except TypeError as exc:
                raise ValueError("resources must contain hashable resource names") from exc
            used.update(dependencies[c])
        if used != self._shared.keys():
            raise ValueError("resource_costs must match the resources used by features")
        paid = {r for c in given for r in dependencies.get(c, ())}
        self._required = {c: dependencies.get(c, frozenset()) - paid for c in self.candidates}

    def cost(self, names):
        """Additional cost, excluding any resource already paid for by conditional."""
        subset = _names(names, "features")
        try:
            resources = {r for c in subset for r in self._required[c]}
        except KeyError as exc:
            raise ValueError(f"Unknown candidate {exc}") from exc
        total = sum(self._prices[c] for c in subset) + sum(self._shared[r] for r in resources)
        if not isfinite(float(total)):
            raise ValueError("Total cost must be finite")
        return float(total)

    def feasible(self, names):
        total = self.cost(names)
        return self.max_cost is None or total <= self.max_cost


@dataclass(frozen=True)
class Trial:
    features: tuple
    score: float
    cost: float
    action: str


@dataclass(frozen=True)
class SearchResult:
    best: Trial
    trials: tuple[Trial, ...]
    frontier: tuple[Trial, ...]

    @property
    def features(self):
        return self.best.features


def _prefer(t):
    return t.score, -t.cost, -len(t.features)


def _frontier(trials):
    """Non-dominated on score and cost, retaining ties for distinct subsets."""
    best = -inf
    result = []
    for t in sorted(trials, key=lambda x: (x.cost, -x.score, len(x.features))):
        if t.score > best or (t.score == best and t.cost == result[-1].cost):
            result.append(t)
            best = t.score
    return tuple(result)


class _Space:
    def __init__(self, pool, pricing, score, budget, k, rng):
        self.pricing, self.score, self.rng = pricing, score, rng
        self.pool = tuple(c for c in pool if pricing.feasible((c,)))
        self.order = {c: i for i, c in enumerate(self.pool)}
        self.k = min(k, len(self.pool))
        self.left = budget
        self.visited = {}
        self.evaluate((), "baseline")

    def evaluate(self, names, action):
        key = tuple(sorted(names, key=self.order.__getitem__))
        if key in self.visited or not self.left or len(key) > self.k:
            return None
        cost = self.pricing.cost(key)
        if self.pricing.max_cost is not None and cost > self.pricing.max_cost:
            return None
        trial = Trial(key, _number(self.score(key), "score"), cost, action)
        self.visited[key] = trial
        if key:
            self.left -= 1
        return trial


def _stochastic(space):
    current = space.visited[()]
    for i in range(space.k):
        if not space.left:
            break
        options = [
            current.features + (c,)
            for c in space.pool
            if c not in current.features and space.pricing.feasible(current.features + (c,))
        ]
        if not options:
            break
        steps = space.k - i
        batch = (space.left + steps - 1) // steps
        if batch < len(options):
            # Reserve one slot for the strongest remaining screening candidate.
            indices = space.rng.choice(len(options) - 1, batch - 1, replace=False)
            options = [options[0]] + [options[j + 1] for j in indices]
        choices = [space.evaluate(option, "add") for option in options]
        improving = [t for t in choices if t.score > current.score]
        if not improving:
            break

        def density(t, base=current):
            extra = t.cost - base.cost
            ratio = (t.score - base.score) / extra if extra > 0 else inf
            return ratio, _prefer(t)

        current = max(improving, key=density)


def _offspring(space, archive):
    """Use an elite parent and an explorer so dominated singletons can still interact."""
    rng = space.rng
    child = set(archive[rng.integers(len(archive))].features)
    cross = rng.random() < 0.5
    if cross:
        other = tuple(space.visited)[rng.integers(len(space.visited))]
        child.update(c for c in other if rng.random() < 0.5)
    if child and (len(child) >= space.k or rng.random() < 0.35):
        ordered = sorted(child, key=space.order.__getitem__)
        child.remove(ordered[rng.integers(len(ordered))])
    if len(child) < space.k and (not child or rng.random() < 0.9):
        available = [c for c in space.pool if c not in child]
        child.add(available[rng.integers(len(available))])
    return child, "crossover" if cross else "mutation"


def _alternatives(space):
    # Deterministic escape from repeated mutations. Prune infeasible branches early.
    for c in space.pool:
        yield (c,)
    if space.k < 2:
        return
    pending = [((), 0)]
    while pending:
        prefix, start = pending.pop()
        for i in range(start, len(space.pool)):
            subset = prefix + (space.pool[i],)
            if space.pricing.feasible(subset):
                if prefix:
                    yield subset
                if len(subset) < space.k:
                    pending.append((subset, i + 1))


def _pareto(space):
    if not space.pool:
        return
    for c in space.pool[: max(1, space.left // 3)]:
        space.evaluate((c,), "seed")
    if not space.left:
        return
    prefix = ()
    for c in space.pool:
        if space.pricing.feasible(prefix + (c,)):
            prefix += (c,)
            if len(prefix) == space.k:
                break
    space.evaluate(prefix, "prefix")
    alternatives = _alternatives(space)
    while space.left:
        archive = _frontier(space.visited.values())
        for _ in range(16):
            names, action = _offspring(space, archive)
            if space.evaluate(names, action):
                break
        else:
            for names in alternatives:
                if space.evaluate(names, "restart"):
                    break
            else:
                return


def cost_search(
    candidates,
    score,
    *,
    strategy,
    top_k,
    costs=None,
    resources=None,
    resource_costs=None,
    max_cost=None,
    search_budget=64,
    random_state=42,
    conditional=(),
    pricing=None,
) -> SearchResult:
    """Maximize score(tuple_of_names). The empty reference is outside search_budget.

    Pass candidates in screening order. A prevalidated CostModel can be reused on
    subsets of the original schema. A strategy may stop before exhausting its budget.
    """
    if strategy not in ("stochastic", "pareto"):
        raise ValueError("strategy must be stochastic or pareto")
    _positive(top_k, "top_k")
    _positive(search_budget, "search_budget")
    if not callable(score):
        raise ValueError("score must be callable")
    pool = _names(candidates, "candidates")
    if pricing is None:
        pricing = CostModel(
            pool,
            costs=costs,
            resources=resources,
            resource_costs=resource_costs,
            max_cost=max_cost,
            conditional=conditional,
        )
    elif (
        not isinstance(pricing, CostModel)
        or any(v is not None for v in (costs, resources, resource_costs, max_cost))
        or _names(conditional, "conditional")
    ):
        raise ValueError("Pass pricing=CostModel(...) or individual cost parameters, not both")
    space = _Space(
        pool, pricing, score, int(search_budget), int(top_k), np.random.default_rng(random_state)
    )
    (_stochastic if strategy == "stochastic" else _pareto)(space)
    trials = tuple(space.visited.values())
    return SearchResult(max(trials, key=_prefer), trials, _frontier(trials))
