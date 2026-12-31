"""Translate a deployed feature set into incremental, deduplicated input charges."""

from __future__ import annotations

from decimal import Decimal
from math import isfinite

import pandas as pd

from .auto_families import _dependencies
from .cost_search import CostModel, _mapping, _number


def pricing_model(policy):
    costs = _mapping(policy.feature_costs, "feature_costs")
    resources = _mapping(policy.feature_resources, "feature_resources")
    if policy.feature_costs is None:
        costs = dict.fromkeys(resources, 0.0)
    _number(policy.generation_cost, "generation_cost")
    if policy.max_feature_cost is not None:
        _number(policy.max_feature_cost, "max_feature_cost")
        if not (costs or policy.generation_cost):
            raise ValueError("max_feature_cost needs feature_costs, resources or generation_cost")
    model = CostModel(
        list(costs),
        costs=costs,
        resources=resources,
        resource_costs=policy.resource_costs,
        max_cost=policy.max_feature_cost,
    )
    return model


class ProductionPrices:
    """Inputs, shared resources and consumed derived columns are paid once per case."""

    def __init__(self, policy, columns, origins, operators, builder_sources):
        self.model = pricing_model(policy)
        self.known = set(self.model.candidates)
        self.explicit = policy.feature_costs is not None
        self.unit = Decimal(str(float(policy.generation_cost)))
        self.limit = policy.max_feature_cost
        self.origins = origins
        self.operators = operators
        self.builders = builder_sources or {}
        self.enabled = bool(self.known or self.unit or self.explicit)
        valid = set(columns) - set(self.builders)
        for cols in self.builders.values():
            valid.update(cols)
        if self.known - valid:
            raise ValueError(
                "feature_costs and feature_resources must reference original input columns"
            )
        self.records = []

    def _dependencies(self, names):
        inputs, computed = {}, {}
        for c in names:
            family = self.origins[c]
            if family == "input":
                upstream = [c]
            else:
                computed[c] = None
                upstream = _dependencies(c, self.operators[family])
            for name in upstream:
                if name in self.builders:
                    computed[name] = None
                    inputs.update(dict.fromkeys(self.builders[name]))
                else:
                    inputs[name] = None
        return inputs, computed

    def quote(self, names, source=None):
        if not self.enabled:
            return 0.0
        inputs, computed = self._dependencies(names)
        missing = tuple(c for c in inputs if c not in self.known) if self.explicit else ()
        if missing:
            total = float("nan")
            status = "unpriced"
        else:
            amount = self.model.cost([c for c in inputs if c in self.known])
            total = float(Decimal(str(amount)) + len(computed) * self.unit)
            if not isfinite(total):
                raise ValueError("Combined feature cost must be finite")
            status = "over_budget" if self.limit is not None and total > self.limit else "ok"
        if source is not None:
            self.records.append(
                dict(
                    source=source,
                    features=tuple(names),
                    inputs=tuple(inputs),
                    computed=tuple(computed),
                    unpriced=missing,
                    feature_cost=total,
                    status=status,
                )
            )
        return total if status == "ok" else None

    def alternatives(self, search, live, excluded):
        """Try affordable subsets before discarding an expensive incumbent."""
        if not self.enabled or not live:
            return
        subset = []
        for c in live:
            if self.quote(subset + [c]) is not None:
                subset.append(c)
        if subset and len(subset) < len(live):
            yield "within_budget", tuple(subset)
        ordered = dict.fromkeys([*live, *search.shortlist, *search.values])
        prices = {}
        for c in ordered:
            if c in excluded or c not in self.origins or c not in search.values:
                continue
            cost = self.quote([c])
            if cost is not None:
                prices[c] = cost
        if not prices:
            return
        cheapest = min(prices, key=prices.get)
        yield "low_cost", (cheapest,)
        # Keep a diversity of choices, including cheaper raw signals that
        # could have been crowded out of the statistical shortlist.
        for c in prices:
            yield "priced_single", (c,)

    def report(self):
        return pd.DataFrame(
            self.records,
            columns=[
                "source",
                "features",
                "inputs",
                "computed",
                "unpriced",
                "feature_cost",
                "status",
            ],
        )
