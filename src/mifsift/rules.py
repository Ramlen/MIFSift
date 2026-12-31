"""Frozen conjunctions from supervised search on a training sample."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .data import _names
from .devices import row_workers
from .discovery import DiscoveryScorer, target_proxy
from .input_checks import CheckedInputs, capture
from .rule_atoms import PackedBank, atoms, popcount
from .rule_search import search


def _positive(name, n):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"{name} must be a positive integer")


def _frame(x):
    if hasattr(x, "to_pandas") and not isinstance(x, pd.DataFrame):
        x = x.to_pandas()
    if not isinstance(x, pd.DataFrame):
        if np.ndim(x) != 2:
            raise ValueError("Expected two-dimensional data")
        x = pd.DataFrame(x, copy=False)
    if not x.columns.is_unique:
        raise ValueError("Expected unique column names")
    return x


def _discover(bank, scorer, groups, options):
    """Bound the expensive likelihood fits separately from the traversal."""
    candidates = {}
    counts = {}
    n_atoms = len(bank.items)
    syntax_cost = np.log(max(1, n_atoms))
    prob = scorer.prob
    curvature = None if prob is None else prob * (1 - prob)

    def evaluate(key):
        bits = bank.intersect(key)
        support = popcount(bits)
        if support < options.min_support:
            return -np.inf
        hits = popcount(bits & bank.target)
        if hits < options.min_positives:
            return -np.inf
        counts[key] = (support, hits)
        cost = len(key) * syntax_cost + np.log(options.max_depth)
        if prob is None and scorer.z is None:
            row = scorer.from_counts(support, hits, cost)
        else:
            mask = np.unpackbits(bits, count=bank.n).view(bool)
            if prob is not None:
                # A cheap, one-sided quadratic proxy. Never reported as a likelihood.
                g = max(0.0, hits - prob[mask].sum())
                h = curvature[mask].sum()
                return g * g / (2 * (h + scorer.cfg.l2))
            row = scorer.evaluate(mask, binary=True, complexity=cost)
        candidates[key] = row
        return row["score"]

    scores = search(
        groups,
        evaluate,
        bank.positive_atoms,
        strategy=options.search,
        budget=options.budget,
        max_depth=options.max_depth,
        beam_width=options.beam_width,
        random_state=options.random_state,
    )
    if prob is not None:
        keys = sorted(counts, key=lambda k: (-scores[k], len(k), k))
        limit = len(keys) if options.refine is None else max(options.refine, options.top_k)
        for key in keys[:limit]:
            mask = np.unpackbits(bank.intersect(key), count=bank.n).view(bool)
            row = scorer.evaluate(mask, binary=True)
            row["search_score"] = scores[key]
            candidates[key] = row
    return candidates, len(scores), len(counts)


def _rank(bank, candidates, scorer, options):
    taken, rows, locked = [], [], {}
    for key in sorted(candidates, key=lambda k: (-candidates[k]["score"], len(k), k)):
        rec = candidates[key]
        size, hit = rec["support"], rec["positives"]
        name = f"rule_{len(rows) + 1:04d}"
        predicates = tuple(bank.items[j] for j in key)
        reason = "selected"
        redundant = None
        if size == bank.n:
            reason = "constant"
        elif rec["score"] <= 0:
            reason = "below_threshold"
        elif len(locked) == options.top_k:
            reason = "outside_top_k"
        else:
            bits = bank.intersect(key)
            for prev, prev_size, prev_name in taken:
                # Bound Jaccard before touching a previous mask.
                if min(size, prev_size) < options.max_overlap * max(size, prev_size):
                    continue
                intersection = popcount(bits & bank.intersect(prev))
                if intersection >= options.max_overlap * (size + prev_size - intersection):
                    reason, redundant = "redundant", prev_name
                    break
        if reason == "selected":
            taken.append((key, size, name))
            locked[name] = predicates
        rows.append(
            dict(
                feature=name,
                rank=len(rows) + 1,
                kind="rule",
                method=scorer.method,
                description=" AND ".join(a.format() for a in predicates),
                source=tuple(a.column for a in predicates),
                depth=len(key),
                selected=reason == "selected",
                reason=reason,
                redundant_with=redundant,
                confidence=hit / size,
                lift=(hit / size) / scorer.rate,
                coverage=size / bank.n,
                **rec,
            )
        )
    columns = [
        "feature",
        "rank",
        "kind",
        "method",
        "description",
        "source",
        "depth",
        "score",
        "metric",
        "support",
        "positives",
        "observed",
        "expected",
        "coverage",
        "confidence",
        "lift",
        "selected",
        "reason",
        "redundant_with",
    ]
    return (pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)), locked


class RuleSelector(TransformerMixin, CheckedInputs, BaseEstimator):
    """Find interpretable conjunctions, freeze their thresholds and emit uint8 indicators.

    Only training data may be passed to fit. Scores rank discovery candidates,
    and are not post-selection p-values or estimates of future performance.
    """

    def __init__(
        self,
        features=None,
        *,
        conditional=None,
        categorical=None,
        baseline=None,
        baseline_kind="logit",
        positive_label=None,
        method="auto",
        search="hybrid",
        max_depth=3,
        budget=512,
        beam_width=12,
        bins=8,
        max_categories=16,
        top_k=10,
        min_support=10,
        min_positives=2,
        max_overlap=0.95,
        refine=64,
        memory_mb=128,
        device="auto",
        random_state=42,
        config=None,
    ):
        self.features = features
        self.conditional = conditional
        self.categorical = categorical
        self.baseline = baseline
        self.baseline_kind = baseline_kind
        self.positive_label = positive_label
        self.method = method
        self.search = search
        self.max_depth = max_depth
        self.budget = budget
        self.beam_width = beam_width
        self.bins = bins
        self.max_categories = max_categories
        self.top_k = top_k
        self.min_support = min_support
        self.min_positives = min_positives
        self.max_overlap = max_overlap
        self.refine = refine
        self.memory_mb = memory_mb
        self.device = device
        self.random_state = random_state
        self.config = config

    @row_workers
    def fit(self, X, y, *, baseline=None):
        """Learn rules from X and y. Prefer fit-time baseline for a row-aligned vector."""
        for key in list(vars(self)):
            if key.endswith("_"):
                delattr(self, key)
        for name in (
            "max_depth",
            "budget",
            "beam_width",
            "bins",
            "max_categories",
            "top_k",
            "min_support",
            "min_positives",
            "memory_mb",
        ):
            _positive(name, getattr(self, name))
        if self.refine is not None:
            _positive("refine", self.refine)
        if self.bins < 2 or self.bins > 254:
            raise ValueError("bins must be in [2,254]")
        if not 0 < self.max_overlap <= 1:
            raise ValueError("max_overlap must lie in (0,1]")
        if self.search not in ("beam", "rit", "mcts", "hybrid"):
            raise ValueError("search must be beam, rit, mcts or hybrid")
        if baseline is not None and self.baseline is not None:
            raise ValueError("Pass baseline only once")
        X = _frame(X)
        scorer = DiscoveryScorer(
            X,
            y,
            baseline=self.baseline if baseline is None else baseline,
            conditional=self.conditional,
            categorical=self.categorical,
            baseline_kind=self.baseline_kind,
            positive_label=self.positive_label,
            score=self.method,
            config=self.config,
            device=self.device,
            random_state=self.random_state,
        )
        names = scorer.data.features if self.features is None else _names(self.features)
        if (
            not names
            or len(set(names)) != len(names)
            or not set(names) <= set(scorer.data.features)
        ):
            raise ValueError(
                "Choose unique features disjoint from target, conditional and baseline"
            )
        available = []
        proxies = []
        for c in names:
            # Even when y is an unnamed vector, reject perfect copies and simple recodings.
            if target_proxy(X[c], scorer.y, numeric=c not in scorer.data.cats):
                proxies.append(c)
            else:
                available.append(c)
        predicates = atoms(scorer.data, available, self.bins, self.max_categories)
        ids = {name: i for i, name in enumerate(names)}
        groups = np.array([ids[item.column] for item in predicates], dtype=int)
        bank = PackedBank(predicates, X, scorer.y, scorer.prob, self.memory_mb)
        candidates, tested, supported = ({}, 0, 0)
        if predicates:
            candidates, tested, supported = _discover(bank, scorer, groups, self)
        report, locked = _rank(bank, candidates, scorer, self)
        report.attrs.update(
            n_evaluated=tested,
            n_supported=supported,
            n_atoms=len(predicates),
            target_proxies=proxies,
            search=self.search,
            mifsift=dict(
                n_rows=len(X), prevalence=scorer.rate, positive_label=scorer.data.labels[1]
            ),
        )
        self.report_ = report
        self.rules_ = locked
        needed = {atom.column for rule in locked.values() for atom in rule}
        self.required_features_ = [c for c in X if c in needed]
        self._input_profile_ = capture(X, self.required_features_, categorical=scorer.data.cats)
        self.selected_features_ = list(locked)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object).copy()
        return self

    def _validation_frame(self, X):
        check_is_fitted(self, "rules_")
        frame = _frame(X)
        if (
            not isinstance(X, pd.DataFrame)
            and not hasattr(X, "to_pandas")
            and frame.shape[1] != self.n_features_in_
        ):
            raise ValueError("Unnamed arrays must match the fitted number of columns")
        return frame

    def transform(self, X):
        """Apply selected predicates without looking at outcomes or recomputing quantiles."""
        frame = self._validation_frame(X)
        output = {}
        for name, rule in self.rules_.items():
            mask = np.ones(len(frame), dtype=bool)
            for atom in rule:
                if atom.column not in frame:
                    raise ValueError(f"Missing rule input: {atom.column!r}")
                mask &= atom.apply(frame)
            output[name] = mask.view(np.uint8)
        return pd.DataFrame(output, index=frame.index, copy=False)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "rules_")
        if input_features is not None and not np.array_equal(
            input_features, self.feature_names_in_
        ):
            raise ValueError("input_features must match feature_names_in_")
        return np.asarray(self.selected_features_, dtype=object)

    def to_sql(self):
        """Return {feature: ANSI SQL CASE expression} for finite scalars and SQL NULL."""
        check_is_fitted(self, "rules_")
        return {
            name: "CASE WHEN "
            + " AND ".join(a.format(sql=True) for a in rule)
            + " THEN 1 ELSE 0 END"
            for name, rule in self.rules_.items()
        }


def discover_rules(data, target, *, baseline=None, **options):
    """Fit a RuleSelector. See report_, transform, get_feature_names_out and to_sql."""
    return RuleSelector(**options).fit(data, target, baseline=baseline)
