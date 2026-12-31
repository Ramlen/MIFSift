"""Bounded operating-point selection on the automatic feature bank."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import zip_longest

import numpy as np
import pandas as pd

from .auto_search import _metric, _paired_error, _periods
from .costs import _amount, decision_cost, optimize_cutoff
from .operating import _rate
from .redundancy import _auto_prune


@dataclass(frozen=True)
class OperatingPolicy:
    """Optional binary AutoSelector objective with empirical operating constraints.

    A string cost denotes a metadata column excluded from feature discovery.
    Rates refer to the second of the sorted training classes. The proxy cutoff
    belongs to its frozen discovery model. Calibrate a downstream model afresh.
    """

    max_fpr: float
    min_recall: float = 0.0
    objective: str = "recall"
    fp_cost: float | str = 0.0
    fn_cost: float | str = 1.0
    review_cost: float | str = 0.0
    max_candidates: int = 8
    protect_ap: bool = True

    def __post_init__(self):
        _rate(self.max_fpr, "max_fpr", endpoints=True)
        _rate(self.min_recall, "min_recall", endpoints=True)
        if not isinstance(self.protect_ap, (bool, np.bool_)):
            raise ValueError("protect_ap must be boolean")
        if not isinstance(self.objective, str) or self.objective not in ("recall", "cost"):
            raise ValueError("objective must be 'recall' or 'cost'")
        if type(self.max_candidates) is not int or not 1 <= self.max_candidates <= 64:
            raise ValueError("max_candidates must be an integer in 1..64")
        for name, value in self._prices().items():
            if isinstance(value, str) and value:
                continue
            if np.ndim(value) != 0:
                raise ValueError(f"{name} requires a scalar or column name")
            _amount(value, 1, name)

    def _prices(self):
        return dict(fp_cost=self.fp_cost, fn_cost=self.fn_cost, review_cost=self.review_cost)

    def _columns(self):
        return list(dict.fromkeys(v for v in self._prices().values() if isinstance(v, str)))


def _windows(probe, release, split):
    """Make two ordered tuning blocks, purging immature labels and shared units."""
    a = probe.start
    n = len(probe.y) - a
    empty = np.empty(0, dtype=int)
    parts = _periods(n, probe.time, 2) if n >= 2 else []
    if len(parts) != 2:
        return empty, empty
    left, right = parts
    if split is not None:
        tune = split[1]
        mature = split.training(tune[left], tune[right], stage="operating_calibration")
        left = left[np.isin(tune[left], mature)]
    elif release is not None:
        left = left[release[a + left] < probe.time[right[0]]]
    return left, right


def _pool(search, live, excluded):
    yield "incumbent", tuple(live)
    # Alternate compact challengers with AP finalists. Respect review exclusions.
    singles = (("single", (c,)) for c in search.shortlist)
    finalists = (
        (r["method"], r["features"])
        for r in sorted(search.trials, key=lambda r: (-r["score"], r["size"]))
    )
    for pair in zip_longest(singles, finalists):
        for item in pair:
            if item is not None and not excluded.intersection(item[1]):
                yield item


def _protect_ranking(reference, other, probe, right, prediction, baseline):
    """Keep a feasible incumbent if only fewer alerts favor a fragile switch."""
    if not (reference["feasible"] and other["feasible"]):
        return False
    if (
        other["recall"] > reference["recall"]
        or other["monetary_recall"] > reference["monetary_recall"]
    ):
        return False
    delta = reference["validation_ap"] - other["validation_ap"]
    if delta <= 0:
        return False
    time = None if probe.time is None else probe.time[right]
    weights = None if probe.eval_weight is None else probe.eval_weight[right]
    se = _paired_error(probe.y[probe.start + right], prediction[right], baseline, time, weights)
    return not np.isfinite(se) or delta > se


class _Contest:
    """Ephemeral. Never attach observation-level costs or audit predictions to the selector."""

    def __init__(self, policy, source, sample):
        self.policy = policy
        self.a, self.b = sample.a, sample.b
        self.weights = sample.weights
        self.n = len(sample.rows)
        positions = sample.positions[sample.rows]
        self.prices = {}
        for name, value in policy._prices().items():
            if isinstance(value, str):
                value = _amount(source[value].iloc[positions], self.n, name)
            self.prices[name] = value if np.ndim(value) else float(value)
        self.threshold = np.nan
        self.passed = False
        self.prediction = None

    def _args(self, idx):
        prices = {k: v[idx] if isinstance(v, np.ndarray) else v for k, v in self.prices.items()}
        if self.weights is not None:
            prices["sample_weight"] = self.weights[idx]
        return prices

    def _passes(self, row):
        return bool(
            row.status == "ok"
            and row.fpr <= self.policy.max_fpr
            and row.recall >= self.policy.min_recall
        )

    def _compare(self, y, score, left, right, size):
        """Check pre-specified margins on the second half of tuning."""
        p = self.policy
        tested = set()
        # If no threshold passes, retain the original AP proposal and the
        # first calibration result, marked provisional.
        best = None
        for limit in dict.fromkeys((p.max_fpr, p.max_fpr / 2, 0.0)):
            cal = optimize_cutoff(
                y[left],
                score[left],
                max_fpr=limit,
                min_recall=p.min_recall,
                objective=p.objective,
                **self._args(left + self.a),
            ).iloc[0]
            if cal.threshold in tested:
                continue
            tested.add(cal.threshold)
            check = decision_cost(
                y[right], score[right], cal.threshold, **self._args(right + self.a)
            ).iloc[0]
            eligible = bool(cal.feasible and self._passes(check))
            key = (check.recall, -check.mean_cost)
            if p.objective == "cost":
                key = key[::-1]
            rank = (1, *key, -check.fpr, -size) if eligible else (0,)
            if best is None or rank > best[0]:
                best = (rank, cal, check, limit)
            if not cal.feasible:
                break
        return best

    def select(self, search, live, excluded, effort, generation, release, split, budget):
        probe = search.probe
        left, right = _windows(probe, release, split)
        y = probe.y[self.a :]
        valid = bool(live) and probe.valid and all(len(np.unique(y[g])) == 2 for g in (left, right))
        rows = []
        best = None
        seen = set()
        retained = set()
        p = self.policy
        for source, names in _pool(search, live, excluded):
            if len(seen) >= p.max_candidates:
                break
            if frozenset(names) in seen:
                continue
            if source != "incumbent" and 32 * self.n * len(names) > budget // 2:
                continue
            seen.add(frozenset(names))
            reduction = _auto_prune(search, list(names), effort, generated=generation)
            chosen = tuple(reduction.loc[reduction.selected, "feature"])
            if not valid or not chosen:
                if not rows:
                    winner = list(names), reduction
                    break
                continue
            if frozenset(chosen) in retained:
                continue
            retained.add(frozenset(chosen))
            prediction = probe.predict(chosen)
            score = prediction[:, 1]
            weights = None if probe.eval_weight is None else probe.eval_weight[right]
            validation_ap = _metric(y[right], prediction[right], weights)
            rank, cal, check, limit = self._compare(y, score, left, right, len(chosen))
            eligible = bool(rank[0])
            rows.append(
                dict(
                    source=source,
                    features=chosen,
                    calibration_limit=limit,
                    threshold=cal.threshold,
                    calibration_fpr=cal.fpr,
                    calibration_recall=cal.recall,
                    fpr=check.fpr,
                    recall=check.recall,
                    monetary_recall=check.monetary_recall,
                    mean_cost=check.mean_cost,
                    validation_ap=validation_ap,
                    protected=False,
                    feasible=eligible,
                    winner=False,
                )
            )
            if len(rows) == 1:
                baseline = prediction[right]
            elif p.protect_ap and _protect_ranking(
                rows[0], rows[-1], probe, right, prediction, baseline
            ):
                rows[-1]["protected"] = True
                continue
            if best is None or rank > best:
                best = rank
                winner = list(names), reduction
                index = len(rows) - 1
                self.threshold = cal.threshold
                self.passed = eligible
                self.prediction = score.copy()
        if rows:
            rows[index]["winner"] = True
        self.trials = pd.DataFrame(
            rows,
            columns=[
                "source",
                "features",
                "calibration_limit",
                "threshold",
                "calibration_fpr",
                "calibration_recall",
                "fpr",
                "recall",
                "monetary_recall",
                "mean_cost",
                "validation_ap",
                "protected",
                "feasible",
                "winner",
            ],
        )
        self.trials.attrs.update(
            calibration_rows=len(left),
            validation_rows=len(right),
            purged=self.b - self.a - len(left) - len(right),
            status="ok" if self.passed else "infeasible" if rows else "insufficient",
        )
        return winner

    def audit(self, truth, prediction):
        """Check the locked proxy, including exact replay of its tuning predictions."""
        self.result = pd.DataFrame(
            [
                dict(
                    status="insufficient",
                    threshold=self.threshold,
                    rows=len(truth),
                    tp=np.nan,
                    fp=np.nan,
                    tn=np.nan,
                    fn=np.nan,
                    total_cost=np.nan,
                    cost_if_silent=np.nan,
                    savings=np.nan,
                    fpr=np.nan,
                    recall=np.nan,
                    monetary_recall=np.nan,
                    mean_cost=np.nan,
                    feasible=False,
                    tuning_feasible=self.passed,
                )
            ]
        )
        if self.prediction is None:
            return "operating_insufficient"
        if prediction is None or not len(truth):
            return "insufficient_classes"
        cut = self.b - self.a
        if not np.array_equal(prediction[:cut, 1], self.prediction):
            raise RuntimeError("Frozen operating model did not reproduce its tuning scores")
        self.result = decision_cost(
            truth, prediction[cut:, 1], self.threshold, **self._args(slice(self.b, None))
        )
        feasible = self._passes(self.result.iloc[0])
        self.result["feasible"] = feasible
        self.result["tuning_feasible"] = self.passed
        if self.result.status.item() == "insufficient":
            return "insufficient_classes"
        if not self.passed:
            return "operating_infeasible"
        if not feasible:
            return "operating_drift"
        return None
