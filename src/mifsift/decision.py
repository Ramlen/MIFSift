"""Bounded operating-point selection on the automatic feature bank."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass
from itertools import zip_longest

import numpy as np
import pandas as pd

from .alerts import _count
from .auto_search import _metric, _paired_error, _periods
from .costs import _amount, decision_cost, optimize_cutoff
from .operating import _rate
from .pricing import pricing_model
from .redundancy import _auto_prune


@dataclass(frozen=True)
class OperatingPolicy:
    """Optional binary AutoSelector objective with empirical operating constraints.

    A string cost denotes a metadata column excluded from feature discovery.
    Rates refer to AutoSelector.positive_label_ (default last sorted class). The proxy cutoff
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
    _: KW_ONLY
    max_alerts: int | None = None
    max_alert_rate: float | None = None
    min_monetary_recall: float = 0.0
    feature_costs: Mapping | None = None
    feature_resources: Mapping | None = None
    resource_costs: Mapping | None = None
    generation_cost: float = 0.0
    max_feature_cost: float | None = None
    validation_periods: int = 1
    min_pass_fraction: float = 1.0

    def __post_init__(self):
        _rate(self.max_fpr, "max_fpr", endpoints=True)
        _rate(self.min_recall, "min_recall", endpoints=True)
        if not isinstance(self.protect_ap, (bool, np.bool_)):
            raise ValueError("protect_ap must be boolean")
        if not isinstance(self.objective, str) or self.objective not in (
            "recall",
            "cost",
            "monetary_recall",
        ):
            raise ValueError("objective must be 'recall', 'monetary_recall' or 'cost'")
        if self.max_alerts is not None:
            _count(self.max_alerts)
        if self.max_alert_rate is not None:
            _rate(self.max_alert_rate, "max_alert_rate", endpoints=True)
        _rate(self.min_monetary_recall, "min_monetary_recall", endpoints=True)
        if type(self.validation_periods) is not int or not 1 <= self.validation_periods <= 32:
            raise ValueError("validation_periods must be an integer in 1..32")
        if _rate(self.min_pass_fraction, "min_pass_fraction", endpoints=True) == 0:
            raise ValueError("min_pass_fraction must be positive")
        pricing_model(self)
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
        known = release[a + left]
        left = left[(known != np.iinfo(np.int64).min) & (known < probe.time[right[0]])]
    return left, right


def _pool(search, live, excluded, pricing=None):
    yield "incumbent", tuple(live)
    # Alternate compact challengers with AP finalists. Respect review exclusions.
    singles = (("single", (c,)) for c in search.shortlist)
    finalists = (
        (r["method"], r["features"])
        for r in sorted(search.trials, key=lambda r: (-r["score"], r["size"]))
    )
    alternatives = pricing.alternatives(search, live, excluded) if pricing is not None else ()
    for pair in zip_longest(alternatives, singles, finalists):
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
        self.price = 0.0
        self.periods = []
        self.audit_time = None

    def _args(self, idx):
        prices = {k: v[idx] if isinstance(v, np.ndarray) else v for k, v in self.prices.items()}
        if self.weights is not None:
            prices["sample_weight"] = self.weights[idx]
        return prices

    def _passes(self, row):
        p = self.policy
        return bool(
            row.status == "ok"
            and row.fpr <= p.max_fpr
            and row.recall >= p.min_recall
            and (p.max_alert_rate is None or row.alert_rate <= p.max_alert_rate)
            and (p.max_alerts is None or row.alerts <= p.max_alerts)
            and (
                (p.min_monetary_recall == 0 and p.objective != "monetary_recall")
                or row.monetary_recall >= p.min_monetary_recall
            )
        )

    def _check(self, y, score, threshold, rows, time, price, phase):
        """One pooled check plus prespecified contiguous periods. Keep full ties."""
        p = self.policy
        total = (
            decision_cost(y, score, threshold, feature_cost=price, **self._args(rows))
            .iloc[0]
            .copy()
        )
        splits = _periods(len(y), time, p.validation_periods)
        details = []
        for i, ix in enumerate(splits):
            record = (
                total
                if len(splits) == 1
                else decision_cost(
                    y[ix], score[ix], threshold, feature_cost=price, **self._args(rows[ix])
                ).iloc[0]
            )
            details.append(
                dict(phase=phase, period=i + 1, **record.to_dict(), passed=self._passes(record))
            )
        count = sum(row["passed"] for row in details)
        total["periods_checked"] = len(details)
        total["periods_passed"] = count
        total["pass_fraction"] = count / p.validation_periods
        # A missing class fails its block. Too few distinct timestamps cannot
        # stand in for the requested number of periods.
        total["feasible"] = bool(
            self._passes(total)
            and len(details) == p.validation_periods
            and total.pass_fraction >= p.min_pass_fraction
        )
        total.attrs["periods"] = details
        return total

    def _compare(self, y, score, left, right, size, *, price=0.0, time=None):
        """Calibrate on the earlier half. Inspect candidates only within tuning."""
        p = self.policy
        tested = set()
        best = None
        margins = [
            (r, p.max_alerts, p.max_alert_rate)
            for r in dict.fromkeys((p.max_fpr, p.max_fpr / 2, 0.0))
        ]
        if p.max_alerts is not None or p.max_alert_rate is not None:
            margins.append(
                (
                    p.max_fpr,
                    None if p.max_alerts is None else p.max_alerts // 2,
                    None if p.max_alert_rate is None else p.max_alert_rate / 2,
                )
            )
        for limit, alerts, rate in margins:
            cal = optimize_cutoff(
                y[left],
                score[left],
                max_fpr=limit,
                min_recall=p.min_recall,
                min_monetary_recall=p.min_monetary_recall,
                objective=p.objective,
                max_alerts=alerts,
                max_alert_rate=rate,
                feature_cost=price,
                **self._args(left + self.a),
            ).iloc[0]
            if np.isnan(cal.threshold):
                return None
            if cal.threshold in tested:
                continue
            tested.add(cal.threshold)
            check = self._check(
                y[right],
                score[right],
                cal.threshold,
                right + self.a,
                None if time is None else time[right],
                price,
                "validation",
            )
            eligible = bool(cal.feasible and check.feasible)
            if p.objective == "cost":
                key = (-check.mean_cost, check.recall)
            elif p.objective == "monetary_recall":
                key = (check.monetary_recall, check.recall, -check.mean_cost)
            else:
                key = (check.recall, -check.mean_cost)
            rank = (1, *key, -check.fpr, -size) if eligible else (0,)
            if best is None or rank > best[0]:
                best = (rank, cal, check, limit)
            if not cal.feasible and len(tested) == 1:
                break
        return best

    def select(
        self, search, live, excluded, effort, generation, release, split, budget, *, pricing=None
    ):
        probe = search.probe
        left, right = _windows(probe, release, split)
        y = probe.y[self.a :]
        valid = bool(live) and probe.valid and all(len(np.unique(y[g])) == 2 for g in (left, right))
        rows = []
        best = None
        seen = set()
        attempted = set()
        retained = set()
        p = self.policy
        winner = None
        for source, names in _pool(search, live, excluded, pricing):
            if len(seen) >= p.max_candidates:
                break
            key = frozenset(names)
            if key in attempted:
                continue
            attempted.add(key)
            if source != "incumbent" and 32 * self.n * len(names) > budget // 2:
                continue
            if pricing is not None and pricing.quote(names, source) is None:
                continue
            seen.add(key)
            reduction = _auto_prune(search, list(names), effort, generated=generation)
            chosen = tuple(reduction.loc[reduction.selected, "feature"])
            price = 0.0 if pricing is None else pricing.quote(chosen)
            if price is None:
                raise RuntimeError("Reducing the proposed set unexpectedly increased its cost")
            if winner is None:
                winner = list(names), reduction
                self.price = price
            if not valid or not chosen:
                if not rows:
                    break
                continue
            if frozenset(chosen) in retained:
                continue
            retained.add(frozenset(chosen))
            prediction = probe.predict(chosen)
            score = prediction[:, 1]
            weights = None if probe.eval_weight is None else probe.eval_weight[right]
            validation_ap = _metric(y[right], prediction[right], weights)
            compared = self._compare(
                y, score, left, right, len(chosen), price=price, time=probe.time
            )
            if compared is None:
                break
            rank, cal, check, limit = compared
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
                    calibration_alerts=cal.alerts,
                    calibration_alert_rate=cal.alert_rate,
                    alerts=check.alerts,
                    alert_rate=check.alert_rate,
                    feature_cost=price,
                    periods_checked=check.periods_checked,
                    periods_passed=check.periods_passed,
                    pass_fraction=check.pass_fraction,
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
                self.price = price
                self.periods = check.attrs["periods"]
                self.threshold = cal.threshold
                self.passed = eligible
                self.prediction = score.copy()
        if winner is None:
            if live:
                raise ValueError(
                    "No priced candidate fits max_feature_cost. Check feature_costs and the production budget"
                )
            winner = [], _auto_prune(search, [], effort, generated=generation)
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
                "calibration_alerts",
                "calibration_alert_rate",
                "alerts",
                "alert_rate",
                "feature_cost",
                "periods_checked",
                "periods_passed",
                "pass_fraction",
                "mean_cost",
                "validation_ap",
                "protected",
                "feasible",
                "winner",
            ],
        )
        self.trials.attrs.update(
            calibration_rows=len(left),
            validation_periods=p.validation_periods,
            min_pass_fraction=p.min_pass_fraction,
            max_alerts=p.max_alerts,
            max_alert_rate=p.max_alert_rate,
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
                    feature_cost=self.price,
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
        checked = self._check(
            truth,
            prediction[cut:, 1],
            self.threshold,
            np.arange(self.b, self.n),
            self.audit_time,
            self.price,
            "audit",
        )
        self.periods.extend(checked.attrs["periods"])
        self.result = pd.DataFrame([checked.to_dict()])
        feasible = bool(checked.feasible)
        self.result["tuning_feasible"] = self.passed
        if self.result.status.item() == "insufficient":
            return "insufficient_classes"
        if not self.passed:
            return "operating_infeasible"
        if not feasible:
            return "operating_drift"
        return None
