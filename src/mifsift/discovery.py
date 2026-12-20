"""Shared training-only scores for generated predicates and history features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from .backend import tables
from .data import Config, Data
from .devices import resolve
from .information import expected, info, joint
from .normalization import denominator, divide, metric_name, report_fields


def target_proxy(s, y, *, numeric=False):
    """Catch binary recodings and masks that perfectly reveal the training label."""
    if numeric:
        values = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        missing = ~np.isfinite(values)
    else:
        missing = s.isna().to_numpy()
    if missing.any() and (np.array_equal(missing, y) or np.array_equal(missing, 1 - y)):
        return True
    if s.iloc[:64].nunique(dropna=False) > 2:
        return False
    codes, levels = pd.factorize(s, use_na_sentinel=False)
    return len(levels) == 2 and (np.array_equal(codes, y) or np.array_equal(codes, 1 - y))


def odds_scan(probabilities, observed):
    """Maximized one-sided Bernoulli log likelihood ratio, in nats.

    The score is a concave function of the additional log odds. Its derivative
    decreases from observed - sum(p) to observed - n. Handle the two boundary
    optima explicitly, including the supremum at infinite log odds.
    """
    p = probabilities
    if observed <= p.sum():
        return 0.0, 0.0
    if observed == len(p):
        return float(-np.log(p).sum()), np.inf

    def derivative(t):
        return observed - np.sum(p / (p + (1 - p) * np.exp(-t)))

    # p has been clipped to [1e-12, 1-1e-12].
    t = brentq(derivative, 0.0, 80.0, xtol=1e-9)
    gain = observed * t - np.log1p(np.expm1(t) * p).sum()
    return max(0.0, float(gain)), float(t)


class DiscoveryScorer:
    """Evaluate one candidate at a time without retaining its row values."""

    def __init__(
        self,
        X,
        y,
        *,
        baseline=None,
        baseline_kind="logit",
        conditional=None,
        positive_label=None,
        score="auto",
        config=None,
        device="auto",
        categorical=None,
        random_state=42,
    ):
        if score not in ("auto", "mi", "mdl", "bias_scan"):
            raise ValueError("Choose score from auto, mi, mdl, bias_scan")
        if hasattr(baseline, "predict"):
            raise ValueError("Discovery expects held-out baseline scores, not a fitted model")
        self.method = ("mi" if baseline is None else "bias_scan") if score == "auto" else score
        if self.method == "bias_scan" and baseline is None:
            raise ValueError("bias_scan requires baseline scores")
        if config is not None and not isinstance(config, Config):
            raise ValueError("config must be a Config")
        self.cfg = config or Config()
        d = self.data = Data(
            X,
            y,
            None,
            conditional,
            categorical,
            positive_label,
            3,
            None,
            baseline,
            baseline_kind,
            device,
            random_state,
            self.cfg,
        )
        if d.k != 2:
            raise ValueError("Discovery requires a binary target")
        self.reserved = set(d.frame.columns) - set(d.features)
        self.y = d.y
        self.n = len(self.y)
        self.count = int(self.y.sum())
        self.rate = self.count / self.n
        self.device = resolve(device)
        d.bin_device = self.device
        self.z = None
        self.prob = None
        self.scope = "marginal"
        if self.method == "bias_scan":
            self.prob = expit(d.base_margin).clip(1e-12, 1 - 1e-12)
            self.scope = "frozen_baseline"
        elif d.given and self.cfg.conditioning != "risk":
            self.z = joint(d)
            if self.z is None:
                raise ValueError("Too many conditional groups. Reduce bins or supply a risk score")
            self.scope = "joint_bins"
        elif d.base_margin is not None:
            self.z = d.cut(d.base_margin)
            self.scope = "external_risk_bins"
        elif self.cfg.conditioning == "risk":
            raise ValueError("Risk conditioning in discovery needs baseline scores")

    def from_counts(self, support, positives, complexity=0.0):
        """Fast path for packed binary masks with no conditioning strata."""
        a = np.array(
            [
                [
                    [
                        [self.n - self.count - support + positives, self.count - positives],
                        [support - positives, positives],
                    ]
                ]
            ],
            dtype=np.int64,
        )
        return self._information(a, support, positives, support * self.rate, complexity)

    def _information(self, a, support, positives, predicted, complexity):
        mi, hx, hy = (float(v[0]) for v in info(a))
        rec = dict(mi=mi, target_entropy=hy, feature_entropy=hx)
        if self.method == "mdl":
            # Two-part approximation: population log-likelihood gain, BIC cost
            # for the extra Bernoulli parameters and a code for the expression.
            cells = (a[0].sum(axis=2) > 0).sum(axis=1)
            df = int(np.maximum(cells - 1, 0).sum())
            penalty = 0.5 * df * np.log(self.n) + complexity
            rec.update(score=mi * self.n - penalty, metric="mdl_gain_nats", penalty=penalty)
        else:
            bias = float(expected(a)[0]) if self.cfg.bias_correction else 0.0
            gain = mi - bias
            rec.update(
                score=divide(gain, denominator(self.cfg.mi_normalization, hx, hy)),
                metric=metric_name(self.cfg),
                null_mi=bias,
                **report_fields(self.cfg, gain, hx, hy),
            )
        return dict(
            **rec,
            support=support,
            positives=positives,
            observed=positives,
            expected=predicted,
            conditioning=self.scope,
        )

    def _scan(self, codes, binary, support, positives):
        # Presence (1) is the alternative of a binary rule. For continuous
        # features, consider each finite bin as a possible risk subgroup.
        candidates = [1] if binary else np.unique(codes[codes > 0])
        best = None
        for code in candidates:
            mask = codes == code
            observed = int(self.y[mask].sum())
            p = self.prob[mask]
            score, shift = odds_scan(p, observed)
            if best is None or score > best["score"]:
                best = dict(
                    score=score,
                    log_odds_shift=shift,
                    observed=observed,
                    expected=float(p.sum()),
                    scan_support=len(p),
                    scan_bin=int(code),
                )
        if best is None:
            best = dict(
                score=0.0,
                log_odds_shift=0.0,
                observed=0,
                expected=0.0,
                scan_support=0,
                scan_bin=None,
            )
        return dict(
            **best,
            metric="bias_scan_nats",
            mi=np.nan,
            support=support,
            positives=positives,
            conditioning=self.scope,
        )

    def evaluate(self, x, binary=False, complexity=0.0):
        x = np.asarray(x)
        if x.ndim != 1 or len(x) != self.n:
            raise ValueError("Discovery candidate must match training rows")
        if binary:
            codes = x.astype(np.uint8, copy=False)
            keep = codes != 0
        else:
            codes = self.data.cut(x)
            keep = np.isfinite(x)
        support = int(np.count_nonzero(keep))
        positives = int(self.y[keep].sum())
        if self.method == "bias_scan":
            return self._scan(codes, binary, support, positives)
        if binary and self.z is None:
            return self.from_counts(support, positives, complexity)
        a = tables([codes], self.y, 2, self.cfg, self.device, self.z)
        margins = a[0].sum(axis=1)
        rates = margins[:, 1] / margins.sum(axis=1).clip(min=1)
        predicted = float(a[0, :, 1:].sum(axis=(1, 2)) @ rates)
        return self._information(a, support, positives, predicted, complexity)
