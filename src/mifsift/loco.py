"""Leave-one-covariate-out importance by paired held-out refits."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .models import _aggregate, _contrast, _evaluate_predictions, _fit, external_margin
from .paired import model_evidence
from .permutation import _joint


class _ReducedColumns:
    """Let _fit gather rows and retained columns together, without a second full design."""

    def __init__(self, x, span):
        self.x = x
        self.columns = np.delete(np.arange(x.shape[1]), span)
        self.shape = (len(x), len(self.columns))

    def __getitem__(self, rows):
        return self.x[np.ix_(rows, self.columns)]


def _without(x, mask, span):
    """Drop the entire source column, including dummy and missingness indicators."""
    if span.start == 0:
        return x[:, span.stop :], mask[span.stop :]
    if span.stop == x.shape[1]:
        return x[:, : span.start], mask[: span.start]
    return _ReducedColumns(x, span), mask[: span.start] + mask[span.stop :]


def loco(d, metric):
    """Compare a full fit to each reduced fit on the same validation rows."""
    kind = d.cfg.loco_model
    margin = external_margin(d)
    source = (
        "external_calibrated" if margin is not None else "fold_model" if d.given else "fold_prior"
    )
    results = defaultdict(list)
    for tr, va in d.folds:
        base, x, mask, spans, choices = _joint(d, tr, margin, kind=kind)
        truth = d.y[va]
        _, p0 = _fit(d, tr, va, base, kind, predict_train=False)
        del base
        _, pred = _fit(d, tr, va, (x, mask), kind, predict_train=False)
        reference = _evaluate_predictions(d, va, truth, p0)
        full = _evaluate_predictions(d, va, truth, pred)
        for col in d.features:
            span = spans[col]
            if len(d.features) == 1:
                # The protected-only fit is already the requested reduced model.
                reduced, without = p0, reference
            else:
                _, reduced = _fit(d, tr, va, _without(x, mask, span), kind, predict_train=False)
                without = _evaluate_predictions(d, va, truth, reduced)
            row = _contrast(d, without, full, original=reference)
            row["encoded_columns"] = span.stop - span.start
            if col in choices:
                row["_encoder"] = choices[col]
            if d.infer:
                row["_evidence"] = model_evidence(d, va, [reduced], pred, {metric})
            results[col].append(row)
        del x, p0, pred, reduced
    rows = _aggregate(d, results, "cpu", "leave_one_covariate_out", metric, source)
    for row in rows:
        row["loco_model"] = kind
    return rows
