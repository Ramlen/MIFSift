"""Held-out permutation importance, permuting a source column as one unit."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from .metrics import evaluate
from .models import _aggregate, _boost_classifier, _contrast, _design, _fit, external_margin, gain
from .paired import model_evidence


def _joint(d, tr, margin):
    choices = {}
    if margin is None:
        base = _design(d, d.given, tr, "boost", choices=choices)
    else:
        base = (np.clip(margin, -1e30, 1e30).astype(np.float32)[:, None], [False])
    blocks = [base[0]]
    mask = list(base[1])
    spans = {}
    for col in d.features:
        x, flags = _design(d, [col], tr, "boost", choices=choices)
        spans[col] = slice(len(mask), len(mask) + len(flags))
        mask.extend(flags)
        blocks.append(x)
    return base, np.column_stack(blocks), mask, spans, choices


def permutation(d, metric):
    """Refit one joint model per fold. Preserve dummy blocks and learned encodings."""
    margin = external_margin(d)
    source = (
        "external_calibrated" if margin is not None else "fold_model" if d.given else "fold_prior"
    )
    results = defaultdict(list)
    rng = np.random.default_rng(d.seed)
    with threadpool_limits(limits=d.cfg.threads):
        for tr, va in d.folds:
            base, x, mask, spans, choices = _joint(d, tr, margin)
            _, p0 = _fit(d, tr, va, base, "boost", predict_train=False)
            clf = _boost_classifier(d, mask).fit(x[tr], d.y[tr])
            valid = x[va]
            del x
            pred = clf.predict_proba(valid)
            truth = d.y[va]
            reference = evaluate(truth, p0, d.cfg, d.want_ranks)
            full = evaluate(truth, pred, d.cfg, d.want_ranks)
            for col in d.features:
                span = spans[col]
                original = valid[:, span].copy()
                before = []
                scores = []
                for _ in range(d.cfg.repeats):
                    valid[:, span] = original[rng.permutation(len(va))]
                    shuffled = clf.predict_proba(valid)
                    scores.append(evaluate(truth, shuffled, d.cfg, d.want_ranks))
                    if d.infer:
                        before.append(shuffled)
                valid[:, span] = original
                broken = {k: np.mean([s[k] for s in scores]) for k in full}
                row = _contrast(broken, full)
                row.update({"batch_delta_" + k: gain(reference, full, k) for k in full})
                row.update({"original_" + k: v for k, v in reference.items()})
                row["encoded_columns"] = original.shape[1]
                row["permutation_std"] = float(np.std([s[metric] for s in scores]))
                if col in choices:
                    row["_encoder"] = choices[col]
                if d.infer:
                    row["_evidence"] = model_evidence(d, va, before, pred, {metric})
                results[col].append(row)
    return _aggregate(d, results, "cpu", "heldout_permutation", metric, source)
