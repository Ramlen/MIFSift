"""Cross-validated conditional utility and fixed-offset CatBoost extensions."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from .backend import reduce_bins
from .data import chunks
from .devices import cat_device, cat_params
from .encoding import choose, encode
from .metrics import evaluate
from .paired import combine, model_evidence


def binary(p):
    return np.column_stack((1 - p, p))


def external_margin(d):
    if d.base_margin is not None or d.base_model is None:
        return d.base_margin
    model = d.base_model
    x = d.frame.loc[:, d.given]
    if not hasattr(model, "classes_"):
        raise ValueError("A fitted baseline classifier needs classes_")
    classes = list(model.classes_)
    if len(classes) != 2 or d.labels[1] not in classes or d.labels[0] not in classes:
        raise ValueError("Baseline model classes must match target labels")
    ix = classes.index(d.labels[1])
    if hasattr(model, "get_cat_feature_indices"):
        for j in model.get_cat_feature_indices():
            s = x.iloc[:, j]
            if s.isna().any():
                x = x.copy(deep=False)
                x[x.columns[j]] = s.astype("string").fillna("__NA__").astype(str)
        raw = np.asarray(model.predict(x, prediction_type="RawFormulaVal"), dtype=float)
        if ix == 0:
            raw = -raw
    else:
        if not hasattr(model, "predict_proba"):
            raise ValueError("The baseline classifier must support predict_proba")
        # A float32 upper bound of 1 - 1e-12 rounds to 1, giving an infinite logit.
        probs = np.asarray(model.predict_proba(x))
        if probs.shape != (d.n, 2):
            raise ValueError("Baseline predict_proba must return two columns")
        prob = np.asarray(probs[:, ix], dtype=np.float64)
        if not np.isfinite(prob).all() or (prob < 0).any() or (prob > 1).any():
            raise ValueError("Baseline probabilities must be finite and in [0,1]")
        raw = logit(np.clip(prob, 1e-12, 1 - 1e-12))
    if raw.shape != (d.n,) or not np.isfinite(raw).all():
        raise ValueError("Expected finite, one-dimensional binary baseline logits")
    d.base_margin = raw
    return raw


def _numeric_input(x, tr, tree):
    """Keep splits resolvable in float32, fitting the scale and missingness on train."""
    ref = x[tr]
    lo = float(np.fmin.reduce(ref, initial=np.inf))
    hi = float(np.fmax.reduce(ref, initial=-np.inf))
    missing = tree and np.isnan(ref).any()
    del ref
    # Large offsets can merge distinct values on cast. Very small intervals can
    # also fall below the tree splitter's absolute tolerance. Leave normal data alone.
    span = hi - lo
    peak = max(abs(lo), abs(hi))
    if lo < hi and (peak > 1024 * span or peak > 1e30 or span < 1e-4):
        center = lo / 2 + hi / 2
        scale = max(hi - center, center - lo)
        with np.errstate(over="ignore"):
            x = (x - center) / scale
    # Extreme validation values must not change the training transformation.
    values = np.clip(x, -1e30, 1e30, out=np.empty(len(x), dtype=np.float32))
    if tree and np.isnan(x).any():
        mask = np.isnan(x)
        values[mask] = 0 if lo > hi else np.nanmedian(values[tr])
        if missing:
            return np.column_stack((values, mask))
    return values[:, None]


def _design(d, names, tr, kind, *, choices=None):
    """Fit each encoding using only the training portion of this model."""
    if choices is None:
        choices = {}
    parts, mask = [], []
    for c in names:
        if c in d.cats:
            if c not in choices:
                choices[c] = choose(d, c, tr, kind)
            x, flags = encode(d, c, tr, kind, choices[c][0])
            parts.append(x)
            mask.extend(flags)
        else:
            x = _numeric_input(d.numerical(c), tr, kind == "tree")
            parts.append(x)
            mask.extend([False] * x.shape[1])
    if len(parts) == 1:
        return parts[0], mask
    return (np.column_stack(parts) if parts else np.empty((d.n, 0), np.float32)), mask


def _boost_classifier(d, mask):
    cfg = d.cfg
    return HistGradientBoostingClassifier(
        max_depth=cfg.depth,
        max_iter=cfg.iterations,
        learning_rate=cfg.learning_rate,
        categorical_features=mask,
        l2_regularization=cfg.l2,
        min_samples_leaf=cfg.min_leaf,
        early_stopping=False,
        random_state=d.seed,
    )


def _fit(d, tr, va, design, kind, *, predict_train=True):
    x, mask = design
    if not x.shape[1]:
        freq = np.bincount(d.y[tr], minlength=d.k) / len(tr)
        return tuple(np.broadcast_to(freq, (len(idx), d.k)) for idx in (tr, va))
    cfg = d.cfg
    if kind == "tree":
        clf = DecisionTreeClassifier(
            max_depth=cfg.depth,
            min_samples_leaf=cfg.min_leaf,
            criterion="log_loss",
            random_state=d.seed,
        )
    else:
        clf = _boost_classifier(d, mask)
    with threadpool_limits(limits=cfg.threads):
        clf.fit(x[tr], d.y[tr])
        prob = [clf.predict_proba(x[tr]) if predict_train else None, clf.predict_proba(x[va])]
    if kind == "tree":
        # Smooth leaves towards the fold prior. Prevent a single pure leaf from dominating log-loss.
        prior = np.bincount(d.y[tr], minlength=d.k) / len(tr)
        for i, idx in enumerate((tr, va)):
            if prob[i] is None:
                continue
            counts = clf.tree_.n_node_samples[clf.apply(x[idx])][:, None]
            prob[i] = (prob[i] * counts + cfg.l2 * prior) / (counts + cfg.l2)
    return prob


def base_predictions(d, tr, va, kind):
    margin = external_margin(d)
    if margin is not None:
        return binary(expit(margin[tr])), binary(expit(margin[va]))
    return _fit(d, tr, va, _design(d, d.given, tr, kind), kind)


def gain(base, new, key):
    return base[key] - new[key] if key == "logloss" else new[key] - base[key]


def _evaluate_predictions(d, rows, y, prob, *, include_custom=True):
    """Keep the built-in diagnostics alongside the requested user objective."""
    values = evaluate(y, prob, d.cfg, d.want_ranks)
    if include_custom and d.metric == "custom":
        values["custom"] = d.objective.score(d, rows, prob)
    return values


def _aggregate(d, results, device, kind, metric, source):
    rows = []
    for c in d.features:
        runs = results[c]
        scores = np.asarray([r["delta_" + metric] for r in runs])
        row = dict(
            feature=c,
            score=float(scores.mean()),
            metric="delta_" + metric,
            folds=len(runs),
            positive_folds=int((scores > 1e-12).sum()),
            fold_std=float(scores.std(ddof=1)) if len(scores) > 1 else np.nan,
            n_scored=sum(len(v) for _, v in d.folds),
            device=device,
            conditioning=source,
            comparison=kind,
        )
        if metric == "custom":
            row.update(d.objective.metadata)
        if "_encoder" in runs[0]:
            chosen = tuple(r["_encoder"][0] for r in runs)
            row.update(
                encoder=chosen[0] if len(set(chosen)) == 1 else "mixed",
                encoder_by_fold=chosen,
                encoder_validation=tuple(r["_encoder"][1] for r in runs),
            )
        for col in runs[0]:
            # Newton shares predictions, not custom report fields, with AP/AUC.
            if metric != "custom" and col in ("custom", "base_custom", "delta_custom"):
                continue
            if col not in ("_evidence", "_encoder"):
                row[col] = float(np.mean([r[col] for r in runs]))
        if d.infer:
            row.update(combine(d, [r["_evidence"][metric] for r in runs], scores, metric))
        rows.append(row)
    return rows


def _calibrated_loss(start, test, y_train, y_test):
    """Best train-only intercept for fixed margins, an extra no-feature control."""
    rate = float(np.mean(y_train))

    def residual(b):
        return expit(start + b).mean() - rate

    b = brentq(residual, -float(np.max(start)) - 50, 50 - float(np.min(start)), xtol=1e-8)
    raw = test + b
    return float(np.mean(np.logaddexp(0.0, raw) - raw * y_test))


def _contrast(d, base, new, *, original=None):
    """Orient every gain separately, including mixed custom and built-in reports."""

    def delta(before, key):
        if key == "custom":
            return d.objective.delta(before[key], new[key])
        return gain(before, new, key)

    row = {
        **{"base_" + k: v for k, v in base.items()},
        **new,
        **{"delta_" + k: delta(base, k) for k in base},
    }
    if original is not None:
        row.update({"batch_delta_" + k: delta(original, k) for k in original})
        row.update({"original_" + k: v for k, v in original.items()})
    return row


def _damped_step(g, h, l2):
    # In a bin the logistic curvature at displacement u is <= exp(|u|) times
    # its initial value. Minimise the resulting upper bound, including ridge.
    return np.sign(g) * np.log1p(np.abs(g) / (h + l2))


def _newton(d, tr, va, train_p, valid_p, device):
    # One damped Newton step for a separate, one-dimensional binned logit function.
    cfg = d.cfg
    # Use the same probability bounds as the validation offset. A saturated
    # baseline otherwise makes every occupied bin appear to have zero curvature.
    prob = train_p[:, 1].clip(1e-12, 1 - 1e-12)
    gradient = d.y[tr] - prob
    hessian = prob * (1 - prob)
    offset = logit(valid_p[:, 1].clip(1e-12, 1 - 1e-12))
    for names in chunks(d.features, cfg.feature_batch_size):
        block = [d.codes(c, fit=tr) for c in names]
        width = max(int(col.max()) for col in block) + 1
        train = [col[tr] for col in block]
        args = (train, width, cfg.row_batch_size, device)
        g = reduce_bins(*args, weights=gradient)
        h = reduce_bins(*args, weights=hessian)
        step = _damped_step(g, h, cfg.l2)
        for c, x, correction, curvature in zip(names, block, step, h):
            if np.count_nonzero(curvature) <= 1:
                yield c, valid_p
            else:
                yield c, binary(expit(offset + correction[x[va]]))


def predictive(d, method, device):
    """Cache per-fold base predictions, plus all metrics, once per family."""
    ext = external_margin(d)
    source = (
        "external_model"
        if d.base_model is not None
        else "external_scores"
        if ext is not None
        else "fold_model"
        if d.given
        else "fold_prior"
    )
    results = defaultdict(list)
    include_custom = method != "newton" or "custom" in d.newton_metrics
    for tr, va in d.folds:
        choices = {}
        if method == "newton":
            pt, pv = base_predictions(d, tr, va, "boost")
            pred = _newton(d, tr, va, pt, pv, device)
        else:
            # With an external score, compare against the same probe calibrated on that score.
            design = (
                _design(d, d.given, tr, method, choices=choices)
                if ext is None
                else (ext[:, None].astype(np.float32), [False])
            )
            _, pv = _fit(d, tr, va, design, method, predict_train=False)

            def probes(tr=tr, va=va, design=design, pv=pv, choices=choices):
                for c in d.features:
                    if d.profile(c)["constant"]:
                        yield c, pv
                        continue
                    a, mask = _design(d, [c], tr, method, choices=choices)
                    if design[1]:
                        a = np.column_stack((design[0], a))
                    both = a, design[1] + mask
                    yield c, _fit(d, tr, va, both, method, predict_train=False)[1]

            pred = probes()
        y = d.y[va]
        base = _evaluate_predictions(d, va, y, pv, include_custom=include_custom)
        if method == "newton":
            control = _calibrated_loss(
                logit(pt[:, 1].clip(1e-12, 1 - 1e-12)),
                logit(pv[:, 1].clip(1e-12, 1 - 1e-12)),
                d.y[tr],
                y,
            )
        for c, p in pred:
            metrics = _evaluate_predictions(d, va, y, p, include_custom=include_custom)
            row = _contrast(d, base, metrics)
            if c in choices:
                row["_encoder"] = choices[c]
            if method == "newton":
                row["calibrated_delta_logloss"] = control - row["logloss"]
            if d.infer:
                keys = d.newton_metrics if method == "newton" else {d.metric}
                row["_evidence"] = model_evidence(d, va, [pv], p, keys)
            results[c].append(row)
    return results, source


def report_predictive(d, out, method, metric, device):
    return _aggregate(d, out[0], device, method, metric, out[1])


def _cat_frame(d, names):
    # Explicit, disjoint representations for missing and observed nominal values.
    frame = {}
    for c in names:
        if c in d.cats:
            s = d.frame[c].astype("string")
            frame[c] = ("v:" + s).fillna("m:").astype(str)
        else:
            frame[c] = d.numerical(c)
    return pd.DataFrame(frame, copy=False).reset_index(drop=True)


def cat_classifier(d, device, initial=False):
    from catboost import CatBoostClassifier

    cfg = d.cfg
    return CatBoostClassifier(
        loss_function="Logloss",
        boost_from_average=initial,
        iterations=cfg.iterations,
        depth=cfg.depth,
        learning_rate=cfg.learning_rate,
        l2_leaf_reg=cfg.l2,
        verbose=False,
        random_seed=d.seed,
        thread_count=cfg.threads,
        **cat_params(device),
        has_time=d.temporal,
        allow_writing_files=False,
    )


def cat_extension(d, batch, metric):
    try:
        from catboost import Pool
    except ImportError as exc:
        raise ImportError("Install mifsift[catboost] for CatBoost selectors") from exc
    cfg = d.cfg
    device = cat_device(d.device)

    def classifier(initial=False):
        return cat_classifier(d, device, initial)

    def pool(x, rows, init=None):
        cats = [i for i, c in enumerate(x.columns) if c in d.cats]
        return Pool(
            x.iloc[rows],
            label=d.y[rows],
            cat_features=cats,
            baseline=init,
            thread_count=cfg.threads,
        )

    def raw(model, x):
        return model.predict(x, prediction_type="RawFormulaVal", thread_count=cfg.threads)

    ext = external_margin(d)
    source = (
        "external_model"
        if d.base_model is not None
        else "external_scores"
        if ext is not None
        else "fold_catboost"
        if d.given
        else "fold_prior"
    )
    results = defaultdict(list)
    seed = np.random.default_rng(d.seed)
    old = _cat_frame(d, d.given) if d.given and ext is None else None
    for tr, va in d.folds:
        y = d.y[va]
        if ext is not None:
            start, test = ext[tr], ext[va]
        elif old is not None and _varies(old, tr):
            baseline = classifier(initial=True).fit(pool(old, tr))
            start, test = raw(baseline, old.iloc[tr]), raw(baseline, old.iloc[va])
        else:
            prior = logit(d.y[tr].mean())
            start, test = np.full(len(tr), prior), np.full(len(va), prior)
        base_p = binary(expit(test))
        base = _evaluate_predictions(d, va, y, base_p)
        calibrated = _calibrated_loss(start, test, d.y[tr], y)
        groups = [d.features] if batch else ([c] for c in d.features)
        for cols in groups:
            frame = _cat_frame(d, cols)
            val = frame.iloc[va].copy()
            if _varies(frame, tr):
                extra = classifier().fit(pool(frame, tr, start))
                # Predict WITHOUT Pool.baseline. Add the held-out logit exactly once.
                actual_p = binary(expit(test + raw(extra, val)))
                actual = _evaluate_predictions(d, va, y, actual_p)
            else:
                extra, actual, actual_p = None, base, base_p
            if not batch:
                results[cols[0]].append(
                    dict(
                        _contrast(d, base, actual),
                        calibrated_delta_logloss=calibrated - actual["logloss"],
                    )
                )
                if d.infer:
                    results[cols[0]][-1]["_evidence"] = model_evidence(
                        d, va, [base_p], actual_p, {d.metric}
                    )
                continue
            for c in cols:
                if extra is None or d.profile(c)["constant"]:
                    broken = actual
                    before_p = [actual_p]
                else:
                    values = val[c].to_numpy(copy=True)
                    sims = []
                    before_p = []
                    for _ in range(cfg.repeats):
                        val[c] = seed.permutation(values)
                        perm_p = binary(expit(test + raw(extra, val)))
                        if d.infer:
                            before_p.append(perm_p)
                        sims.append(_evaluate_predictions(d, va, y, perm_p))
                    val[c] = values
                    broken = {k: np.mean([s[k] for s in sims]) for k in actual}
                change = _contrast(d, broken, actual, original=base)
                change["calibrated_delta_logloss"] = calibrated - actual["logloss"]
                if d.infer:
                    change["_evidence"] = model_evidence(d, va, before_p, actual_p, {d.metric})
                results[c].append(change)
    return _aggregate(d, results, device, "permutation" if batch else "add_one", metric, source)


def _varies(frame, rows):
    # Most columns vary in the first few rows. Avoid building a full hash table
    # for every high-cardinality column just to decide whether fitting is possible.
    for _, s in frame.items():
        if s.iloc[rows[:64]].nunique(dropna=False) > 1:
            return True
        if len(rows) > 64:
            first = s.iloc[rows[0]]
            tail = s.iloc[rows[64:]]
            same = tail.isna() if pd.isna(first) else tail.eq(first).fillna(False)
            if not same.all():
                return True
    return False
