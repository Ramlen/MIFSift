"""Bounded scans over a table or a repeatable sequence of dataframes."""

from __future__ import annotations

from numbers import Integral
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .association import _METRICS, ASSOCIATION, effects
from .data import Config, _names
from .devices import describe, row_workers
from .direct import DIRECT, bidirectional_scores
from .information import expected, info, mrmr_components
from .kolmogorov import ORDERED, grouped_statistics
from .metrics import _eta
from .normalization import denominator, divide, metric_name, report_fields
from .stream_codes import binary_counts

_RANKED = tuple("binned_" + name[4:] for name in DIRECT)
_BINNED = (*_RANKED, *("binned_" + m for m in ORDERED))
STREAM_METHODS = (
    "mi",
    "conditional_mi",
    "entropy",
    "pearson",
    "anova",
    *ASSOCIATION,
    "mrmr",
    *_BINNED,
)


def _schema(frame, target, features, given, categorical):
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError("Expected DataFrame batches with unique columns")
    key = None
    if isinstance(target, (str, Integral)):
        if target not in frame:
            raise ValueError("Unknown target column")
        key = target
    elif isinstance(target, pd.Series) and target.name in frame:
        key = target.name
    names = (
        _names(features)
        if features is not None
        else [c for c in frame if c != key and c not in given]
    )
    columns = names + given
    if (
        not names
        or len(set(columns)) != len(columns)
        or key in columns
        or set(columns) - set(frame)
    ):
        raise ValueError("Candidates, conditional and target must be known, unique and disjoint")
    if categorical - set(columns):
        raise ValueError("Unknown categorical column")
    return names


def _binned(data, i, methods, cfg):
    """A fixed-size table is enough. Never assign ranks to unordered levels."""
    tab = data.counts[i]
    rows = {}
    numeric = data.names[i] not in data.cats
    ranked = [m[7:] for m in _RANKED if m in methods]
    ordered = [m for m in ORDERED if "binned_" + m in methods]
    mode = "ordered_codes" if data.discrete else "prefix_bins"
    if not numeric:
        return {
            key: dict(
                metric=key,
                score=np.nan,
                unavailable="unordered_category",
                n_scored=0,
                representation=mode,
            )
            for key in methods.intersection(_BINNED)
        }
    if ranked:
        marginal = tab.sum(axis=0)
        used = marginal.sum(axis=1) > 0
        scores, _, _ = bidirectional_scores(marginal[used, 1], marginal[used, 0], ranked, cfg)
        for key, row in scores.items():
            name = "binned_" + key
            rows[name] = dict(
                metric=name, conditioning="marginal", strata=1, representation=mode, **row
            )
    if ordered:
        mixed = np.all(tab.sum(axis=1) > 0, axis=1)
        n = int(tab[mixed].sum())
        totals = dict.fromkeys(ordered, 0.0)
        for group in tab[mixed]:
            sizes = group.sum(axis=1)
            used = sizes > 0
            sizes = sizes[used]
            hits = np.cumsum(group[used, 1])
            stats = grouped_statistics(hits, np.cumsum(sizes) - 1, sizes, hits[-1], ordered)
            for key, score in stats.items():
                totals[key] += score * (int(sizes.sum()) / n)
        for key, total in totals.items():
            name = "binned_" + key
            rows[name] = dict(
                metric=name,
                score=min(1.0, total),
                strata=int(mixed.sum()),
                n_scored=n,
                representation=mode,
            )
            if not n:
                rows[name].update(score=np.nan, unavailable="no_mixed_strata")
    return rows


def _summary(data, i, methods, cfg):
    tab = data.counts[i]
    if methods.intersection(("mi", "conditional_mi", "entropy")):
        mi, hx, hy = (float(v[0]) for v in info(tab[None]))
    penalty = 0.0
    if cfg.bias_correction and methods.intersection(("mi", "conditional_mi")):
        penalty = float(expected(tab[None])[0])
    out = {}
    for key in methods.intersection(("mi", "conditional_mi")):
        value = mi - penalty
        out[key] = dict(
            metric=metric_name(cfg),
            mi=mi,
            nmi=divide(mi, hy),
            null_mi=penalty if cfg.bias_correction else np.nan,
            score=divide(value, denominator(cfg.mi_normalization, hx, hy)),
            feature_entropy=hx,
            target_entropy=hy,
            **report_fields(cfg, value, hx, hy),
        )
    if "entropy" in methods:
        out["entropy"] = dict(metric="feature_entropy", score=hx, feature_entropy=hx)
    associations = methods.intersection(ASSOCIATION)
    if associations:
        ev = effects(tab[None], associations)
        for key in associations:
            stat, score = ev[key]
            row = dict(
                metric=_METRICS[key],
                score=float(score[0]),
                statistic=float(stat[0]),
                degrees_of_freedom=int(ev["df"][0]),
                sparse_table=bool(ev["sparse"][0]),
            )
            if key == "chi2":
                row.update(chi2=row["statistic"], cramers_v=float(ev["cramers_v"][0]))
            if key == "g_test":
                row["g_statistic"] = row["statistic"]
            out[key] = row
    if methods.intersection(("pearson", "anova")):
        out.update(_continuous(data, i, methods))
    if methods.intersection(_BINNED):
        out.update(_binned(data, i, methods, cfg))
    return out


def _continuous(data, i, methods):
    """Partial correlation and explained variance from cell statistics."""
    tab = data.counts[i]
    categorical = data.names[i] in data.cats
    nz_y = tab.sum(axis=1).astype(float)
    nz = nz_y.sum(axis=1)
    df1 = int(np.count_nonzero(nz_y) - len(nz))
    df2 = int(nz.sum() - np.count_nonzero(nz_y))
    out = {}
    if categorical:
        rows = tab.sum(axis=2)
        if "pearson" in methods:
            eta = float(_eta(rows, tab[:, :, 1]))
            out["pearson"] = dict(metric="eta", score=eta, eta=eta, pearson=np.nan)
        if "anova" in methods:
            ss = (rows * (1 - rows / nz[:, None])).sum(axis=0)
            group = tab / np.maximum(nz_y[:, None, :], 1)
            centered = group - (rows / nz[:, None])[:, :, None]
            between = (nz_y[:, None, :] * centered**2).sum(axis=(0, 2))
            ratio = np.divide(between, ss, out=np.zeros_like(ss), where=ss > 0).max()
    else:
        if data.discrete:
            x = np.arange(tab.shape[1], dtype=float)[None, :, None]
            means = (tab * x).sum(axis=1) / np.maximum(nz_y, 1)
            residual = (tab * (x - means[:, None, :]) ** 2).sum()
        else:
            means = data.means[i]
            residual = data.m2[i].sum()
        if nz_y.shape[1] == 2:
            effective = nz_y[:, 0] * nz_y[:, 1] / nz
            difference = means[:, 1] - means[:, 0]
            between = (effective * difference**2).sum()
        else:
            relative = means - means[np.arange(len(nz)), nz_y.argmax(axis=1)][:, None]
            grand = (relative * nz_y).sum(axis=1) / nz
            between = (nz_y * (relative - grand[:, None]) ** 2).sum()
        total = residual + between
        ratio = between / total if total > 0 else 0.0
        if "pearson" in methods:
            var_y = effective.sum()
            cov = (effective * difference).sum()
            r = (
                float(np.clip(cov / np.sqrt(total * var_y), -1, 1))
                if total > 0 and var_y > 0
                else 0.0
            )
            out["pearson"] = dict(metric="abs_pearson", pearson=r, score=abs(r))
    if "anova" in methods:
        ratio = float(np.clip(ratio, 0.0, 1.0)) if df1 and df2 and ratio > 1e-14 else 0.0
        f = np.inf if ratio == 1 else ratio / (1 - ratio) * df2 / df1 if df1 else 0.0
        out["anova"] = dict(
            metric="partial_eta_squared",
            score=ratio,
            f_statistic=f,
            df_between=df1,
            df_within=df2,
            anova_encoding="max_onehot" if categorical else "numeric",
        )
    return out


def _report(data, methods, cfg, top_k, min_score, selected_only, plan):
    if len(data.labels) != 2 and set(methods).intersection(_BINNED):
        raise ValueError("Ordered binned scores require a binary target")
    records = {m: [] for m in methods}
    for i, c in enumerate(data.names):
        for name, row in _summary(data, i, set(methods), cfg).items():
            records[name].append(dict(feature=c, **row))
    if "mrmr" in methods:
        records["mrmr"] = _greedy(data, cfg, top_k, min_score)
    profile = {}
    for i, c in enumerate(data.names):
        profile[c] = dict(
            missing_rate=data.missing[i] / data.n,
            constant=bool(data.constant[i]),
            duplicate_of_conditional=c in data.duplicates,
            kind="categorical" if c in data.cats else "numeric",
        )
    rows = []
    totals = data.counts[0].sum(axis=(0, 1))
    for name, group in records.items():
        if name != "mrmr":
            group.sort(key=lambda r: np.inf if r.get("unavailable") else -r["score"])
        chosen = 0
        for rank, row in enumerate(group, 1):
            c = row["feature"]
            row.update(method=name, rank=rank, **profile[c], **describe(plan))
            row.setdefault("n_scored", data.n)
            if name != "mrmr":
                row.setdefault("conditioning", "joint_bins" if data.given else "marginal")
                row.setdefault("strata", data.counts.shape[1])
            if len(data.labels) == 2:
                row.update(positive_label=data.labels[1], prevalence=totals[1] / data.n)
            if not row.get("unavailable") and not np.isfinite(row["score"]):
                raise FloatingPointError(f"Nonfinite {name} score for {c!r}")
            if row.get("unavailable"):
                reason = row["unavailable"]
            elif row["constant"]:
                reason = "constant"
            elif c in data.duplicates or row.get("redundant", False):
                reason = "redundant"
            elif name == "entropy":
                reason = "diagnostic_only"
            elif name in _RANKED and row["score"] <= row["null_score"] + 1e-14:
                reason = "no_lift"
            elif row["score"] <= min_score:
                reason = "below_threshold"
            elif top_k is not None and chosen >= top_k:
                reason = "outside_top_k"
            else:
                reason = "selected"
                chosen += 1
            row.update(reason=reason, selected=reason == "selected")
            rows.append(row)
    report = pd.DataFrame(rows)
    if selected_only:
        report = report.loc[report.selected].reset_index(drop=True)
    report.attrs["mifsift"] = dict(
        n_rows=data.n,
        passes=data.passes,
        fit_rows=data.fit_rows,
        discrete=data.discrete,
        method=tuple(methods),
    )
    return report


@row_workers
def select_stream(
    data,
    target,
    *,
    features=None,
    conditional=None,
    method="mi",
    top_k=None,
    categorical=None,
    positive_label=None,
    device="auto",
    config: Config | None = None,
    random_state=42,
    batch_size=131072,
    fit_rows=200000,
    discrete=False,
    min_score=0.0,
    selected_only=False,
    max_passes=10,
):
    """Rank predictors from bounded batches. No model or post-selection audit is fitted.

    data: DataFrame, 2D NumPy array, or callable returning DataFrame batches in fixed order.
    target: column name or one aligned vector. All scored rows must have a target.
    fit_rows: initial prefix used for cut points, imputation and category pooling.
    discrete: use uint8 codes directly. All 256 codes are observed values.
    binned_*: evaluate ordered codes, merging complete ties. In continuous
    mode use prefix bins with missing first, not the original numeric order.
    max_passes: hard scan limit for mRMR. Other methods share one feature scan.
    """
    from .resources import resource_info

    methods = _names(method)
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(STREAM_METHODS):
        raise ValueError(f"Choose distinct stream methods from {STREAM_METHODS}")
    for k, v in (("batch_size", batch_size), ("fit_rows", fit_rows), ("max_passes", max_passes)):
        if not isinstance(v, Integral) or isinstance(v, bool) or v < 1:
            raise ValueError(f"{k} must be a positive integer")
    if top_k is not None and (
        not isinstance(top_k, Integral) or isinstance(top_k, bool) or top_k < 1
    ):
        raise ValueError("top_k must be a positive integer or None")
    if not np.isfinite(min_score) or min_score < 0:
        raise ValueError("min_score must be finite and nonnegative")
    if not all(isinstance(v, (bool, np.bool_)) for v in (discrete, selected_only)):
        raise ValueError("discrete and selected_only must be boolean")
    if config is not None and not isinstance(config, Config):
        raise TypeError("config must be a Config object")
    cfg = config or Config()
    if cfg.conditioning == "risk":
        raise ValueError("select_stream supports joint bins only, not risk conditioning")
    if features is not None:
        features = _names(features)
    given = _names(conditional)
    cats = set(_names(categorical))
    if "conditional_mi" in methods and not given:
        raise ValueError("conditional_mi requires conditional columns")
    if "mrmr" in methods:
        if top_k is None or top_k + len(given) + 1 > max_passes:
            raise ValueError("mrmr requires top_k with 1 + len(conditional) + top_k <= max_passes")
    limits = resource_info(device=device)
    budget = limits["memory_budget_bytes"]
    plan = "cpu"
    if limits["device"] == "cuda":
        plan = tuple("cuda:" + s for s in limits["device_ids"].split(","))
    rows = min(batch_size, cfg.row_batch_size, max(1, budget // (256 * cfg.feature_batch_size)))
    if plan != "cpu":
        free = [n for n in limits["gpu_free_bytes"] if n]
        if free:
            rows = min(rows, max(1, min(free) // (128 * cfg.feature_batch_size)))
    if not callable(data):
        if not isinstance(data, pd.DataFrame):
            a = np.asarray(data)
            if a.ndim != 2:
                raise ValueError("Expected a 2D data array")
            data = pd.DataFrame(a, copy=False)
        if not len(data):
            raise ValueError("Empty stream")
        names = _schema(data, target, features, given, cats)
        y = data[target] if isinstance(target, (str, Integral)) else target
        if (
            np.ndim(y) != 1
            or len(y) != len(data)
            or (isinstance(y, pd.Series) and not y.index.equals(data.index))
        ):
            raise ValueError("target must be an aligned vector")
        if discrete and not given and "mrmr" not in methods:
            observed = binary_counts(
                data, names, y, positive_label, rows, limits["cpu_count"], budget, plan
            )
            if observed is not None:
                counts, labels = observed
                state = SimpleNamespace(
                    names=names,
                    labels=labels,
                    counts=counts,
                    n=len(y),
                    cats=cats,
                    given=given,
                    missing=np.zeros(len(names), dtype=int),
                    constant=(counts.sum(axis=(1, 3)) > 0).sum(axis=1) < 2,
                    duplicates=set(),
                    discrete=True,
                    fit_rows=0,
                    passes=1,
                )
                active_plan = plan[: len(names)] if isinstance(plan, tuple) else plan
                return _report(state, methods, cfg, top_k, min_score, selected_only, active_plan)
    from .stream_data import StreamingData

    state = StreamingData(
        data,
        target,
        features,
        given,
        cats,
        positive_label,
        rows,
        fit_rows,
        discrete,
        cfg,
        budget,
        plan,
        _schema,
        methods,
        cpu=limits["cpu_count"],
    )
    return _report(state, methods, cfg, top_k, min_score, selected_only, plan)


def _greedy(data, cfg, top_k, min_score):
    """The usual pairwise mRMR criterion, trading additional scans for a bounded cache."""
    marginal = data.counts.sum(axis=1, keepdims=True)
    relevance, hx, target = info(marginal)
    hy = float(target[0])
    normalized = cfg.mrmr_variant == "normalized"
    corrected = normalized and cfg.bias_correction
    penalty = expected(marginal) if corrected else np.zeros_like(hx)
    total = np.zeros_like(hx)
    maximum = np.zeros_like(hx)
    active = list(range(len(data.names)))
    references = []

    def update(reference):
        pairs = data.pair_tables(reference, active)
        references.append(reference)
        for lo in range(0, len(active), cfg.feature_batch_size):
            span = slice(lo, lo + cfg.feature_batch_size)
            idx = active[span]
            mi = info(pairs[span, None])[0]
            total[idx] += mi
            maximum[idx] = np.maximum(maximum[idx], mi)

    for c in data.given:
        update(c)
    output = []
    while active:
        mean = total / max(1, len(references))
        corrected_relevance, fraction, score = mrmr_components(
            relevance, penalty, hx, hy, mean, maximum
        )
        if not normalized:
            score = (relevance - mean) / hy
        exhausted = hx - maximum < 1e-12
        order = sorted(active, key=lambda i, e=exhausted, s=score: (e[i], -s[i], i))
        best = order[0]
        stop = len(output) >= top_k or exhausted[best] or score[best] <= min_score
        for i in order if stop else [best]:
            output.append(
                dict(
                    feature=data.names[i],
                    score=float(score[i]),
                    mi=float(relevance[i]),
                    nmi=float(relevance[i] / hy),
                    feature_entropy=hx[i],
                    target_entropy=hy,
                    null_mi=penalty[i] if corrected else np.nan,
                    relevance=corrected_relevance[i],
                    redundancy_fraction=fraction[i],
                    mrmr_variant=cfg.mrmr_variant,
                    metric="normalized_mrmr" if normalized else "mid_over_hy",
                    redundancy=mean[i] if references else np.nan,
                    max_redundancy=maximum[i] if references else np.nan,
                    redundant=bool(exhausted[i]),
                    reference_count=len(references),
                    conditioning="pairwise" if references else "marginal",
                )
            )
        if stop:
            break
        active.remove(best)
        if active:
            update(data.names[best])
    return output
