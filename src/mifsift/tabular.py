"""Replayable tabular formulas and strictly past class geometry."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from .api import select
from .auto_schema import numeric
from .cleaning import same_values, screen_columns
from .data import Config, _names
from .geometry import Geometry
from .history import _NAT, time_ns
from .input_checks import CheckedInputs, capture
from .memory_guard import guard
from .pair_guide import guide
from .resources import memory_budget
from .rules import _frame
from .sampling import take_rows
from .sequence_labels import _release
from .tabular_recipes import LEVELS, formula_values, plan


def _positive(value, name, lower=1):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < lower
    ):
        raise ValueError(f"{name} must be an integer >= {lower}")


def _clock(frame, time, available):
    if time is None:
        if available is not None:
            raise ValueError("label_available_at requires time")
        return None, None, None
    if time not in frame or (
        available is not None and (available not in frame or available == time)
    ):
        raise ValueError("Expected distinct existing time and label_available_at columns")
    ticks, aware = time_ns(frame[time], return_aware=True)
    if np.any(ticks[1:] < ticks[:-1]):
        raise ValueError("Rows must be sorted by time")
    dates = _release(ticks, aware, frame[available], None) if available is not None else None
    return ticks, dates, aware


def _labels(frame, y, dates, ticks):
    key = None
    if isinstance(y, (str, int, np.integer)):
        if y not in frame:
            raise ValueError("Unknown target column")
        key = y
        y = frame[key]
    if isinstance(y, pd.Series):
        if not y.index.equals(frame.index):
            raise ValueError("target Series index must match data.index in order")
        if y.name is not None and y.name in frame and key is None:
            if same_values(y, frame[y.name]):
                key = y.name
    if y is None:
        return key, None, np.array([]), None
    labels = np.asarray(y)
    if labels.ndim != 1 or len(labels) != len(frame):
        raise ValueError("target must have one value per input row")
    eligible = None
    if dates is not None:
        eligible = np.flatnonzero((dates != _NAT) & (dates <= ticks[-1]))
        labels = labels[eligible]
    if pd.isna(labels).any():
        raise ValueError("Missing target for a row with an available label")
    codes, classes = pd.factorize(labels, sort=True)
    if not 2 <= len(classes) <= 128:
        raise ValueError("Expected 2..128 observed target classes")
    if eligible is not None:
        expanded = np.full(len(frame), -1, dtype=np.int32)
        expanded[eligible] = codes
        codes = expanded
    return key, codes, classes, eligible


def _folds(n, blocks, ticks):
    cuts = np.linspace(0, n, min(n, blocks) + 1, dtype=np.intp)
    if ticks is not None:
        cuts = np.r_[np.unique(ticks.searchsorted(ticks[cuts[:-1]])), n]
    return zip(cuts[:-1], cuts[1:])


def _geo_specs(specs):
    return [s for s in specs if "label_index" in s]


def _report(specs, classes):
    rows = []
    for spec in specs:
        geo = "label_index" in spec
        rows.append(
            dict(
                feature=spec["feature"],
                operation=spec["op"],
                sources=spec["sources"],
                formula=spec["formula"],
                description=spec["description"],
                interpretable=not geo,
                class_label=classes[spec["label_index"]] if geo else None,
                k=spec.get("k"),
                reference="past_only" if geo else "row",
                metric=None,
                score=np.nan,
                rank=np.nan,
                coverage=np.nan,
                selected=True,
                reason="generated",
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "feature",
            "operation",
            "sources",
            "formula",
            "description",
            "interpretable",
            "class_label",
            "k",
            "reference",
            "metric",
            "score",
            "rank",
            "coverage",
            "selected",
            "reason",
        ],
    )


class FeatureGenerator(TransformerMixin, CheckedInputs, BaseEstimator):
    """Learn a bounded list of tabular recipes. Use fit_transform on training rows.

    With class geometry, training queries only use earlier labelled blocks.
    transform and transform_batches use a frozen bank for subsequent observations.
    Without time, input order defines the training clock. Replaying geometry
    on new batches requires explicit timestamps in both fit and transform.
    pair_search="auto" prioritizes replicated interactions for supervised
    top-k on wider inputs. "ordered" uses the original enumeration and
    "guided" runs the binary proposal pass even for small data frames.
    """

    pair_search = "auto"  # Legacy fitted objects lack the constructor field.

    def __init__(
        self,
        features=None,
        *,
        conditional=None,
        categorical=None,
        effort="medium",
        feature_set="interpretable",
        operations=None,
        top_k=None,
        keep_original=False,
        time=None,
        label_available_at=None,
        n_blocks=16,
        max_per_class=None,
        budget=None,
        batch_size=4096,
        random_state=42,
        config=None,
        pair_search="auto",
    ):
        self.features = features
        self.conditional = conditional
        self.categorical = categorical
        self.effort = effort
        self.feature_set = feature_set
        self.operations = operations
        self.top_k = top_k
        self.keep_original = keep_original
        self.time = time
        self.label_available_at = label_available_at
        self.n_blocks = n_blocks
        self.max_per_class = max_per_class
        self.budget = budget
        self.batch_size = batch_size
        self.random_state = random_state
        self.config = config
        self.pair_search = pair_search

    def _validate(self):
        if not isinstance(self.pair_search, str) or self.pair_search not in (
            "auto",
            "ordered",
            "guided",
        ):
            raise ValueError("pair_search must be auto, ordered or guided")
        if not isinstance(self.effort, str) or self.effort not in LEVELS:
            raise ValueError("effort must be light, medium or heavy")
        if self.feature_set not in ("interpretable", "all"):
            raise ValueError("feature_set must be interpretable or all")
        for key in ("budget", "top_k", "max_per_class"):
            if getattr(self, key) is not None:
                _positive(getattr(self, key), key)
        _positive(self.n_blocks, "n_blocks", 2)
        _positive(self.batch_size, "batch_size")
        _positive(self.random_state, "random_state", 0)
        if not isinstance(self.keep_original, (bool, np.bool_)):
            raise ValueError("keep_original must be boolean")
        if self.config is not None and not isinstance(self.config, Config):
            raise ValueError("config must be a Config")

    def fit(self, X, y=None):
        """Freeze transformations and, if requested, rank on a training sample."""
        self._learn(X, y, False)
        return self

    def fit_transform(self, X, y=None):
        """Return the chronological training representation, never in-sample neighbors."""
        return self._learn(X, y, True)

    def _learn(self, X, y, build, *, pair_plan=None):
        for attr in list(vars(self)):
            if attr.endswith("_"):
                delattr(self, attr)
        self._validate()
        frame = _frame(X)
        if not len(frame):
            raise ValueError("Expected a nonempty training table")
        cfg = self.config or Config()
        if self.time is not None or y is not None:
            guard("tabular labels and time", len(frame) * 64)
        ticks, dates, aware = _clock(frame, self.time, self.label_available_at)
        target, codes, classes, eligible = _labels(frame, y, dates, ticks)
        if codes is None and (self.top_k is not None or self.label_available_at is not None):
            raise ValueError("top_k and label_available_at require target labels")
        reserved = {c for c in (target, self.time, self.label_available_at) if c is not None}
        fixed = _names(self.conditional)
        names = (
            _names(self.features)
            if self.features is not None
            else [c for c in frame if c not in reserved and c not in fixed]
        )
        if (
            not names
            or reserved.intersection(names + fixed)
            or (target is not None and target in (self.time, self.label_available_at))
        ):
            raise ValueError("Expected features separate from target, time and label_available_at")
        clean = screen_columns(frame, names, fixed)
        inputs = clean.loc[clean.selected, "feature"].tolist()
        cats = set(_names(self.categorical))
        if not cats.issubset(frame.columns):
            raise ValueError("Unknown categorical column")
        cats.update(
            c for c in inputs if not numeric(frame[c]) or pd.api.types.is_bool_dtype(frame[c])
        )
        priority, switches = {}, {}
        self.pair_report_ = pd.DataFrame()
        self.pair_report_.attrs["reason"] = "ordered"
        requested = self.pair_search == "guided"
        if requested and codes is None:
            raise ValueError("pair_search='guided' requires a target")
        auto = (
            self.pair_search == "auto"
            and self.top_k is not None
            and (len(inputs) > 8 or len(cats) >= 2)
        )
        if pair_plan is not None:
            self.pair_report_, switches = pair_plan
        elif (requested or auto) and codes is not None:
            with threadpool_limits(limits=cfg.threads):
                self.pair_report_, switches = guide(
                    frame,
                    inputs,
                    codes,
                    self.effort,
                    memory_budget(),
                    eligible=eligible,
                    clock=ticks,
                    released=dates,
                    cats=cats,
                    tails=requested,
                )
        for item in self.pair_report_.itertuples():
            if item.supported and item.left in inputs and item.right in inputs:
                # Canonical order also prevents duplicates in the lazy fallback.
                key = (item.left, item.right)
                pair = tuple(sorted(key, key=inputs.index))
                priority[pair] = switches[key] if pair == key else switches[key][::-1]
        specs, truncated = plan(
            frame,
            inputs,
            cats,
            classes,
            self.effort,
            self.feature_set,
            self.operations,
            self.budget,
            priority=priority,
        )
        if self.operations is not None and not specs:
            raise ValueError("No compatible columns for requested operations after cleaning")
        report = _report(specs, classes)
        self._cfg_ = cfg
        self._cap_ = self.max_per_class or (256 if self.effort == "medium" else 1024)
        self._classes_ = classes
        self._time_bound_ = None if ticks is None else (ticks[-1], aware)
        self._original_ = fixed + inputs if self.keep_original else []
        self._references_ = None
        self._fixed_ = fixed
        self._positional_target_ = (
            target if not hasattr(X, "columns") and not hasattr(X, "to_pandas") else None
        )
        self._predictors_ = [c for c in frame if c != target]
        evaluated = 0
        cached = None
        with threadpool_limits(limits=cfg.threads):
            if codes is not None and specs:
                limit = LEVELS[self.effort][3]
                available = len(frame) if eligible is None else len(eligible)
                sample = (
                    np.arange(available)
                    if available <= limit
                    else np.sort(
                        np.random.default_rng(self.random_state).choice(
                            available, limit, replace=False
                        )
                    )
                )
                rows = sample if eligible is None else eligible[sample]
                missing = set(range(len(classes))).difference(codes[rows])
                for start in range(0, len(frame), 65536):
                    if not missing:
                        break
                    observed, first = np.unique(codes[start : start + 65536], return_index=True)
                    extra = [i + start for c, i in zip(observed, first) if c in missing]
                    if extra:
                        rows = np.union1d(rows, extra)
                        missing.difference_update(observed)
                evaluated = len(rows)
                cache = self._rank(frame, codes, rows, ticks, dates, specs, report, fixed, cats)
                if build and len(rows) == len(frame):
                    cached = cache
                del cache
            selected = set(report.loc[report.selected, "feature"])
            chosen = [s for s in specs if s["feature"] in selected]
            geo = _geo_specs(chosen)
            if geo:
                cols = geo[0]["sources"]
                self._references_ = self._model(cols).fit(frame, codes, rows=eligible)
            if build:
                result = self._materialize(
                    frame, chosen, training=(codes, ticks, dates), cached=cached
                )
        report.attrs.update(
            n_evaluated=len(specs),
            pair_search=self.pair_search,
            prioritized_pairs=tuple(priority),
            n_scored=evaluated,
            truncated=truncated,
            effort=self.effort,
            feature_set=self.feature_set,
            n_blocks=self.n_blocks,
            max_per_class=self._cap_,
        )
        self.cleaning_ = clean
        self.n_features_in_ = len(self._predictors_)
        self.feature_names_in_ = np.asarray(self._predictors_, dtype=object)
        self._recipes_ = chosen
        needed = set(self._original_).union(*(s["sources"] for s in chosen))
        if self._references_ is not None and self.time is not None:
            needed.add(self.time)
        self.required_features_ = [c for c in frame if c in needed]
        self._input_profile_ = capture(
            frame,
            self.required_features_,
            eligible,
            categorical=cats,
            clocks=[self.time],
        )
        self.selected_features_ = [s["feature"] for s in chosen]
        self.report_ = report
        return result if build else None

    def _model(self, cols):
        return Geometry(
            cols,
            len(self._classes_),
            max_per_class=self._cap_,
            random_state=self.random_state,
            batch_size=self.batch_size,
            memory_mb=min(self._cfg_.pair_memory_mb, 64),
        )

    def _past(self, frame, specs, codes, ticks, dates, rows=None):
        out = np.full((len(frame) if rows is None else len(rows), len(specs)), np.nan)
        for start, end in _folds(len(frame), self.n_blocks, ticks):
            if not start:
                continue
            if rows is None:
                i, j = start, end
            else:
                i, j = rows.searchsorted([start, end])
            if i >= j:
                continue
            cols = specs[0]["sources"]
            allowed = None
            if dates is not None:
                past = dates[:start]
                allowed = np.flatnonzero((past != _NAT) & (past < ticks[start]))
                if not len(allowed):
                    continue
            # Columns that diverge only in the future must not implicitly
            # double the weight of an earlier coordinate.
            history = frame.iloc[:start]
            screen = screen_columns(history, cols, self._fixed_, rows=allowed)
            active = screen.loc[screen.selected, "feature"].tolist()
            if not active:
                continue
            bank = self._model(active).fit(history, codes[:start], rows=allowed)
            if rows is None:
                queries = frame.iloc[start:end]
            else:
                queries = take_rows(frame, rows[i:j], cols)
            out[i:j] = bank.compute(queries, specs)
        return out

    def _rank(self, frame, codes, rows, ticks, dates, specs, report, fixed, cats):
        geo = _geo_specs(specs)
        batch = min(self._cfg_.feature_batch_size, len(specs))
        guard("tabular screening", len(rows) * (128 + 32 * (len(fixed) + batch + len(geo))))
        values = self._past(frame, geo, codes, ticks, dates, rows) if geo else None
        coords = {s["feature"]: i for i, s in enumerate(geo)}
        parts = []
        for start in range(0, len(specs), batch):
            group = specs[start : start + batch]
            names = [s["feature"] for s in group]
            required = list(
                dict.fromkeys(
                    fixed + [c for s in group if s["feature"] not in coords for c in s["sources"]]
                )
            )
            sub = (
                take_rows(frame, rows, required)
                if required
                else pd.DataFrame(index=pd.RangeIndex(len(rows)))
            )
            fields = {c: sub[c] for c in fixed}
            workspace = {}
            for s in group:
                name = s["feature"]
                a = values[:, coords[name]] if name in coords else formula_values(sub, s, workspace)
                fields[name] = a
            z = pd.DataFrame(fields, index=sub.index, copy=False)
            scores = select(
                z,
                codes[rows],
                features=names,
                conditional=fixed,
                categorical=[c for c in fixed if c in cats],
                method="mi",
                device="cpu",
                config=self._cfg_,
            )
            by_name = scores.set_index("feature")
            for name in names:
                parts.append(
                    (
                        by_name.loc[name, "score"],
                        by_name.loc[name, "metric"],
                        by_name.loc[name, "reason"],
                        float(np.isfinite(fields[name]).mean()),
                    )
                )
        report["score"] = [s[0] for s in parts]
        report["metric"] = [s[1] for s in parts]
        report["coverage"] = [s[3] for s in parts]
        report["rank"] = report.score.rank(
            ascending=False, method="first", na_option="bottom"
        ).astype(int)
        if self.top_k is not None:
            valid = np.isfinite(report.score) & (report.score > 0) & (report.coverage > 0)
            report["selected"] = valid & (report["rank"] <= self.top_k)
            report["reason"] = [
                "selected" if ok else "outside_top_k" if good else p[2]
                for ok, good, p in zip(report.selected, valid, parts)
            ]
        return {name: values[:, pos] for name, pos in coords.items()} if geo else None

    def _materialize(self, frame, recipes, training=None, cached=None):
        geo = _geo_specs(recipes)
        guard(
            "tabular output (use transform_batches for future rows)",
            len(frame) * (16 * len(recipes) + 16 * len(geo) + 64),
        )
        fields = {c: frame[c] for c in self._original_}
        workspace = {}
        for s in recipes:
            if "label_index" not in s:
                fields[s["feature"]] = formula_values(frame, s, workspace)
        if geo and cached is not None:
            for s in geo:
                name = s["feature"]
                fields[name] = cached[name].copy()
        elif geo:
            values = (
                self._past(frame, geo, *training)
                if training is not None
                else self._references_.compute(frame, geo)
            )
            for s, v in zip(geo, values.T):
                fields[s["feature"]] = v
        return pd.DataFrame(fields, index=frame.index, copy=False)

    def _validation_frame(self, X):
        check_is_fitted(self, "report_")
        frame = _frame(X)
        if not hasattr(X, "columns") and not hasattr(X, "to_pandas"):
            if self._positional_target_ is not None and frame.shape[1] == self.n_features_in_ + 1:
                del frame[self._positional_target_]
            if frame.shape[1] != self.n_features_in_:
                raise ValueError("Array must match number and order of training columns")
            frame.columns = self._predictors_
        return frame

    def _future(self, X):
        frame = self._validation_frame(X)
        required = set(self._original_).union(*(s["sources"] for s in self._recipes_))
        if required.difference(frame.columns):
            raise ValueError("Missing columns needed for tabular formulas")
        if self._references_ is not None and (self._time_bound_ is None or self.time not in frame):
            raise ValueError(
                "Geometry transform requires time at fit and prediction. Use fit_transform for training"
            )
        return frame

    def _predict(self, frame):
        if self._references_ is not None and len(frame):
            end, aware = self._time_bound_
            ticks, zone = time_ns(frame[self.time], return_aware=True)
            if zone != aware or np.any(ticks <= end):
                raise ValueError(
                    "Geometry requires strictly later times. Use fit_transform for training"
                )
        return self._materialize(frame, self._recipes_)

    def transform(self, X):
        """Replay selected columns on later data without consulting later labels."""
        frame = self._future(X)
        with threadpool_limits(limits=self._cfg_.threads):
            return self._predict(frame)

    def transform_batches(self, X):
        """Yield an ordered future table in bounded output batches."""
        frame = self._future(X)
        for start in range(0, len(frame), self.batch_size):
            with threadpool_limits(limits=self._cfg_.threads):
                batch = self._predict(frame.iloc[start : start + self.batch_size])
            yield batch

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "report_")
        if input_features is not None and not np.array_equal(
            input_features, self.feature_names_in_
        ):
            raise ValueError("input_features must match feature_names_in_")
        return np.asarray(self._original_ + self.selected_features_, dtype=object)


def generate_features(
    data,
    target=None,
    features=None,
    conditional=None,
    *,
    categorical=None,
    effort="medium",
    feature_set="interpretable",
    operations=None,
    top_k=None,
    keep_original=False,
    time=None,
    label_available_at=None,
    n_blocks=16,
    max_per_class=None,
    budget=None,
    batch_size=4096,
    random_state=42,
    config=None,
    return_report=False,
    pair_search="auto",
):
    """Generate training features, optionally returning their formula and score table."""
    if not isinstance(return_report, (bool, np.bool_)):
        raise ValueError("return_report must be boolean")
    op = FeatureGenerator(
        features,
        conditional=conditional,
        categorical=categorical,
        effort=effort,
        feature_set=feature_set,
        operations=operations,
        top_k=top_k,
        keep_original=keep_original,
        time=time,
        label_available_at=label_available_at,
        n_blocks=n_blocks,
        max_per_class=max_per_class,
        budget=budget,
        batch_size=batch_size,
        random_state=random_state,
        config=config,
        pair_search=pair_search,
    )
    result = op.fit_transform(data, target)
    return (result, op.report_) if return_report else result
