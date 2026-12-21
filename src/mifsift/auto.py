"""One effort control for tabular, ragged and event-stream feature discovery."""

from __future__ import annotations

from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from .auto_generators import fit_generator, narrow, proposals
from .auto_history import _carry as _carry
from .auto_history import build_context
from .auto_horizons import horizons
from .auto_sampling import plan
from .auto_schema import (
    bounded_arrays,
    clean_values,
    frame_of,
    memory_limit,
    numeric,
)
from .auto_search import LEVELS, Tournament, audit
from .cleaning import screen_columns
from .discovery import target_proxy
from .history import time_ns
from .redundancy import _auto_prune
from .resources import automatic_resources, worker_count
from .sequences import _fingerprint
from .sources import BatchSource, staged


def _labelled(X, y):
    df = frame_of(X)
    key = None
    if isinstance(y, (str, int, np.integer)):
        key = y
        if isinstance(y, (int, np.integer)) and not isinstance(X, pd.DataFrame):
            key = f"x{y}"
        if key not in df:
            raise ValueError("Unknown target column")
        y = df[key]
    elif isinstance(y, pd.Series) and y.name in df and y.equals(df[y.name]):
        key = y.name
    if key is not None:
        df = df.copy(deep=False)
        del df[key]
    if isinstance(y, pd.Series) and not y.index.equals(df.index):
        raise ValueError("target Series index must match data.index in order")
    y = np.asarray(y)
    if y.ndim != 1 or len(y) != len(df):
        raise ValueError("target must have one value per row")
    return df, y, key


def _proxy(s, y, is_num):
    if np.max(y) == 1:
        return target_proxy(s, y, numeric=is_num)
    # Reject arbitrary bijections of multiclass labels as well.
    if s.iloc[:64].nunique(dropna=False) > np.max(y) + 1:
        return False
    codes, levels = pd.factorize(s, use_na_sentinel=False)
    return len(levels) == np.max(y) + 1 and np.array_equal(codes, pd.factorize(y)[0])


def _sources(df, schema, train, y):
    raw = {}
    reasons = {}
    for c in [schema["entity"], schema["time"], *schema["links"]]:
        if c is not None and _proxy(df[c].iloc[train], y, False):
            if c in schema["links"]:
                reasons[c] = "target_proxy"
            else:
                raise ValueError(f"Key {c!r} is a target proxy. Check schema")
    schema["links"] = [c for c in schema["links"] if c not in reasons]
    raw_fields = set(schema["features"])
    for c in dict.fromkeys(schema["features"] + schema["values"] + schema["events"]):
        s = df[c].iloc[train]
        is_num = numeric(s)
        if _proxy(s, y, is_num):
            reasons[c] = "target_proxy"
        elif s.nunique(dropna=False) <= 1:
            reasons[c] = "constant"
        elif not is_num and len(s) > 100 and s.nunique() >= 0.98 * len(s):
            reasons[c] = "identifier"
        elif c in raw_fields:
            raw[c] = (
                pd.to_numeric(df[c], errors="coerce") if is_num and s.dtype.kind == "O" else df[c]
            )
    for role in ("values", "events"):
        schema[role] = [c for c in schema[role] if c not in reasons]
    return raw, reasons


def _screen_table(search, origins, omitted, chosen, ignored):
    ranks = {}
    records = {}
    for row in search.records:
        c = row["feature"]
        ranks.setdefault(c, []).append(row["rank"])
        records.setdefault(c, {})[row["method"]] = row["score"]
    result = []
    for c, source in origins.items():
        result.append(
            dict(
                feature=c,
                source=source,
                score=float(np.mean([1 / r for r in ranks.get(c, [np.inf])])),
                method="auto",
                metric="mean_reciprocal_rank",
                selected=c in chosen,
                reason="selected" if c in chosen else "not_in_winner",
                **records.get(c, {}),
            )
        )
    result.sort(
        key=lambda r: (chosen.index(r["feature"]) if r["selected"] else len(chosen), -r["score"])
    )
    for c, reason in {**dict.fromkeys(ignored, "ignored"), **omitted}.items():
        if c not in origins:
            result.append(
                dict(
                    feature=c,
                    source="input",
                    method="auto",
                    metric="mean_reciprocal_rank",
                    score=0.0,
                    selected=False,
                    reason=reason,
                )
            )
    table = pd.DataFrame(
        result,
        columns=list(
            dict.fromkeys(
                ["feature", "source", "method", "metric", "score", "selected", "reason"]
                + [k for r in result for k in r]
            )
        ),
    )
    table["rank"] = np.arange(1, len(table) + 1)
    return table


class AutoSelector(TransformerMixin, BaseEstimator):
    """Choose and replay original and generated columns.

    effort adds nested discovery and model comparison stages. A schema resolves
    ambiguous column roles. It never changes the ranking or validation settings.
    Inputs must be in time order. Store this estimator as securely as the data:
    when event features win it retains limited, label-free past observations.
    """

    # Estimators persisted before 0.10.3 have no instance attribute for this option.
    tabular = False

    def __init__(self, effort="medium", *, schema=None, tabular=False):
        self.effort = effort
        self.schema = schema
        self.tabular = tabular

    def fit(self, X, y):
        """Learn on an earlier period, tune, then audit one already locked set."""
        for key in list(vars(self)):
            if key.endswith("_"):
                delattr(self, key)
        if not isinstance(self.effort, str) or self.effort not in LEVELS:
            raise ValueError("effort must be light, medium or heavy")
        if not isinstance(self.tabular, (bool, np.bool_)):
            raise ValueError("tabular must be boolean")
        if isinstance(X, BatchSource):
            with staged(X) as (frame, size):
                self._fit_frame(frame, y)
                self.sample_["staged_bytes"] = int(size)
            return self
        return self._fit_frame(X, y)

    def _fit_frame(self, X, y):
        start = perf_counter()
        full, target, removed = _labelled(X, y)
        memory = memory_limit()
        resources = automatic_resources(len(full) * len(full.columns))
        sample, labels, classes = plan(full, target, self.schema, memory, self.effort)
        frame, schema, rows = sample.frame, sample.schema, sample.rows
        a, b, cutoff = sample.a, sample.b, sample.cutoff
        thread_count = worker_count(resources, len(rows) * len(frame.columns))
        gpu = resources["gpu_free_bytes"]
        feature_batch = max(1, min(32, min(gpu) // (a * 96))) if gpu else 4
        device = resources["device"]
        if device == "cuda":
            device += ":" + resources["device_ids"]
        resources.update(threads=thread_count, feature_batch_size=feature_batch)
        self.resources_ = resources
        train = rows[:a]
        y0 = labels[:a]
        limited = []
        for role, cap in (
            ("sequences", 4),
            ("symbols", 3),
            ("links", 3),
            ("values", 4),
            ("events", 3),
        ):
            limited.extend(schema[role][cap:])
            schema[role] = schema[role][:cap]
        schema["limited"] = limited
        frame = bounded_arrays(frame, schema)
        inputs, reasons = _sources(frame, schema, train, y0)
        if self.tabular:
            self.cleaning_ = screen_columns(frame, schema["features"], rows=train)
            for row in self.cleaning_.itertuples():
                if row.selected or reasons.get(row.feature) in ("target_proxy", "identifier"):
                    continue
                inputs.pop(row.feature, None)
                reasons[row.feature] = (
                    "duplicate of " + str(row.duplicate_of)
                    if row.reason == "duplicate"
                    else row.reason
                )
            # Keep the event roles: equal current values on labelled training
            # rows do not imply identical histories on every observed event.
        reasons.update({c: "source_limit" for c in limited if c not in inputs and c not in reasons})
        frame = clean_values(frame, schema["values"])

        def restrict(s):
            return s if len(rows) == len(frame) else s.iloc[rows]

        bank = {c: restrict(s) for c, s in inputs.items()}
        origins = dict.fromkeys(bank, "input")
        steps = [
            dict(
                stage="schema",
                method="roles",
                candidates=len(full.columns),
                retained=len(inputs),
                seconds=perf_counter() - start,
                detail=f"{len(frame)} of {len(full)} rows",
            )
        ]
        clock = time_ns(frame[schema["time"]])[rows] if schema["time"] is not None else None
        search = Tournament(
            bank,
            labels,
            a,
            b,
            memory,
            None if clock is None else clock[a:b],
            weights=sample.weights,
            device=device,
            feature_batch_size=feature_batch,
        )
        operators = {}
        generation = {}
        signatures = {}
        with threadpool_limits(limits=thread_count):
            before = perf_counter()
            self.horizons_, self.drift_ = horizons(
                search, full, target, sample, labels, self.effort, list(inputs)
            )
            if len(self.horizons_):
                steps.append(
                    dict(
                        stage=self.effort,
                        method="horizons",
                        candidates=len(inputs),
                        retained=len(self.horizons_),
                        seconds=perf_counter() - before,
                        detail=tuple(self.horizons_.horizon),
                    )
                )
            for stage in LEVELS[: LEVELS.index(self.effort) + 1]:
                new = list(inputs) if stage == "light" else []
                raw = list(
                    dict.fromkeys([c for c in search.shortlist if c in inputs] + list(inputs))
                )
                for gen in proposals(
                    stage, schema, raw, len(classes) == 2, device=device, tabular=self.tabular
                ):
                    before = perf_counter()
                    result = fit_generator(
                        gen, frame, train, y0, cutoff, schema["label_available_at"]
                    )
                    op = gen.operator
                    rep = op.report_
                    generation[gen.family] = rep
                    count = rep.attrs.get("n_evaluated", len(rep))
                    steps.append(
                        dict(
                            stage=stage,
                            method=gen.family,
                            candidates=count,
                            retained=len(result),
                            seconds=perf_counter() - before,
                            detail=gen.columns,
                        )
                    )
                    if not result:
                        continue
                    if set(result).intersection(bank) or set(result).intersection(full):
                        raise ValueError("Generated column collision. Rename conflicting input")
                    operators[gen.family] = gen
                    for c, s in result.items():
                        if _proxy(s.iloc[train], y0, True):
                            reasons[c] = "target_proxy"
                            continue
                        code = _fingerprint(s.iloc[train].to_numpy(dtype=float, na_value=np.nan))
                        if code in signatures:
                            reasons[c] = "duplicate of " + signatures[code]
                            continue
                        signatures[code] = c
                        bank[c] = restrict(s)
                        origins[c] = gen.family
                        new.append(c)
                before = perf_counter()
                prev = len(search.trials)
                search.stage_search(stage, new)
                steps.append(
                    dict(
                        stage=stage,
                        method="tournament",
                        candidates=len(search.trials) - prev,
                        retained=0 if search.best is None else search.best["size"],
                        seconds=perf_counter() - before,
                        detail=() if search.best is None else search.best["features"],
                    )
                )
            winner = search.best
            proposed = list(winner["features"]) if winner else []
            before = perf_counter()
            self.redundancy_ = _auto_prune(search, proposed, self.effort)
            chosen = self.redundancy_.loc[self.redundancy_.selected, "feature"].tolist()
            dropped = self.redundancy_.loc[self.redundancy_.dropped, "feature"].tolist()
            steps.append(
                dict(
                    stage=self.effort,
                    method="redundancy",
                    candidates=len(proposed),
                    retained=len(chosen),
                    seconds=perf_counter() - before,
                    detail=tuple(dropped),
                )
            )
        audit_start = perf_counter()
        checked = audit(
            bank, labels, b, chosen, memory, clock, weights=sample.weights, threads=thread_count
        )
        used = {origins[c] for c in chosen}
        generators = [v for k, v in operators.items() if k in used]
        history = list(dict.fromkeys(c for gen in generators if gen.history for c in gen.columns))
        raw = [c for c in chosen if origins[c] == "input"]
        steps.append(
            dict(
                stage="audit",
                method=checked.iloc[0].metric,
                candidates=int(bool(chosen)),
                retained=len(chosen),
                seconds=perf_counter() - audit_start,
                detail=checked.iloc[0].decision,
            )
        )
        self._checkpoint_id_ = uuid4().hex
        self._generators_ = generators
        self._removed_ = (
            removed if not isinstance(X, pd.DataFrame) and not hasattr(X, "to_pandas") else None
        )
        self._raw_ = raw
        self._history_fields_ = history
        self._graph_days_ = 7 if "paths" in used else int("degrees" in used)
        self._counts_ = any(g.history and g.family not in {"paths", "degrees"} for g in generators)
        self._keys_ = (schema["entity"], schema["time"])
        self._context_limit_ = max(1024, memory // (2200 if self._graph_days_ else 700))
        self._context_ = build_context(
            full, history, self._keys_, self._graph_days_, self._counts_, self._context_limit_
        )
        self.schema_ = schema
        self.n_features_in_ = full.shape[1]
        self.feature_names_in_ = np.asarray(full.columns, dtype=object).copy()
        self.classes_ = classes.to_numpy()
        self.selected_features_ = chosen
        self.confirmed_features_ = chosen.copy() if checked.iloc[0].confirmed else []
        self.report_ = _screen_table(search, origins, reasons, chosen, schema["ignored"])
        self.report_.loc[self.report_.feature.isin(dropped), "reason"] = "redundant"
        self.screening_ = pd.DataFrame(
            search.records, columns=["stage", "method", "feature", "score", "rank", "reason"]
        )
        self.generation_ = generation
        self.steps_ = pd.DataFrame(steps)
        self.trials_ = pd.DataFrame(
            search.trials,
            columns=[
                "stage",
                "method",
                "features",
                "size",
                "tune_ap",
                "score",
                "advance_gain",
                "advance_se",
                "advance_threshold",
                "advanced",
            ],
        )
        for field in ("advance_gain", "advance_se", "advance_threshold"):
            self.trials_[field] = self.trials_[field].astype(float)
        self.trials_["advanced"] = self.trials_.advanced.astype("boolean")
        self.trials_["winner"] = [r is winner for r in search.trials]
        self.audit_ = checked
        self.audit_["tuning_valid"] = search.probe.valid
        self.sample_ = dict(
            input_rows=len(full),
            window_rows=len(frame),
            discovery=a,
            tuning=b - a,
            audit=len(rows) - b,
            purged=len(frame) - len(rows),
            memory_budget_bytes=memory,
            strategy=sample.strategy,
            used_rows=len(rows),
            first_position=int(sample.positions[0]),
            discovery_end=sample.boundary,
            coverage=float(len(rows) / len(full)),
            history_only=len(frame) - len(rows),
            maturity_gap_rows=sample.gaps,
            truncated=len(rows) < len(full),
            weighted_ap=sample.weights is not None,
            class_counts=[
                np.bincount(x[x >= 0], minlength=len(classes)).tolist()
                for x in (labels[:a], labels[a:b], labels[b:])
            ],
            unknown_class_rows=int(np.count_nonzero(labels < 0)),
        )
        observed = len(rows)
        scanned = observed
        if not self.horizons_.empty:
            full_pass = self.horizons_.loc[self.horizons_.horizon == "full_mi", "rows"]
            if len(full_pass):
                scanned = int(full_pass.iloc[0]) + len(rows) - a
                self.sample_["released_discovery_fraction"] = float(
                    full_pass.iloc[0] / sample.boundary
                )
            elif sample.strategy == "recent_anchor":
                scanned += int(
                    self.horizons_.loc[self.horizons_.horizon == "historical_mi", "rows"].sum()
                )
        self.sample_["screened_rows"] = int(scanned)
        self.sample_["audit_start"] = int(sample.positions[rows[b]]) if b < len(rows) else len(full)
        self.conclusion_ = f"{checked.iloc[0].decision}: {len(chosen)} features, {checked.iloc[0].metric} gain {checked.iloc[0].gain:+.5g}"
        return self

    def to_html(self, path=None):
        """Return a standalone selection report or save it to path."""
        check_is_fitted(self, "audit_")
        from .auto_report import render

        return render(self, path)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "selected_features_")
        if input_features is not None and not np.array_equal(
            input_features, self.feature_names_in_
        ):
            raise ValueError("input_features must match feature_names_in_")
        return np.array(self.selected_features_, dtype=object)

    def _chunk(self, df, context):
        if not self._generators_:
            return narrow(df, self._raw_)
        arrays = {k: [c for c in self.schema_[k] if c in df] for k in ("sequences", "symbols")}
        output = {c: df[c] for c in self._raw_}
        df = clean_values(bounded_arrays(df, arrays), self.schema_["values"])
        for gen in self._generators_:
            for name, s in gen.run(df, context).items():
                c = f"{gen.family}__{name}"
                if c in self.selected_features_:
                    output[c] = s
        return pd.DataFrame(
            {c: output[c] for c in self.selected_features_}, index=df.index, copy=False
        )

    def _input(self, X):
        frame = frame_of(X)
        if not hasattr(X, "columns") and not hasattr(X, "to_pandas"):
            if self._removed_ is not None and frame.shape[1] == self.n_features_in_ + 1:
                del frame[self._removed_]
            if frame.shape[1] != self.n_features_in_:
                raise ValueError("Arrays must preserve the fitted number and order of columns")
            frame.columns = self.feature_names_in_
        return frame

    def transform_batches(
        self, X, *, context=None, batch_size=32768, checkpoint=None, resume=False
    ):
        """Yield selected columns for a table or ordered iterator of tables.

        A local SQLite checkpoint commits the history and row cursor before
        each yield. Pass only unprocessed rows to resume, strictly after the
        committed timestamp for event features. Consume the whole iterator to
        mark the run complete. The fitted estimator is never changed.
        """
        from .auto_history import replay

        check_is_fitted(self, "selected_features_")
        yield from replay(self, X, context, batch_size, memory_limit(), checkpoint, resume)

    def checkpoint_status(self, path):
        """Read rows, batches, last_time_ns, history_rows and completed for this fit."""
        from .auto_checkpoint import checkpoint_status

        check_is_fitted(self, "selected_features_")
        return checkpoint_status(self, path)

    def transform(self, X, *, context=None):
        """Apply frozen formulas without refitting, preserving raw types, missingness and index."""
        check_is_fitted(self, "selected_features_")
        df = self._input(X)
        if set(self._raw_) - set(df):
            raise ValueError("Missing required input columns")
        if not len(df):
            return pd.DataFrame(
                {
                    c: df[c] if c in self._raw_ else pd.Series(index=df.index, dtype=float)
                    for c in self.selected_features_
                },
                index=df.index,
            )
        if not self._generators_:
            return narrow(df, self._raw_)
        if len(df) * max(1, len(self.selected_features_)) * 24 > memory_limit():
            raise MemoryError("Output may exceed memory budget. Iterate transform_batches(X)")
        parts = list(self.transform_batches(X, context=context))
        return parts[0] if len(parts) == 1 else pd.concat(parts, axis=0)


def auto_select(data, target, *, effort="medium", schema=None, tabular=False):
    """Fit a reporting AutoSelector. Use its transform or use AutoSelector in a Pipeline."""
    return AutoSelector(effort=effort, schema=schema, tabular=tabular).fit(data, target)
