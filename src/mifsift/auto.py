"""One effort control for tabular, ragged and event-stream feature discovery."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from .auto_generators import fit_generator, narrow, proposals
from .auto_schema import (
    bounded_arrays,
    clean_values,
    frame_of,
    memory_limit,
    numeric,
    periods,
    roles,
)
from .auto_search import LEVELS, Tournament, audit
from .discovery import target_proxy
from .history import time_ns
from .sequences import _fingerprint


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


def _training(df, y, schema, memory):
    # Size limits are the same at all effort levels so the incumbent is reproducible.
    # Stay on a contiguous tail: sampling individual events would change history.
    shape = roles(df.iloc[-min(96000, memory // 3200) :], schema)
    arrays = shape["sequences"] + shape["symbols"]
    bytes_per_row = 3200 + min(7, len(arrays)) * 1100 + min(40, len(shape["features"])) * 24
    # Re-indexing delayed outcomes and coercing object-valued numbers can
    # materialize fresh input vectors. Include the full width in that case.
    width = len(shape["features"])
    copies = (
        width
        if shape["label_available_at"]
        else sum(df[c].dtype.kind == "O" for c in shape["features"])
    )
    bytes_per_row += 24 * copies
    cap = min(96000, memory // bytes_per_row)
    if cap < 12:
        raise MemoryError("Automatic working set too wide. Narrow schema['features']")
    pos = max(0, len(df) - cap)
    if shape["time"] is not None and pos:
        stamps = time_ns(df[shape["time"]].iloc[pos - 1 :])
        if stamps[0] == stamps[1]:
            pos += int(np.searchsorted(stamps, stamps[0], side="right") - 1)
    df = df.iloc[pos:]
    rows, a, b, cutoff = periods(df, shape)
    target = y[pos:][rows]
    if pd.isna(target).any():
        raise ValueError("Missing target for rows with available labels")
    classes = pd.Index(pd.unique(target[:a])).sort_values()
    if not 2 <= len(classes) <= 128:
        raise ValueError(
            "Discovery period must contain 2..128 classes. Supply more training examples"
        )
    # An unseen class can invalidate evaluation, but cannot change training labels.
    labels = classes.get_indexer(target).astype(np.int32)
    return df, shape, rows, a, b, labels, classes, cutoff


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


def _carry(frame, keys, graph_days, counts):
    """Keep up to 20 events per entity plus the graph horizon, never target values."""
    entity, time = keys
    if not len(frame):
        return frame.copy()
    ticks = time_ns(frame[time])
    # Preserve history for a batch beginning exactly at the final observation.
    last_group = ticks == ticks[-1]
    keep = last_group.copy()
    if counts:
        previous = frame.iloc[~last_group]
        keep[~last_group] = (
            previous.groupby(entity, sort=False, observed=True, dropna=False).cumcount(
                ascending=False
            )
            < 20
        ).to_numpy()
    if graph_days:
        keep |= ticks >= int(ticks[-1]) - pd.Timedelta(days=graph_days).value
    return frame.iloc[np.flatnonzero(keep)].copy()


class AutoSelector(TransformerMixin, BaseEstimator):
    """Choose and replay original and generated columns.

    effort adds nested discovery and model comparison stages. A schema resolves
    ambiguous column roles. It never changes the ranking or validation settings.
    Inputs must be in time order. Store this estimator as securely as the data:
    when event features win it retains limited, label-free past observations.
    """

    def __init__(self, effort="medium", *, schema=None):
        self.effort = effort
        self.schema = schema

    def fit(self, X, y):
        """Learn on an earlier period, tune, then audit one already locked set."""
        for key in list(vars(self)):
            if key.endswith("_"):
                delattr(self, key)
        if not isinstance(self.effort, str) or self.effort not in LEVELS:
            raise ValueError("effort must be light, medium or heavy")
        start = perf_counter()
        full, target, removed = _labelled(X, y)
        memory = memory_limit()
        frame, schema, rows, a, b, labels, classes, cutoff = _training(
            full, target, self.schema, memory
        )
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
        search = Tournament(bank, labels, a, b, memory, None if clock is None else clock[a:b])
        operators = {}
        generation = {}
        signatures = {}
        with threadpool_limits(limits=2):
            for stage in LEVELS[: LEVELS.index(self.effort) + 1]:
                new = list(inputs) if stage == "light" else []
                raw = list(
                    dict.fromkeys([c for c in search.shortlist if c in inputs] + list(inputs))
                )
                for gen in proposals(stage, schema, raw, len(classes) == 2):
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
        chosen = list(winner["features"]) if winner else []
        audit_start = perf_counter()
        checked = audit(bank, labels, b, chosen, memory, clock)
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
        self._generators_ = generators
        self._removed_ = (
            removed if not isinstance(X, pd.DataFrame) and not hasattr(X, "to_pandas") else None
        )
        self._raw_ = raw
        self._history_fields_ = history
        self._graph_days_ = 7 if "paths" in used else int("degrees" in used)
        self._counts_ = any(g.history and g.family not in {"paths", "degrees"} for g in generators)
        self._keys_ = (schema["entity"], schema["time"])
        self._context_ = (
            _carry(narrow(frame, history), self._keys_, self._graph_days_, self._counts_)
            if history
            else None
        )
        self._context_limit_ = max(1024, memory // (2200 if self._graph_days_ else 700))
        self.schema_ = schema
        self.n_features_in_ = full.shape[1]
        self.feature_names_in_ = np.asarray(full.columns, dtype=object).copy()
        self.classes_ = classes.to_numpy()
        self.selected_features_ = chosen
        self.confirmed_features_ = chosen.copy() if checked.iloc[0].confirmed else []
        self.report_ = _screen_table(search, origins, reasons, chosen, schema["ignored"])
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
        )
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

    def transform_batches(self, X, *, context=None, batch_size=32768):
        """Stream rows in order. The iterator never updates the fitted state."""
        check_is_fitted(self, "selected_features_")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        frame = self._input(X)
        if set(self._raw_ + self._history_fields_) - set(frame):
            raise ValueError("Missing required input columns")
        fields = self._history_fields_
        memory = memory_limit()
        size = min(batch_size, max(1, memory // 8192))
        pending = None
        if fields and len(frame):
            time = self._keys_[1]
            first = time_ns(frame[time].iloc[:1])[0]
            if context is None:
                # A prediction batch can start at the final training timestamp.
                # Retain only earlier groups for that boundary, never the tie.
                last = time_ns(self._context_[time].iloc[-1:])[0]
                if first > last:
                    context = self._context_
                elif first == last:
                    early = time_ns(self._context_[time]) < first
                    context = self._context_.iloc[early]
                    pending = self._context_.iloc[~early]
            if context is not None:
                if set(fields) - set(context):
                    raise ValueError("Missing columns in context")
                context = clean_values(narrow(context, fields), self.schema_["values"])
                if len(context) > self._context_limit_:
                    raise MemoryError("History exceeds the automatic context limit")
                if len(context):
                    prior = time_ns(context[time])
                    if (prior[1:] < prior[:-1]).any() or prior[-1] >= first:
                        raise ValueError("context must be sorted and strictly earlier than X")
                else:
                    context = None
        else:
            context = None
        start = 0
        while start < len(frame):
            end = min(len(frame), start + size)
            if fields:
                t = time_ns(frame[time].iloc[start : min(end + 1, len(frame))])
                if (t[1:] < t[:-1]).any():
                    raise ValueError("Sort events by time before transform")
                if end < len(frame) and t[-1] == t[-2]:
                    # Never move simultaneous events into an earlier context.
                    boundary = int(t.searchsorted(t[-1]))
                    if boundary:
                        end = start + boundary
                    else:
                        end = min(start + max(size, memory // 4096), len(frame))
                        ticks = time_ns(frame[time].iloc[start : end + 1])
                        if (ticks[1:] < ticks[:-1]).any():
                            raise ValueError("Sort events by time before transform")
                        boundary = int(ticks.searchsorted(t[0], side="right"))
                        if start + boundary > end:
                            raise MemoryError("Simultaneous events exceed the safe batch size")
                        end = start + boundary
                if pending is not None:
                    # Complete the tied group before making it part of history.
                    end = min(
                        end,
                        start
                        + int(
                            time_ns(frame[time].iloc[start:end]).searchsorted(first, side="right")
                        ),
                    )
            batch = frame.iloc[start:end]
            yield self._chunk(batch, context)
            if fields and end < len(frame):
                past = clean_values(narrow(batch, fields), self.schema_["values"])
                if pending is not None:
                    past = pd.concat([pending, past], ignore_index=True)
                    pending = None
                if context is not None:
                    past = pd.concat([context, past], ignore_index=True)
                context = _carry(past, self._keys_, self._graph_days_, self._counts_)
                if len(context) > self._context_limit_:
                    raise MemoryError(
                        "Active history exceeds the context limit. Split independent entities or use manual methods"
                    )
            start = end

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


def auto_select(data, target, *, effort="medium", schema=None):
    """Fit a reporting AutoSelector. Use its transform or use AutoSelector in a Pipeline."""
    return AutoSelector(effort=effort, schema=schema).fit(data, target)
