"""Budgeted, replayable sources of candidate columns for the automatic tournament."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .auto_geometry import PastNeighbors
from .graphs import RISK, GraphSelector
from .patterns import PatternSelector
from .rules import RuleSelector
from .sequence_features import CURRENT_AGGREGATIONS
from .sequences import SequenceSelector
from .states import StateSelector, _retained_banks
from .states import _name as state_name
from .tabular import FeatureGenerator


@dataclass
class Generator:
    family: str
    operator: object
    columns: tuple
    history: bool = False

    def run(self, frame, context=None):
        if self.history:
            return self.operator.transform(frame, context=context)
        return self.operator.transform(frame)


def inputs_for(name, gen):
    """Derive both the deployment quote and the required schema from fitted recipes."""
    key = name[len(gen.family) + 2 :]
    op = gen.operator
    if gen.family.startswith("tabular_"):
        for recipe in op._recipes_:
            if recipe["feature"] == key:
                return recipe["sources"]
    elif gen.family in {"hybrid", "beam_mdl"}:
        return [atom.column for atom in op.rules_[key]]
    elif isinstance(op, SequenceSelector):
        for r in op._recipes_:
            if r.name == key:
                s = r.source
                needed = {s.entity, s.time, s.column, s.timestamps}
                if r.aggregation in CURRENT_AGGREGATIONS:
                    needed.add(s.current)
                if r.segment is not None:
                    needed.update(r.segment.by, r.segment.current)
                return [c for c in gen.columns if c in needed]
    elif isinstance(op, PatternSelector):
        for r in op._recipes_:
            if r.name == key:
                return [*op._keys_, r.source]
    elif isinstance(op, GraphSelector):
        for c, (link, _, metric) in zip(op.selected_features_, op._recipes_, strict=True):
            if c == key:
                risk = op._risk_[:2] if metric in RISK else ()
                return [*op._keys_, link, *risk]
    elif isinstance(op, StateSelector):
        for bank in op._banks_:
            for window, agg, _ in bank.features:
                if state_name(bank, window, agg) == key:
                    source = bank.source
                    return [c for c in (source.entity, source.time, source.column) if c is not None]
    else:
        # A geometry coordinate affects distances even if it is not itself an output.
        return gen.columns
    raise RuntimeError(f"No fitted recipe for {name!r}")


def retain_recipes(gen, chosen):
    """Drop unselected work after the final audit, retaining discovery reports."""
    op = gen.operator
    prefix = gen.family + "__"
    outputs = [c for c in chosen if isinstance(c, str) and c.startswith(prefix)]
    needed = {c for name in outputs for c in inputs_for(name, gen)}
    names = {name[len(prefix) :] for name in outputs}
    if isinstance(op, FeatureGenerator):
        op._recipes_ = [item for item in op._recipes_ if item["feature"] in names]
    elif isinstance(op, PastNeighbors):
        op.restrict(names)
    elif isinstance(op, RuleSelector):
        op.rules_ = {c: rule for c, rule in op.rules_.items() if c in names}
    elif isinstance(op, (SequenceSelector, PatternSelector)):
        op._recipes_ = tuple(r for r in op._recipes_ if r.name in names)
    elif isinstance(op, GraphSelector):
        op._recipes_ = tuple(
            r for c, r in zip(op.selected_features_, op._recipes_, strict=True) if c in names
        )
        if not any(r[2] in RISK for r in op._recipes_):
            op._risk_ = None
    elif isinstance(op, StateSelector):
        op._banks_ = tuple(_retained_banks(op._banks_, names))
    if hasattr(op, "selected_features_"):
        op.selected_features_ = [c for c in op.selected_features_ if c in names]
    return tuple(c for c in gen.columns if c in needed)


def proposals(stage, schema, raw, binary, device="cpu"):
    keys = [schema["entity"], schema["time"]]
    journal = keys[0] is not None
    opts = dict(entity=keys[0], time=keys[1]) if journal else {}
    common = dict(method="mi", device=device)
    values = schema["values"][:4]
    events = schema["events"][:3]
    arrays = schema["sequences"][:4]
    symbols = schema["symbols"][:3]
    links = schema["links"][:3]

    if stage == "light":
        for fields, mode in ((arrays, "arrays"), (values, "windows")):
            if fields:
                long = mode == "windows"
                op = SequenceSelector(
                    fields,
                    windows=[1, 5, 10, 20],
                    aggregations=["mean", "max", "std", "last", "trend"],
                    top_k=6,
                    **common,
                    **(opts if long else {}),
                )
                yield Generator(mode, op, tuple((keys if long else []) + fields), long)
        if binary and (symbols or (events and not values)):
            for fields, long in ((symbols, False), (events, True)):
                if not fields or (long and values):
                    continue
                op = StateSelector(
                    events=fields,
                    method="markov",
                    budget=8,
                    top_k=3,
                    max_train_events=8192,
                    device=device,
                    **(opts if long else {}),
                )
                yield Generator(
                    "event_markov" if long else "array_markov",
                    op,
                    tuple((keys if long else []) + fields),
                    long,
                )
        if binary and links:
            op = GraphSelector(
                **opts,
                links=links,
                aggregations=["pair_count", "entity_degree", "link_degree"],
                windows=["1d"],
                top_k=3,
                device=device,
            )
            yield Generator("degrees", op, tuple(keys + links), True)
        return
    if stage == "medium":
        if binary and journal and (values or events):
            op = PatternSelector(
                **opts,
                events=events or None,
                values=values or None,
                windows=[5, 10, 20],
                aggregations=["mean", "min", "max", "std", "trend", "count"],
                pattern_features=["presence"],
                budget=128,
                top_k=8,
                device=device,
            )
            yield Generator("intervals_and_patterns", op, tuple(keys + events + values), True)
        if binary and links:
            op = GraphSelector(
                **opts, links=links, windows=["7d"], max_neighbors=12, top_k=5, device=device
            )
            yield Generator("paths", op, tuple(keys + links), True)
        if binary and raw:
            op = RuleSelector(
                search="hybrid", budget=96, top_k=4, memory_mb=8, min_positives=1, device=device
            )
            yield Generator("hybrid", op, tuple(raw[:16]))
        if arrays:
            op = SequenceSelector(
                arrays,
                windows=[2, 3, 5, 10, 20],
                aggregations=["trend", "min", "sum"],
                top_k=5,
                **common,
            )
            yield Generator("array_trends", op, tuple(arrays))
        if binary and symbols:
            op = StateSelector(
                events=symbols,
                method="hmm",
                windows=[5, 10],
                budget=8,
                top_k=3,
                max_train_events=12000,
                n_iter=4,
                device=device,
            )
            yield Generator("array_hmm", op, tuple(symbols))
        return
    if binary and raw:
        op = RuleSelector(
            search="beam",
            method="mdl",
            budget=384,
            max_depth=4,
            top_k=6,
            memory_mb=12,
            device=device,
        )
        yield Generator("beam_mdl", op, tuple(raw[:24]))
    if values and events:
        op = SequenceSelector(
            values[:2],
            **opts,
            segments=events[:2],
            same_as_current=events[:2],
            max_segments=3,
            windows=[5, 10, 20],
            aggregations=["mean"],
            segment_aggregations=["sum", "count", "sum_share"],
            top_k=6,
            **common,
        )
        yield Generator("segments", op, tuple(keys + values[:2] + events[:2]), True)
    if binary and events:
        op = PatternSelector(
            **opts,
            events=events,
            method="patterns",
            max_length=4,
            max_gap=1,
            windows=[5, 10, 20],
            budget=96,
            top_k=4,
            device=device,
        )
        yield Generator("gapped", op, tuple(keys + events), True)
    if binary:
        for names, numbers, long in ((events, values, True), (symbols, arrays, False)):
            if not names and not numbers:
                continue
            op = StateSelector(
                **(opts if long else {}),
                events=names[:2] or None,
                values=numbers[:2] or None,
                windows=[5, 10, 20],
                budget=24,
                top_k=6,
                n_iter=5,
                max_train_events=20000,
                max_history=20,
                device=device,
            )
            yield Generator(
                "states" if long else "array_states",
                op,
                tuple((keys if long else []) + names[:2] + numbers[:2]),
                long,
            )


def narrow(df, names):
    return pd.DataFrame({c: df[c] for c in names}, index=df.index, copy=False)


def fit_generator(gen, df, train, target, cutoff, available):
    """Return selected generated columns for ranking. The operator never sees tuning labels."""
    op = gen.operator
    if gen.history and len(train) < cutoff:
        # Unlabelled transactions are still observations in the past of later
        # examples. Only the supervised ranking is restricted to released labels.
        past = narrow(df.iloc[:cutoff], gen.columns)
        if isinstance(op, SequenceSelector):
            op._fit_observed(past, target, train, unique=True)
        else:
            if available is None:
                available = "__mifsift_observed"
                while available in df:
                    available += "_"
                observed = df[op.time].iloc[:cutoff].copy()
            else:
                observed = df[available].iloc[:cutoff].copy()
            include = np.zeros(cutoff, dtype=bool)
            include[train] = True
            observed.iloc[~include] = pd.NaT
            past[available] = observed
            labels = np.full(cutoff, -1, dtype=target.dtype)
            labels[train] = target
            opts = {"as_of": df[op.time].iloc[cutoff]}
            if isinstance(op, GraphSelector):
                op.set_params(label_available_at=available)
            else:
                opts["label_available_at"] = available
            op.fit(past, labels, **opts)
    elif isinstance(op, SequenceSelector):
        op._fit(narrow(df, gen.columns).iloc[train], target, unique=True)
    else:
        op.fit(narrow(df, gen.columns).iloc[train], target)
    if not gen.operator.selected_features_:
        return {}
    built = gen.run(df)
    return {f"{gen.family}__{name}": s for name, s in built.items()}
