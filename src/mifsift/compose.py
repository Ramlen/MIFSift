"""Join explicitly typed, target-free feature builders before automatic selection."""

from itertools import tee

import numpy as np
import pandas as pd
from sklearn.base import clone

from .auto import AutoSelector, _labelled
from .auto_schema import memory_limit
from .data import _names
from .decay import DecayFeatures
from .input_checks import capture
from .intervals import TemporalFeatures
from .vectors import EmbeddingFeatures


def _columns(b):
    if isinstance(b, DecayFeatures):
        return b._columns()
    if isinstance(b, TemporalFeatures):
        return [
            v
            for v in (
                b.entity,
                b.time,
                b.decision_time,
                b.available_at,
                b.event_type,
                b.event_id,
                b.version,
            )
            if v is not None
        ]
    keys = list(b.specs)
    for spec in b.specs.values():
        keys.extend([spec.version_column, spec.available_at, spec.encoder_at])
    return [v for v in [*keys, b.time, b.entity] if v is not None]


def _combine(frame, names, extra):
    table = pd.concat([frame[list(names)], *extra], axis=1)
    if not table.columns.is_unique:
        raise ValueError("Duplicate column names across builders")
    return table


def build(op, X, y, training=False):
    if not isinstance(X, pd.DataFrame) or not op.builders:
        raise ValueError("Explicit feature builders require a DataFrame and nonempty list")
    frame, target, removed = _labelled(X, y)
    opts = dict(op.schema or {})
    if (
        set(opts) - {"mode", "time", "label_available_at", "features"}
        or opts.get("mode", "table") != "table"
    ):
        raise ValueError(
            "Use only time, label_available_at and scalar features with explicit builders"
        )
    builders = [clone(b) for b in op.builders]
    if not all(
        isinstance(b, (TemporalFeatures, EmbeddingFeatures, DecayFeatures)) for b in builders
    ):
        raise ValueError(
            "Only target-free TemporalFeatures, DecayFeatures and EmbeddingFeatures can be automatic builders"
        )
    time = opts.get("time")
    for builder in builders:
        key = getattr(builder, "decision_time", None) or builder.time
        if key and time and key != time:
            raise ValueError("Use the same decision time for all builders")
        time = key or time
    if op.split is not None:
        op.split._check(frame)
        if time and time != op.split.date_key:
            raise ValueError("Decision time differs from AsOfSplit")
        time = op.split.date_key
    if time:
        opts["time"] = time
    opts["mode"] = "table"
    inputs = _names(opts.pop("features", None))
    meta = [c for c in (time, opts.get("label_available_at")) if c is not None]
    if op.split is not None:
        meta.extend(op.split.metadata)
    if set(inputs).intersection(meta):
        raise ValueError("Time and split metadata cannot be input features")
    if op.policy is not None:
        costs = op.policy._columns()
        if set(costs).intersection(inputs + meta + [c for b in builders for c in _columns(b)]):
            raise ValueError("A cost column cannot be a builder input, feature or split key")
        if not set(costs).issubset(frame):
            raise ValueError("Missing cost column for OperatingPolicy")
        meta.extend(costs)
    # Each builder checks its own temporaries. Also bound all dense outputs
    # together, leaving room for the joined frame and subsequent selection.
    if len(frame) * sum(b._layout() for b in builders) * 8 > memory_limit() // 2:
        raise MemoryError(
            "Combined builder outputs exceed budget. Reduce builders or training rows."
        )
    values = [b.fit_transform(frame) for b in builders]
    built = [c for v in values for c in v]
    if set(built).intersection(frame):
        raise ValueError("Builder output overlaps input")
    opts["features"] = (
        [c for c in built if c.startswith("pair__")]
        + inputs
        + [c for c in built if not c.startswith("pair__")]
    )
    table = _combine(frame, dict.fromkeys(inputs + meta), values)
    inner = AutoSelector(**{**op.get_params(deep=False), "schema": opts, "builders": None})
    info = {
        c: (
            "temporal" if isinstance(builder, (TemporalFeatures, DecayFeatures)) else "embeddings",
            i,
            len(value.columns),
        )
        for i, (builder, value) in enumerate(zip(builders, values))
        for c in value
    }
    outputs = [tuple(v.columns) for v in values]
    del values
    dependencies = {
        name: tuple(_columns(builder)) for builder, cols in zip(builders, outputs) for name in cols
    }
    inner._fit_frame(table, target, builder_info=info, builder_sources=dependencies)
    discovery = vars(inner).pop("_profile_rows_")
    transform = inner.transform(table) if training else None
    for name in vars(inner):
        if name.endswith("_"):
            setattr(op, name, getattr(inner, name))
    op.builders_ = []
    op._inner_ = inner
    needed = set(inner.required_features_)
    op._extra_ = [c for c in dict.fromkeys(inputs + meta) if c in needed]
    op._removed_ = removed
    op.n_features_in_ = frame.shape[1]
    op.feature_names_in_ = frame.columns.to_numpy()
    required = set(op._extra_)
    for b, v in zip(builders, outputs):
        if needed.intersection(v):
            op.builders_.append(b)
            required.update(_columns(b))
        for i, row in op.passport_.iterrows():
            if row.feature in v:
                op.passport_.at[i, "sources"] = tuple(dict.fromkeys(_columns(b)))
                op.passport_.at[i, "formula"] = row.feature
                op.passport_.at[i, "family"] = type(b).__name__
                op.passport_.at[i, "family_seconds"] = np.nan
    op.required_features_ = [c for c in frame if c in required]
    clocks = []
    identifiers = []
    vectors = {}
    for builder in op.builders_:
        identifiers.extend(_names(builder.entity))
        clocks.append(builder.time)
        if isinstance(builder, EmbeddingFeatures):
            for name, spec in builder.specs.items():
                vectors[name] = spec.dim
                clocks.extend([spec.available_at, spec.encoder_at])
        else:
            clocks.extend([builder.decision_time, builder.available_at])
            if isinstance(builder, TemporalFeatures):
                identifiers.append(builder.event_id)
    op._input_profile_ = capture(
        frame,
        op.required_features_,
        discovery,
        identifiers=identifiers,
        clocks=clocks,
        vectors=vectors,
    )
    return transform


def apply(op, X, size):
    if type(size) is not int or size < 1:
        raise ValueError("Invalid batch size")

    def batches():
        for item in [X] if isinstance(X, pd.DataFrame) else X:
            for start in range(0, len(item), size):
                yield item.iloc[start : start + size]

    raw, *streams = tee(batches(), len(op.builders_) + 1)
    outputs = [b.transform_batches(chunks) for b, chunks in zip(op.builders_, streams)]

    def frames():
        for frame in raw:
            yield _combine(frame, op._extra_, [next(stream) for stream in outputs])

    yield from op._inner_.transform_batches(frames(), batch_size=size)
