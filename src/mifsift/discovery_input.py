"""Replay frozen feature generators on an independent selection sample."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import _names
from .history import time_ns


def replay(data, target, features, discovery, context):
    """Do not fit using any label from the three recommendation periods."""
    if discovery is None:
        if context is not None:
            raise ValueError("context requires discovery")
        return data, features, {}
    from .graphs import GraphSelector
    from .patterns import PatternSelector
    from .rules import RuleSelector, _frame
    from .states import StateSelector

    operators = discovery if isinstance(discovery, (list, tuple)) else [discovery]
    if not operators or any(
        not isinstance(op, (RuleSelector, PatternSelector, GraphSelector, StateSelector))
        for op in operators
    ):
        raise ValueError(
            "discovery expects fitted RuleSelector, PatternSelector, GraphSelector or StateSelector instances"
        )
    frame = _frame(data)
    if isinstance(target, (str, int, np.integer)):
        target_column = target
    elif (
        isinstance(target, pd.Series) and target.name in frame and target.equals(frame[target.name])
    ):
        target_column = target.name
    else:
        target_column = None
    raw = frame.copy(deep=False)
    if target_column is not None and target_column in raw:
        del raw[target_column]
    result = dict(frame.items())
    names = _names(features)
    times = {}
    has_journal = False
    for op in operators:
        if isinstance(op, (PatternSelector, GraphSelector, StateSelector)):
            op.get_feature_names_out()
            entity, key = op._keys_
            has_journal |= entity is not None
            if key is not None and key not in raw:
                raise ValueError(f"Missing event time column {key!r}")
            if key is not None and key not in times:
                ticks = time_ns(raw[key])
                if np.any(ticks[1:] < ticks[:-1]):
                    raise ValueError("Sort events by time before recommendation")
                times[key] = ticks
            view = raw
            if isinstance(op, GraphSelector) and op._risk_ is not None and op._risk_[0] in raw:
                # In replay even a second copy of fresh outcomes must never update the graph.
                view = raw.copy(deep=False)
                del view[op._risk_[0]]
            generated = op.transform(view, context=context if entity is not None else None)
        else:
            generated = op.transform(raw)
        for name, values in generated.items():
            if name in result:
                raise ValueError(f"Generated column already exists: {name!r}")
            names.append(name)
            result[name] = values
    if not has_journal and context is not None:
        raise ValueError("context requires a PatternSelector or another journal generator")
    if not names:
        raise ValueError("Discovery yielded no candidates. Check selected_features_ first")
    return pd.DataFrame(result, index=frame.index, copy=False), names, times


def validate_periods(times, parts):
    for ticks in times.values():
        for earlier, later in zip(parts, parts[1:]):
            if ticks[earlier[-1]] >= ticks[later[0]]:
                raise ValueError("Keep simultaneous events in one period using split")
