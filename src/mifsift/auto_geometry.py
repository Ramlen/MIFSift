"""Bounded chronological neighbour snapshots for training and arbitrary replay."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .cleaning import screen_columns
from .geometry import Geometry, geometry_specs
from .history import _NAT, time_ns
from .tabular import _clock, _folds, _report


class PastNeighbors:
    """Lookup by event time, including replay of old rows and partial batches.

    The last snapshot opens at the start of tuning. No tuning or audit labels
    participate in any snapshot, even at prediction time.
    """

    def __init__(self, columns, time, effort):
        self.columns = tuple(columns)
        self.time = time
        self.effort = effort

    def fit(self, frame, train, labels, classes, cutoff, available):
        ticks, dates, self.aware = _clock(frame, self.time, available)
        blocks, cap = (6, 32) if self.effort == "medium" else (12, 128)
        cap = min(cap, 512 // len(classes))
        self.recipes = [
            dict(item, sources=self.columns, feature=f"{item['op']}__c{item['label_index']}")
            for item in geometry_specs(self.columns, classes, self.effort)
        ]
        self.report_ = _report(self.recipes, classes)
        self.report_.attrs.update(n_blocks=blocks, max_per_class=cap, n_evaluated=len(self.recipes))
        history = pd.DataFrame({c: frame[c].iloc[train] for c in self.columns}, copy=False)
        self.starts = []
        self.banks = []
        event = ticks[train]
        released = event if dates is None else dates[train]
        for _, end in _folds(cutoff, blocks, ticks[:cutoff]):
            boundary = ticks[end]
            allowed = np.flatnonzero(
                (event < boundary) & (released != _NAT) & (released < boundary)
            )
            if not len(allowed):
                continue
            checked = screen_columns(history, self.columns, rows=allowed)
            active = checked.loc[checked.selected, "feature"].tolist()
            if not active:
                continue
            bank = Geometry(active, len(classes), max_per_class=cap, memory_mb=8)
            self.banks.append(bank.fit(history, labels, rows=allowed))
            self.starts.append(boundary)
        return self

    def restrict(self, names):
        self.recipes = [s for s in self.recipes if s["feature"] in names]

    def transform(self, frame):
        if self.time not in frame or not set(self.columns).issubset(frame):
            raise ValueError("Missing time or coordinates for class geometry")
        ticks, aware = time_ns(frame[self.time], return_aware=True)
        if len(ticks) and self.aware != aware:
            raise ValueError("Inconsistent timezones for class geometry")
        which = np.searchsorted(self.starts, ticks, side="right") - 1
        values = np.full((len(frame), len(self.recipes)), np.nan)
        for i, bank in enumerate(self.banks):
            positions = np.flatnonzero(which == i)
            if len(positions):
                part = pd.DataFrame({c: frame[c].iloc[positions] for c in bank.columns}, copy=False)
                values[positions] = bank.compute(part, self.recipes)
        return pd.DataFrame(values, index=frame.index, columns=[s["feature"] for s in self.recipes])
