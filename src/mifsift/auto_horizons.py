"""Independent discovery horizons, scored later by the same tuning tournament."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .auto_history import _reverse_blocks
from .auto_sampling import _released
from .history import time_ns
from .stream import select_stream


def _eligible(full, target, sample, fields):
    # A delayed label is an outcome only after release. Mask at the original
    # boundary irrespective of where a sampled block starts or ends.
    clock = sample.schema["time"]

    cut = sample.boundary
    stamp = time_ns(full[clock].iloc[cut : cut + 1])[0]

    keys = [clock, sample.schema["label_available_at"]]
    pair = pd.DataFrame({c: full[c].iloc[:cut] for c in keys}, copy=False)
    # A fixed delay usually leaves a contiguous eligible prefix. Prove this
    # in one narrow pass before using the fast full-table counter.
    prefix = 0
    for block in _reverse_blocks(pair, keys, 262144):
        _, mask = _released(block, sample.schema, 0, len(block), stamp)
        n = int(mask.sum())
        if (prefix and n != len(mask)) or (n and not mask[:n].all()):
            break
        prefix += n
    else:
        return full.iloc[:prefix], target[:prefix]
    key = "__outcome"
    while key in full:
        key += "_"

    def read():
        for start in range(0, cut, 65536):
            end = min(start + 65536, cut)
            _, mask = _released(full, sample.schema, start, end, stamp)
            if mask.any():
                block = pd.DataFrame({c: full[c].iloc[start:end] for c in fields}, copy=False)
                block[key] = target[start:end]
                yield block.iloc[mask]

    return read, key


def horizons(search, full, target, sample, labels, effort, fields):
    summary = []
    ranks = {}
    if sample.strategy == "full" or effort == "light" or not fields:
        return pd.DataFrame(), pd.DataFrame()
    discrete = all(full[c].dtype == np.dtype("uint8") for c in fields)

    def measure(name, stage, frame, outcome, n):
        if not callable(frame):
            n = len(frame)
            if n <= 1000000 and len(pd.unique(outcome)) < 2:
                return
        report = select_stream(
            frame,
            outcome,
            features=fields,
            method="mi",
            top_k=12,
            discrete=discrete,
            device=search.device,
        )
        scores = report.sort_values("rank")
        order = scores.loc[
            np.isfinite(scores.score) & ~scores.reason.isin(["constant", "redundant"]), "feature"
        ].tolist()
        if not order:
            return
        search.horizons.setdefault(stage, []).append((name, order))
        ranks[name] = dict(zip(order, range(1, len(order) + 1)))
        summary.append(
            dict(
                horizon=name,
                stage=stage,
                rows=int(report.attrs.get("mifsift", {}).get("n_rows", n)),
                leader=order[0],
                score=float(scores.score.iloc[0]),
            )
        )
        for row in scores.itertuples():
            if np.isfinite(row.score):
                search.records.append(
                    dict(
                        stage=stage,
                        method=name,
                        feature=row.feature,
                        rank=int(row.rank),
                        score=float(row.score),
                        reason=row.reason,
                    )
                )

    a = sample.a
    if sample.strategy == "recent_anchor":
        end = int(sample.positions[0])
        first = max(0, end - a)
        if end - first > 1:
            measure("historical_mi", "medium", full.iloc[first:end], target[first:end], end - first)
        mid = 0
    else:
        mid = sample.recent_start or a // 2
    for name, lo, hi in (("recent_mi", mid, a), ("historical_mi", 0, mid)):
        if hi > lo:
            frame = pd.DataFrame({c: search.values[c].iloc[lo:hi] for c in fields}, copy=False)
            measure(name, "medium", frame, labels[lo:hi], hi - lo)
    if effort == "heavy":
        cut = sample.boundary
        frame, y = (
            _eligible(full, target, sample, fields)
            if sample.schema["label_available_at"] is not None
            else (full.iloc[:cut], target[:cut])
        )
        measure("full_mi", "heavy", frame, y, cut)
    drift = pd.DataFrame(ranks).rename_axis("feature").reset_index()
    if {"recent_mi", "historical_mi"} <= set(drift):
        drift["rank_gain"] = drift.historical_mi - drift.recent_mi
    return pd.DataFrame(summary), drift
