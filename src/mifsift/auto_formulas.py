"""Bounded tabular proposals parallel to the ordinary selection tournament."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .api import select
from .auto_generators import Generator, narrow
from .auto_geometry import PastNeighbors
from .auto_schema import numeric
from .tabular import FeatureGenerator

_LIMITS = {"light": (8, 24, 4), "medium": (12, 72, 6), "heavy": (20, 160, 8)}


def formulas(
    stage,
    raw,
    screen,
    schema,
    df,
    train,
    labels,
    classes,
    cutoff,
    memory,
    cfg,
    *,
    tabular=True,
    geometry=True,
    pair_plan=None,
):
    width, budget, top = _LIMITS[stage]
    cols = screen.sources(raw, stage, width)
    if not cols:
        return
    # Formula ranking runs on a much smaller sample than the general
    # tournament. Amortise the Data/MI setup over more columns when possible.
    batch = min(32, max(cfg.feature_batch_size, memory // (16 * 64 * min(len(train), 16384))))
    if tabular:
        op = FeatureGenerator(
            effort=stage, budget=budget, top_k=top, config=replace(cfg, feature_batch_size=batch)
        )
        # Reuse the time- and maturity-purged screen from the outer training
        # segment. A second split by row position would lose that contract.
        op._learn(narrow(df, cols).iloc[train], labels, False, pair_plan=pair_plan)
        gen = Generator("tabular_" + stage, op, tuple(cols))
        yield gen, gen.run(df)
    if stage == "light" or not geometry:
        return
    clock = schema["time"]
    # Geometry is replayable on any slice only with an explicit event clock.
    numbers = [
        c
        for c in cols
        if numeric(screen.bank[c]) and not pd.api.types.is_bool_dtype(screen.bank[c])
    ]
    limit = 5 if stage == "medium" else 10
    reason = None
    if clock is None:
        reason = "no_time"
    elif not numbers:
        reason = "no_coordinates"
    elif (
        len(classes) > 8
        or len(df) * len(classes) * (3 if stage == "medium" else 6) * 24 > memory // 6
    ):
        reason = "geometry_budget"
    if reason:
        yield None, reason
        return
    coords = numbers[:limit]
    op = PastNeighbors(coords, clock, stage).fit(
        df, train, labels, classes, cutoff, schema["label_available_at"]
    )
    gen = Generator("geometry_" + stage, op, tuple([clock, *coords]))
    made = gen.run(df)
    report = op.report_
    scores = select(made.iloc[train], labels, method="mi", config=cfg, device="cpu").set_index(
        "feature"
    )
    report["score"] = report.feature.map(scores.score)
    report["metric"] = report.feature.map(scores.metric)
    report["coverage"] = report.feature.map(made.iloc[train].notna().mean())
    report["rank"] = report.score.rank(ascending=False, method="first", na_option="bottom").astype(
        int
    )
    report["selected"] = (
        (report["rank"] <= (2 if stage == "medium" else 4))
        & (report.score > 0)
        & (report.coverage > 0)
    )
    report["reason"] = np.where(report.selected, "selected", "outside_top_k")
    names = report.loc[report.selected, "feature"].tolist()
    op.restrict(names)
    yield gen, made[names]


def retain_recipes(generator, chosen):
    """Do not require, compute or keep formulas dropped during the tournament."""
    op = generator.operator
    prefix = generator.family + "__"
    names = [c[len(prefix) :] for c in chosen if isinstance(c, str) and c.startswith(prefix)]
    if isinstance(op, FeatureGenerator):
        op._recipes_ = [item for item in op._recipes_ if item["feature"] in names]
        op.selected_features_ = [item["feature"] for item in op._recipes_]
    if isinstance(op, PastNeighbors):
        op.restrict(names)
    if generator.family in ("hybrid", "beam_mdl"):
        op.rules_ = {c: rule for c, rule in op.rules_.items() if c in names}
        op.selected_features_ = list(op.rules_)
