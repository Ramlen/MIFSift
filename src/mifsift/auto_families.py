"""Compare generator families on a common, strictly pre-audit validation period."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations, islice

import numpy as np
import pandas as pd

from .auto_policy import _wins
from .auto_search import _delete_scores, _paired_se

_FIELDS = [
    "candidate",
    "families",
    "features",
    "size",
    "generated",
    "builder_width",
    "matrix_bytes",
    "tune_ap",
    "score",
    "block_ap",
    "delta",
    "block_se",
    "threshold",
    "last_delta",
    "wins",
    "permutation_wins",
    "permutations",
    "reason",
    "winner",
    "selected",
    "worst_delete_gain",
]


def _support(probe):
    """Smallest effective class count in one of the held-out tuning blocks."""
    truth = probe.y[probe.start :]
    smallest = len(truth)
    for block in probe.groups:
        labels = truth[block]
        if probe.eval_weight is None:
            sizes = np.bincount(labels, minlength=len(probe.keys))
        else:
            # Kish effective counts within each class, invariant to rescaling.
            weights = probe.eval_weight[block]
            weights = weights / max(weights.max(initial=0), np.finfo(float).tiny)
            total = np.bincount(labels, weights=weights, minlength=len(probe.keys))
            squares = np.bincount(labels, weights=weights**2, minlength=len(probe.keys))
            sizes = np.divide(total**2, squares, where=squares > 0, out=np.zeros_like(total))
        smallest = min(smallest, sizes.min())
    return float(smallest)


def _stability_choice(current, choice, changes, costlier):
    """Guard only a qualified incumbent, never restore rejected features."""
    if len(changes) < 2 or not np.isfinite(changes).all():
        return None
    blocks = np.subtract(choice["block_ap"], current["block_ap"])
    if len(blocks) < 2 or not np.isfinite(blocks).all():
        return None
    if (
        choice["score"] < current["score"]
        and choice["tune_ap"] < current["tune_ap"]
        and np.all(blocks < 0)
        and np.all(changes < 0)
    ):
        return "dominated"
    if costlier and (changes.min() <= 0 or np.median(blocks) <= 0 or blocks[-1] < 0):
        return "fragile_expansion"
    return None


def _group(family):
    if family.startswith("tabular_"):
        return "formulas"
    if family.startswith("geometry_"):
        return "geometry"
    if family in {"degrees", "paths"}:
        return "graph"
    if family in {"hybrid", "beam_mdl"}:
        return "rules"
    return "history"


def _dependencies(name, operator):
    """Use actual recipes for rules and formulas, not the discovery shortlist."""
    key = name[len(operator.family) + 2 :]
    if operator.family.startswith("tabular_"):
        for recipe in operator.operator._recipes_:
            if recipe["feature"] == key:
                return recipe["sources"]
    elif operator.family in {"hybrid", "beam_mdl"}:
        return [atom.column for atom in operator.operator.rules_[key]]
    return operator.columns


def _pool(search, live, groups, effort, excluded, diagnostics=None):
    # Discovery ranks only. Several stages can contribute a rank for the same field.
    ranks = defaultdict(float)
    for row in search.records:
        ranks[row["feature"]] += 1 / max(1, row["rank"])
    bucket = defaultdict(list)
    for c, families in groups.items():
        if c not in excluded:
            bucket[families].append(c)
    for names in bucket.values():
        names.sort(key=lambda c: -ranks[c])

    def key(names):
        return tuple(sorted({k for c in names for k in groups[c]}))

    existing = {}
    challengers = []
    for trial in search.trials:
        fields = trial["features"]
        if excluded.intersection(fields):
            continue
        category = key(fields)
        if trial.get("method") in ("replicated_xi", "joint_xi"):
            challengers.append((category, trial))
            continue
        if category not in existing or trial["score"] > existing[category]["score"]:
            existing[category] = trial
    # A specialist can win the first tournament on its own merits. When
    # it did not, it must not lower the reference AP for admitting a
    # generated family merely because it was more stable across blocks.
    for category, trial in challengers:
        ref = existing.get(category)
        if ref is not None and trial["score"] <= ref["score"]:
            continue
        if ref is not None and trial["tune_ap"] < ref["tune_ap"]:
            if diagnostics is not None:
                diagnostics.setdefault("protected_references", []).append(
                    (ref["method"], trial["method"], ref["tune_ap"], trial["tune_ap"])
                )
            continue
        existing[category] = trial

    # Preserve the reviewed proposal when it is already raw. If raw features
    # were crowded out of the first tournament, give them a dedicated fit.
    if not key(live) or not bucket.get(()):
        base = live
    elif () in existing:
        base = existing[()]["features"]
    else:
        base = tuple(bucket[()][:8])
    yield "reference", base
    yield "incumbent", live
    # Compare like with like when several builders were pooled in the
    # initial winner. Dropping one family preserves the other recipes.
    if len(key(live)) > 1:
        for held in key(live):
            yield "ablation", tuple(c for c in live if held not in groups[c])
    width = {"light": 1, "medium": 2, "heavy": 4}[effort]
    singles = []
    for family, cols in bucket.items():
        if not family:
            continue
        # A family with a fitted finalist can reuse the original model score.
        if family in existing:
            yield "finalist", existing[family]["features"]
        if len(family) == 1:
            singles.append(cols[0])
        if family not in existing or effort != "light":
            yield "add", tuple(dict.fromkeys((*base, *cols[:width])))
        if family in (("temporal",), ("embeddings",), ("history",)):
            yield "standalone", (cols[0],)
        if effort == "heavy":
            yield "standalone", tuple(cols[:width])
    if len(singles) > 1:
        yield "joint", tuple(dict.fromkeys((*base, *singles)))
        if effort != "light":
            yield "compact", tuple(singles)
        if effort == "heavy":
            for pair in islice(combinations(singles, 2), 4):
                yield "pair", tuple(dict.fromkeys((*base, *pair)))


def compete(search, proposed, origins, operators, builder_info, excluded, effort, mode, budget):
    """Return one locked proposal, deterministic diagnostics and the fit cost."""
    p = search.probe
    live = tuple(proposed)
    fits = p.fits
    diagnostics = {}

    def finish(status, rows=(), result=live):
        report = pd.DataFrame(rows, columns=_FIELDS)
        report.attrs.update(mode=mode, status=status, fits=p.fits - fits, rows=len(p.y) - p.start)
        report.attrs.update(diagnostics)
        return list(result), report

    if mode == "off" or not live or not p.valid:
        return finish("disabled" if mode == "off" else "no_tuning")
    if not operators and not builder_info:
        return finish("no_families")

    groups, builders = {}, {}
    for c, family in origins.items():
        if family == "input":
            source = (c,)
            families = set()
        else:
            source = _dependencies(c, operators[family]) if builder_info else ()
            families = {_group(family)}
        upstream = {builder_info[col] for col in source if col in builder_info}
        families.update(name for name, _, _ in upstream)
        groups[c] = tuple(sorted(families))
        builders[c] = upstream
    if not any(group for c, group in groups.items() if c not in excluded):
        return finish("no_families")

    candidates = []
    seen = set()
    for kind, names in _pool(search, live, groups, effort, excluded, diagnostics):
        if not names or frozenset(names) in seen:
            continue
        seen.add(frozenset(names))
        matrix = len(p.y) * len(names) * 8
        upstream = set().union(*(builders[c] for c in names))
        candidates.append(
            dict(
                candidate=kind,
                families=tuple(sorted({k for c in names for k in groups[c]})),
                features=names,
                size=len(names),
                generated=sum(bool(groups[c]) for c in names),
                builder_width=sum(width for _, _, width in upstream),
                matrix_bytes=matrix,
                tune_ap=np.nan,
                score=np.nan,
                block_ap=(),
                delta=np.nan,
                block_se=np.nan,
                threshold=np.nan,
                last_delta=np.nan,
                wins=0,
                permutation_wins=0,
                permutations=0,
                reason="memory",
                winner=False,
                selected=False,
                worst_delete_gain=np.nan,
            )
        )
    # The proxy already holds a bounded cache. Never allocate a second bank
    # of generated features. Skip new designs too wide for temporary copies.
    base = candidates[0]
    if base["matrix_bytes"] * 4 > budget:
        for row in candidates:
            row["selected"] = row["features"] == live
        return finish("memory", candidates)
    raw_score, reference, blocks = p.evaluate(base["features"], include_blocks=True)
    base.update(
        score=raw_score,
        tune_ap=reference,
        block_ap=tuple(blocks),
        delta=0.0,
        last_delta=0.0,
        reason="reference",
    )
    threshold_factor = max(1.0, np.sqrt(2 * np.log(max(1, len(candidates) - 1))))
    approved = []
    # Store only up to eight AP values per design. Reuse them for every
    # paired comparison, even if the bounded prediction cache has evicted it.
    deletions = {}

    def deleted(row):
        key = row["features"]
        if key not in deletions:
            deletions[key] = _delete_scores(p.y[p.start :], p.predict(key), p.time, p.eval_weight)
        return deletions[key]

    for row in candidates[1:]:
        if row["matrix_bytes"] * 4 > budget:
            continue
        names = row["features"]
        score, ap, scores = p.evaluate(names, include_blocks=True)
        differences = scores - blocks
        valid = differences[np.isfinite(differences)]
        delta = ap - reference
        row.update(
            tune_ap=ap,
            score=score,
            block_ap=tuple(scores),
            delta=delta,
            last_delta=differences[-1],
            wins=int(np.sum(valid > 0)),
        )
        if not (delta > 0 and ap > p.score(())[1]):
            row["reason"] = "no_gain"
        elif score <= raw_score:
            row["reason"] = "complexity"
        elif len(valid) < 2 or not (np.median(valid) > 0 and differences[-1] >= 0):
            row["reason"] = "unstable_gain"
        else:
            changes = deleted(row) - deleted(base)
            se = _paired_se(changes)
            row.update(
                block_se=se,
                threshold=threshold_factor * se,
                worst_delete_gain=changes.min() if np.isfinite(se) else np.nan,
            )
            if np.isfinite(se) and delta > row["threshold"]:
                row["reason"] = "passed"
                approved.append(row)
            else:
                row["reason"] = "uncertain_gain"

    best = base
    if approved:
        leader = max(approved, key=lambda row: row["score"])

        # Among close gains prefer fewer required builders and narrower
        # matrices. A machine's transient timing must never decide the winner.
        def cost(row):
            return (
                row["builder_width"],
                len(row["families"]),
                row["generated"],
                row["matrix_bytes"],
            )

        # A family must justify its own incremental cost, not merely benefit
        # from a second strong family. Compare like-for-like on tuning only.
        best = leader
        simpler = [
            r
            for r in approved
            if cost(r) < cost(leader) and leader["delta"] - r["delta"] <= 0.1 * leader["delta"]
        ]
        for other in sorted(simpler, key=lambda r: (cost(r), -r["score"])):
            gap = leader["delta"] - other["delta"]
            if gap <= 0 or leader["score"] - other["score"] <= min(
                leader["block_se"], 0.1 * leader["delta"]
            ):
                best = other
                break
        if best is leader and simpler:
            other = max(simpler, key=lambda row: row["score"])
            advantage = np.subtract(leader["block_ap"], other["block_ap"])
            se = _paired_se(deleted(leader) - deleted(other))
            if not (
                leader["delta"] - other["delta"] > threshold_factor * se
                and np.nanmedian(advantage) > 0
                and advantage[-1] >= 0
            ):
                best = other
        if best is not leader:
            leader["reason"] = "prefer_simpler"

        # A few rare examples can decide a large contest. Use the same
        # diagnostics on the proposed switch, not just against the raw base.
        current = next((r for r in approved if r["features"] == live), None)
        thin = False
        if effort == "heavy":
            support = _support(p)
            thin = support < len(candidates) - 1
            diagnostics.update(min_class_support=support, sparse=thin)

        def guarded(choice):
            if not thin or current is None or choice is current:
                return False
            changes = deleted(choice) - deleted(current)
            reason = _stability_choice(current, choice, changes, cost(choice) > cost(current))
            if reason:
                diagnostics.update(
                    guard=reason,
                    switch_min=float(changes.min()),
                    switch_max=float(changes.max()),
                )
                choice["reason"] = reason
                current["reason"] = "stable_incumbent"
            return bool(reason)

        # Reuse the pre-existing compact-policy permutation guard. When the
        # cheaper option loses AP, check whether the leading predictor actually
        # relies on the omitted fields. A heuristic, not a significance test.
        strongest = max(approved, key=lambda row: row["tune_ap"])
        omitted = set(strongest["features"]) - set(best["features"])
        if guarded(best):
            best = current
        elif (
            omitted
            and cost(best) < cost(strongest)
            and strongest["delta"] > best["delta"]
            and (strongest["score"] > best["score"] or strongest["tune_ap"] == 1)
        ):
            names = strongest["features"]
            wins, total = _wins(p, names, omitted, p.predict(names))
            strongest.update(permutation_wins=wins, permutations=total)
            if wins == total and guarded(strongest):
                best = current
            elif wins == total:
                best["reason"] = "extra_signal"
                best = strongest
                best["reason"] = "protected"
    else:
        # Removing a generator can *increase* serving width. Without a
        # qualified challenger, do not switch to a strictly dominated raw
        # design. This protects the reviewed incumbent only, never a new fit.
        for incumbent in candidates:
            if (
                incumbent["candidate"] == "incumbent"
                and incumbent["size"] < base["size"]
                and incumbent["tune_ap"] > max(reference, p.score(())[1])
                and incumbent["score"] > raw_score
            ):
                incumbent["reason"] = "compact_incumbent"
                best = incumbent
                break
    best["winner"] = True
    chosen = best["features"] if mode == "auto" else live
    for row in candidates:
        row["selected"] = set(row["features"]) == set(chosen)
    return finish("compared" if len(candidates) > 1 else "single", candidates, chosen)
