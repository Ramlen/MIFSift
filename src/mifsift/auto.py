"""One effort control for tabular, ragged and event-stream feature discovery."""

from __future__ import annotations

from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from .auto_cleaning import CandidateScreen
from .auto_families import compete
from .auto_formulas import formulas, retain_recipes
from .auto_generators import fit_generator, narrow, proposals
from .auto_history import _carry as _carry
from .auto_history import build_context
from .auto_horizons import horizons
from .auto_passport import passports
from .auto_policy import GenerationPolicy, block_scores
from .auto_review import review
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
from .decision import OperatingPolicy, _Contest
from .discovery import target_proxy
from .history import time_ns
from .input_checks import CheckedInputs, capture
from .redundancy import _auto_prune
from .resources import automatic_resources, worker_count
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


class AutoSelector(TransformerMixin, CheckedInputs, BaseEstimator):
    """Choose and replay original and generated columns.

    effort adds nested discovery and model comparison stages. A schema resolves
    ambiguous column roles. It never changes the ranking or validation settings.
    Inputs must be in time order. Store this estimator as securely as the data:
    event features can retain past observations and class geometry retains
    time-bounded, class-specific reference points.
    """

    # Estimators persisted before 0.10.3 have no instance attribute for this option.
    tabular = False
    generation = "always"
    on_unconfirmed = "warn"
    review = "off"
    split = None
    builders = None
    family_tournament = "off"
    policy = None
    search_mode = "full"
    positive_label = None
    pair_search = "ordered"

    def __init__(
        self,
        effort="medium",
        *,
        schema=None,
        tabular=True,
        generation="auto",
        on_unconfirmed="warn",
        review="auto",
        split=None,
        builders=None,
        family_tournament="auto",
        policy=None,
        search_mode="adaptive",
        positive_label=None,
        pair_search="auto",
    ):
        self.effort = effort
        self.schema = schema
        self.tabular = tabular
        self.generation = generation
        self.on_unconfirmed = on_unconfirmed
        self.review = review
        self.split = split
        self.builders = builders
        self.family_tournament = family_tournament
        self.policy = policy
        self.search_mode = search_mode
        self.positive_label = positive_label
        self.pair_search = pair_search

    def __sklearn_is_fitted__(self):
        return hasattr(self, "audit_")

    def _reset(self):
        for key in list(vars(self)):
            if key.endswith("_"):
                delattr(self, key)
        if not isinstance(self.effort, str) or self.effort not in LEVELS:
            raise ValueError("effort must be light, medium or heavy")
        if not isinstance(self.tabular, (bool, np.bool_)):
            raise ValueError("tabular must be boolean")
        if not isinstance(self.pair_search, str) or self.pair_search not in (
            "auto",
            "ordered",
            "guided",
        ):
            raise ValueError("pair_search must be auto, ordered or guided")
        if not isinstance(self.generation, str) or self.generation not in ("auto", "always", "off"):
            raise ValueError("generation must be auto, always or off")
        if not isinstance(self.on_unconfirmed, str) or self.on_unconfirmed not in ("warn", "raise"):
            raise ValueError("on_unconfirmed must be warn or raise")
        if not isinstance(self.review, str) or self.review not in ("auto", "report", "off"):
            raise ValueError("review must be auto, report or off")
        if not isinstance(self.family_tournament, str) or self.family_tournament not in (
            "auto",
            "report",
            "off",
        ):
            raise ValueError("family_tournament must be auto, report or off")
        if self.policy is not None and not isinstance(self.policy, OperatingPolicy):
            raise ValueError("policy must be an OperatingPolicy or None")
        if self.search_mode not in ("adaptive", "full"):
            raise ValueError("search_mode must be adaptive or full")

    def fit(self, X, y):
        """Learn on an earlier period, tune, then audit one already locked set."""
        self._reset()
        if self.builders is not None:
            from .compose import build

            build(self, X, y)
            return self
        if isinstance(X, BatchSource):
            with staged(X) as (frame, size):
                self._fit_frame(frame, y)
                self.sample_["staged_bytes"] = int(size)
            return self
        return self._fit_frame(X, y)

    def _fit_frame(self, X, y, *, builder_info=None, builder_sources=None):
        start = perf_counter()
        full, target, removed = _labelled(X, y)
        input_columns = full.columns
        prices = {}
        if self.policy is not None:
            full = full.copy(deep=False)
            for name in self.policy._columns():
                if name not in full:
                    raise ValueError(f"Missing cost column {name!r}")
                prices[name] = full[name]
                del full[name]
        memory = memory_limit()
        resources = automatic_resources(len(full) * len(full.columns))
        sample, labels, classes = plan(
            full,
            target,
            self.schema,
            memory,
            self.effort,
            self.split,
            positive_label=self.positive_label,
        )
        contest = None
        if self.policy is not None:
            if len(classes) != 2 or (labels < 0).any():
                raise ValueError("OperatingPolicy requires two known binary classes")
            contest = _Contest(self.policy, prices, sample)
        frame, schema, rows = sample.frame, sample.schema, sample.rows
        a, b, cutoff = sample.a, sample.b, sample.cutoff
        thread_count = worker_count(resources, len(rows) * len(frame.columns), training_rows=a)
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
        available = schema["label_available_at"]
        release = time_ns(frame[available].iloc[rows[:b]]) if available is not None else None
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
            search_mode=self.search_mode,
        )
        operators = {}
        generation = {}
        screening = CandidateScreen(bank, y0, memory)
        omitted = {}
        selected_formulas = {}
        self.geometry_ = {}
        self.nonlinear_report_ = pd.DataFrame()
        policy = GenerationPolicy(self.generation, bool(schema["events"] and schema["values"]))

        def process(gen, result, stage, new, *, tabular=False):
            rep = gen.operator.report_
            generation[gen.family] = rep
            if set(result).intersection(bank) or set(result).intersection(full):
                raise ValueError("Generated column collision. Rename conflicting input")
            operators[gen.family] = gen
            if tabular:
                lookup = rep.set_index("feature")
            count = 0
            for c, s in result.items():
                values = restrict(s)
                keep, reason, rep_name = screening.inspect(
                    stage, gen.family, c, values, _proxy(values.iloc[:a], y0, True)
                )
                if not keep and c not in screening.alternatives:
                    reasons[c] = reason
                    omitted[c] = gen.family
                    # A rule may reproduce a previously proposed formula.
                    # Give its existing representative a place in the joint
                    # ranking without allocating or scoring the duplicate.
                    if not tabular and reason.startswith("duplicate of "):
                        if rep_name in selected_formulas and rep_name not in new:
                            new.append(rep_name)
                            del selected_formulas[rep_name]
                    continue
                bank[c] = values
                origins[c] = gen.family
                if not keep:
                    reasons[c] = reason
                    continue
                count += 1
                if tabular:
                    row = lookup.loc[c[len(gen.family) + 2 :]]
                    selected_formulas[c] = float(row.score)
                    search.records.append(
                        dict(
                            stage=stage,
                            method="mi",
                            feature=c,
                            score=float(row.score),
                            rank=int(row["rank"]),
                            reason="selected",
                        )
                    )
                else:
                    new.append(c)
            return count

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
                old_alternatives = set(screening.swaps)
                for gen in proposals(stage, schema, raw, len(classes) == 2, device=device):
                    if not policy.allow(stage, gen.family, search):
                        continue
                    before = perf_counter()
                    result = fit_generator(
                        gen, frame, train, y0, cutoff, schema["label_available_at"]
                    )
                    retained = process(gen, result, stage, new)
                    rep = gen.operator.report_
                    steps.append(
                        dict(
                            stage=stage,
                            method=gen.family,
                            candidates=rep.attrs.get("n_evaluated", len(rep)),
                            retained=retained,
                            seconds=perf_counter() - before,
                            detail=gen.columns,
                        )
                    )
                before = perf_counter()
                prev = len(search.trials)
                if stage == "heavy" and inputs and not search.stop_expansion:
                    from .auto_preview import ranked_signals

                    self.nonlinear_report_ = ranked_signals(search, inputs, clock, release)
                    extra = self.nonlinear_report_
                    search.specialists = extra.loc[extra.proposed.astype(bool), "feature"].tolist()
                search.stage_search(stage, new)
                if stage == "light":
                    policy.assess(
                        search,
                        inputs,
                        None if clock is None else clock[:a],
                        release,
                        memory,
                        pair_effort=self.effort
                        if self.tabular and self.pair_search != "ordered"
                        else None,
                        tails=self.pair_search == "guided",
                    )
                elapsed = perf_counter() - before
                make_table = make_geometry = False
                if self.tabular and raw:
                    make_table = policy.allow(stage, "tabular_" + stage, search)
                    if stage != "light":
                        if clock is None:
                            self.geometry_[stage] = "no_time"
                            policy.actions.append([stage, "geometry_" + stage, "skip", "no_time"])
                        else:
                            make_geometry = policy.allow(stage, "geometry_" + stage, search)
                            if not make_geometry:
                                self.geometry_[stage] = policy.actions[-1][-1]
                if make_table or make_geometry:
                    if policy.kind == "interaction":
                        raw = list(dict.fromkeys(policy.pair + raw))
                    before = perf_counter()
                    for gen, result in formulas(
                        stage,
                        raw,
                        screening,
                        schema,
                        frame,
                        train,
                        y0,
                        classes,
                        cutoff,
                        memory,
                        search.cfg,
                        tabular=make_table,
                        geometry=make_geometry,
                        pair_plan=policy.pair_plan,
                    ):
                        if gen is None:
                            self.geometry_[stage] = result
                            policy.actions[-1][2:] = ["skip", result]
                            continue
                        if gen.family.startswith("geometry_"):
                            self.geometry_[stage] = "evaluated"
                        result = {f"{gen.family}__{name}": s for name, s in result.items()}
                        retained = process(gen, result, stage, new, tabular=True)
                        rep = gen.operator.report_
                        steps.append(
                            dict(
                                stage=stage,
                                method=gen.family,
                                candidates=rep.attrs.get("n_evaluated", len(rep)),
                                retained=retained,
                                seconds=perf_counter() - before,
                                detail=gen.columns,
                            )
                        )
                        before = perf_counter()
                before = perf_counter()
                challengers = sorted(selected_formulas, key=selected_formulas.get, reverse=True)
                swaps = {c: v for c, v in screening.swaps.items() if c not in old_alternatives}
                search.challenge(
                    [
                        c
                        for c in challengers
                        if search.best is None or c not in search.best["features"]
                    ],
                    swaps,
                )
                policy.compact(search, origins)
                if self.review == "auto" and stage == "medium" and search.best is not None:
                    search.stop_expansion = bool(
                        policy.saturated
                        or (
                            policy.kind == "single_signal"
                            and not generation
                            and search.best["size"] == 1
                            and search.best["features"][0] in policy.supported
                        )
                    )
                steps.append(
                    dict(
                        stage=stage,
                        method="tournament",
                        candidates=len(search.trials) - prev,
                        retained=0 if search.best is None else search.best["size"],
                        seconds=elapsed + perf_counter() - before,
                        detail=() if search.best is None else search.best["features"],
                    )
                )
            winner = search.best
            initial = list(winner["features"]) if winner else []
            before = perf_counter()
            (
                proposed,
                self.stability_,
                self.stability_blocks_,
                self.shadow_report_,
                self.family_loco_,
                self.review_budget_,
            ) = review(
                search, initial, origins, policy, self.effort, self.review, clock, release, memory
            )
            self.review_budget_.update(
                search_budget=search.search_budget if self.effort == "heavy" else 0,
                preview_fits=search.preview_fits,
                search_mode=self.search_mode,
                fits=search.probe.fits,
                reused=search.probe.reused,
            )
            steps.append(
                dict(
                    stage=self.effort,
                    method="review",
                    candidates=len(initial),
                    retained=len(proposed),
                    seconds=perf_counter() - before,
                    detail=tuple(proposed),
                )
            )
            before = perf_counter()
            reviewed = proposed
            excluded = (set(initial) - set(reviewed)) | (
                set(screening.alternatives) - set(reviewed)
            )
            proposed, self.family_tournament_ = compete(
                search,
                reviewed,
                origins,
                operators,
                builder_info or {},
                excluded,
                self.effort,
                self.family_tournament,
                memory,
            )
            if not self.family_tournament_.empty:
                steps.append(
                    dict(
                        stage=self.effort,
                        method="family_tournament",
                        candidates=len(self.family_tournament_),
                        retained=len(proposed),
                        seconds=perf_counter() - before,
                        detail=tuple(proposed),
                    )
                )
            self.review_budget_.update(fits=search.probe.fits, reused=search.probe.reused)
            before = perf_counter()
            family_proposal = proposed
            from .reversal import protect

            proposed, self.reversal_ = protect(
                search,
                proposed,
                origins,
                excluded,
                self.review,
                clock,
                release,
                operating=contest is not None,
            )
            if self.reversal_.accepted.item():
                steps.append(
                    dict(
                        stage=self.effort,
                        method="reversal",
                        candidates=len(family_proposal),
                        retained=len(proposed),
                        seconds=perf_counter() - before,
                        detail=tuple(proposed),
                    )
                )
                before = perf_counter()
            if contest is None:
                self.redundancy_ = _auto_prune(search, proposed, self.effort, generated=generation)
                self.review_budget_.update(fits=search.probe.fits, reused=search.probe.reused)
            else:
                from .pricing import ProductionPrices

                pricing = ProductionPrices(
                    self.policy, full.columns, origins, operators, builder_sources
                )
                contest.audit_time = None if clock is None else clock[b:]
                proposed, self.redundancy_ = contest.select(
                    search,
                    proposed,
                    excluded,
                    self.effort,
                    generation,
                    release,
                    self.split,
                    memory,
                    pricing=pricing,
                )
                self.operating_trials_ = contest.trials
                self.operating_threshold_ = contest.threshold
                steps.append(
                    dict(
                        stage=self.effort,
                        method="operating_policy",
                        candidates=len(contest.trials),
                        retained=len(proposed),
                        seconds=perf_counter() - before,
                        detail=tuple(proposed),
                    )
                )
                before = perf_counter()
                self.review_budget_.update(fits=search.probe.fits, reused=search.probe.reused)
            chosen = self.redundancy_.loc[self.redundancy_.selected, "feature"].tolist()
            probe = search.probe
            scores = block_scores(probe, chosen)
            priors = block_scores(probe, ())
            self.validation_blocks_ = pd.DataFrame(
                dict(
                    block=np.arange(1, len(scores) + 1),
                    rows=[len(i) for i in probe.groups],
                    baseline=priors,
                    score=scores,
                    gain=scores - priors,
                )
            )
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
            bank,
            labels,
            b,
            chosen,
            memory,
            clock,
            weights=sample.weights,
            threads=thread_count,
            on_unconfirmed=self.on_unconfirmed,
            contest=contest,
        )
        if contest is not None:
            self.operating_audit_ = contest.result
            self.operating_periods_ = pd.DataFrame(contest.periods)
            self.feature_cost_ = pricing.quote(chosen, "winner")
            self.pricing_ = pricing.report()
            if self.feature_cost_ is None or self.feature_cost_ != contest.price:
                raise RuntimeError("The final feature set differs from its production quote")
        used = {origins[c] for c in chosen}
        generators = [v for k, v in operators.items() if k in used]
        for gen in generators:
            retain_recipes(gen, chosen)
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
        needed = set(raw)
        for gen in generators:
            if gen.family.startswith("tabular_"):
                needed.update(c for spec in gen.operator._recipes_ for c in spec["sources"])
            elif gen.family in ("hybrid", "beam_mdl"):
                needed.update(atom.column for rule in gen.operator.rules_.values() for atom in rule)
            else:
                needed.update(gen.columns)
        self.required_features_ = [c for c in full if c in needed]
        if builder_info is None:
            self._input_profile_ = capture(
                full,
                self.required_features_,
                sample.positions[train],
                identifiers=[schema["entity"], *schema["links"]],
                clocks=[schema["time"]],
                arrays=[*schema["sequences"], *schema["symbols"]],
            )
        else:
            # compose.build immediately consumes these positions on the original input.
            self._profile_rows_ = sample.positions[train]
        self._graph_days_ = 7 if "paths" in used else int("degrees" in used)
        self._counts_ = any(g.history and g.family not in {"paths", "degrees"} for g in generators)
        self._keys_ = (schema["entity"], schema["time"])
        self._context_limit_ = max(1024, memory // (2200 if self._graph_days_ else 700))
        self._context_ = build_context(
            full, history, self._keys_, self._graph_days_, self._counts_, self._context_limit_
        )
        self.schema_ = schema
        self.n_features_in_ = len(input_columns)
        self.feature_names_in_ = np.asarray(input_columns, dtype=object).copy()
        self.classes_ = classes.to_numpy()
        self.positive_label_ = classes[1] if len(classes) == 2 else None
        self.selected_features_ = chosen
        self.confirmed_features_ = chosen.copy() if checked.iloc[0].confirmed else []
        self.report_ = _screen_table(search, origins, reasons, chosen, schema["ignored"])
        self.report_.loc[self.report_.feature.isin(set(initial) - set(reviewed)), "reason"] = (
            "review_removed"
        )
        self.report_.loc[
            self.report_.feature.isin(set(reviewed) - set(family_proposal) - set(proposed)),
            "reason",
        ] = "family_removed"
        if contest is not None:
            removed_by_policy = set(family_proposal) - set(proposed)
            self.report_.loc[self.report_.feature.isin(removed_by_policy), "reason"] = (
                "policy_removed"
            )
        elif self.reversal_.accepted.item():
            self.report_.loc[
                self.report_.feature.isin(set(family_proposal) - set(proposed)), "reason"
            ] = "reversal_removed"
        self.report_.loc[self.report_.feature.isin(dropped), "reason"] = "redundant"
        self.passport_ = passports(
            self,
            search,
            screening,
            origins,
            operators,
            generation,
            steps,
            list(dict.fromkeys(initial + reviewed + family_proposal)),
            proposed,
        )
        from .cards import profiles

        profiles(self, search, clock, release)
        self.input_groups_ = pd.DataFrame(
            screening.planning,
            columns=["stage", "feature", "representative", "method", "strength", "deferred"],
        )
        self.generated_cleaning_ = screening.report()
        self.generation_plan_, self.selection_checks_ = policy.finish()
        self.signal_report_ = policy.evidence
        self.pair_report_ = policy.pair_plan[0]
        for c, family in omitted.items():
            self.report_.loc[self.report_.feature == c, "source"] = family
        for c in screening.alternatives:
            if c not in proposed:
                self.report_.loc[self.report_.feature == c, "reason"] = reasons[c]
        self.funnel_ = pd.DataFrame(
            [
                ("input", len(schema["features"]), len(inputs)),
                (
                    "generation",
                    sum(max(len(g), g.attrs.get("n_evaluated", 0)) for g in generation.values()),
                    len(self.generated_cleaning_),
                ),
                (
                    "post_generation",
                    len(self.generated_cleaning_),
                    int(self.generated_cleaning_.selected.sum()),
                ),
                (
                    "tournament",
                    len(bank) - len(screening.alternatives) + len(screening.swaps),
                    len(initial),
                ),
                *(
                    [("review", len(set(initial) | set(reviewed)), len(reviewed))]
                    if initial != reviewed
                    else []
                ),
                *(
                    [
                        (
                            "family_tournament",
                            len(set(reviewed) | set(family_proposal)),
                            len(family_proposal),
                        )
                    ]
                    if reviewed != family_proposal
                    else []
                ),
                *(
                    [("reversal", len(set(family_proposal) | set(proposed)), len(proposed))]
                    if self.reversal_.accepted.item()
                    else []
                ),
                *(
                    [("operating_policy", len(set(family_proposal) | set(proposed)), len(proposed))]
                    if contest is not None
                    else []
                ),
                ("redundancy", len(proposed), len(chosen)),
            ],
            columns=["stage", "candidates", "retained"],
        )
        self.funnel_["excluded"] = self.funnel_.candidates - self.funnel_.retained
        discarded = self.generated_cleaning_.reason.isin(
            ["duplicate", "constant", "empty", "target_proxy"]
        )
        self.funnel_.attrs["avoided_cells"] = int(discarded.sum()) * len(full)
        self.screening_ = pd.DataFrame(
            search.records, columns=["stage", "method", "feature", "score", "rank", "reason"]
        )
        self.generation_ = generation
        self.previews_ = pd.DataFrame(
            search.previews,
            columns=["features", "preview_score", "train_rows", "tune_rows", "promoted", "reason"],
        )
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
        if len(classes) == 2:
            self.audit_["positive_label"] = self.positive_label_
            if contest is not None:
                self.operating_audit_["positive_label"] = self.positive_label_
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
        if self.split is not None:
            self.split_report_ = self.split.report.copy()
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
        if contest is not None:
            row = self.operating_audit_.iloc[0]
            self.conclusion_ += f", FPR {row.fpr:.3%}, recall {row.recall:.3%}, mean cost {row.mean_cost:.5g} ({checked.iloc[0].reason})"
        return self

    def fit_transform(self, X, y=None, **fit_params):
        if self.builders is None or fit_params:
            return super().fit_transform(X, y, **fit_params)
        self._reset()
        from .compose import build

        return build(self, X, y, training=True)

    def to_html(self, path=None, *, contributions=None, costs=None):
        """Return a standalone selection report or save it to path."""
        check_is_fitted(self, "audit_")
        from .auto_report import render

        return render(self, path, contributions, costs)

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

    def _validation_frame(self, X):
        if hasattr(self, "builders_") and not isinstance(X, pd.DataFrame):
            raise ValueError("Explicit feature builders require a DataFrame")
        return self._input(X)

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
        if hasattr(self, "builders_"):
            from .compose import apply

            if context is not None or checkpoint is not None or resume:
                raise ValueError(
                    "Explicit builders use their own immutable initial history. Use a single iterator without checkpoint."
                )
            yield from apply(self, X, batch_size)
            return
        yield from replay(self, X, context, batch_size, memory_limit(), checkpoint, resume)

    def checkpoint_status(self, path):
        """Read rows, batches, last_time_ns, history_rows and completed for this fit."""
        from .auto_checkpoint import checkpoint_status

        check_is_fitted(self, "selected_features_")
        return checkpoint_status(self, path)

    def transform(self, X, *, context=None):
        """Apply frozen formulas without refitting, preserving raw types, missingness and index."""
        check_is_fitted(self, "selected_features_")
        if hasattr(self, "builders_"):
            parts = list(self.transform_batches(X, context=context))
            return (
                pd.concat(parts)
                if parts
                else pd.DataFrame(index=X.index, columns=self.selected_features_)
            )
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


def auto_select(
    data,
    target,
    *,
    effort="medium",
    schema=None,
    tabular=True,
    generation="auto",
    on_unconfirmed="warn",
    review="auto",
    split=None,
    builders=None,
    family_tournament="auto",
    policy=None,
    search_mode="adaptive",
    positive_label=None,
    pair_search="auto",
):
    """Fit a reporting AutoSelector. Use its transform or use AutoSelector in a Pipeline."""
    return AutoSelector(
        effort=effort,
        schema=schema,
        tabular=tabular,
        generation=generation,
        on_unconfirmed=on_unconfirmed,
        review=review,
        split=split,
        builders=builders,
        family_tournament=family_tournament,
        policy=policy,
        search_mode=search_mode,
        positive_label=positive_label,
        pair_search=pair_search,
    ).fit(data, target)
