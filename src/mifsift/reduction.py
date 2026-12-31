"""Paired, guarded model-based elimination on a fixed binary feature table."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from hashlib import sha256
from numbers import Integral, Real

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.utils.validation import check_is_fitted

from .asof import AsOfSplit
from .auto_search import _delete_scores, _paired_se
from .data import _indices, _names
from .discovery import target_proxy
from .input_checks import CheckedInputs, capture
from .memory_guard import guard, guard_table
from .metrics import ap_only
from .selector import _input
from .temporal import UnconfirmedSelectionWarning


def _frame(x):
    if hasattr(x, "to_pandas") and not isinstance(x, pd.DataFrame):
        x = x.to_pandas()
    x = _input(x)
    return x if isinstance(x, pd.DataFrame) else pd.DataFrame(x, copy=False)


def _partitions(frame, split):
    n = len(frame)
    plan = split if isinstance(split, AsOfSplit) else None
    if plan is not None:
        plan._check(frame)
    if split is None:
        split = np.split(np.arange(n), [3 * n // 5, 4 * n // 5])
    parts = tuple(_indices(x, n).astype(np.intp, copy=False) for x in split)
    if len(parts) != 3 or any(np.any(np.diff(x) <= 0) for x in parts):
        raise ValueError("Provide three nonempty, ordered splits without duplicates")
    if any(left[-1] >= right[0] for left, right in zip(parts, parts[1:])):
        raise ValueError("Require disjoint ordered training, tuning and audit splits")
    return parts, plan


def _sizes(request, n, kept):
    floor = max(1, kept)
    if isinstance(request, str) and request == "auto":
        result = []
        while len(result) < 8 and n > floor:
            n = max(floor, (n + 1) // 2)
            result.append(n)
        return result
    if isinstance(request, str) or not hasattr(request, "__len__") or len(request) > 16:
        raise ValueError("sizes must be 'auto' or a sequence of up to 16 widths")
    if any(
        isinstance(i, bool) or not isinstance(i, Integral) or not floor <= i <= n for i in request
    ):
        raise ValueError(f"Expected widths between {floor} and {n}, including conditional columns")
    return sorted(set(map(int, request)) - {n}, reverse=True)


def _candidates(proposals, columns, fixed):
    if proposals is None:
        return
    if not isinstance(proposals, Mapping) or len(proposals) > 16:
        raise ValueError("proposals must map up to 16 names to predeclared sets of columns")
    for name, fields in proposals.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Expected nonempty proposal names")
        requested = _names(fields)
        keep = set(requested) | fixed
        if not keep or len(set(requested)) != len(requested) or not keep.issubset(columns):
            raise ValueError(f"Empty, duplicate or unknown columns for proposal {name!r}")
        yield "proposal:" + name, tuple(c for c in columns if c in keep)


def _importance(model, getter, width):
    if getter is None:
        values = getattr(model, "feature_importances_", None)
        if values is None:
            values = getattr(model, "coef_", None)
    else:
        values = getter(model)
    if values is None:
        raise ValueError(
            "Set importance_getter for this estimator or supply sizes=() and proposals"
        )
    x = np.asarray(values, dtype=float)
    if x.ndim == 2 and x.shape == (1, width):
        x = x[0]
    if x.shape != (width,) or not np.isfinite(x).all():
        raise ValueError("Expected one finite importance per original input column")
    return np.abs(x)


def _probabilities(model, x):
    if not hasattr(model, "classes_") or not hasattr(model, "predict_proba"):
        raise ValueError("estimator must implement classes_ and predict_proba")
    classes = np.asarray(model.classes_)
    if classes.shape != (2,) or set(classes.tolist()) != {0, 1}:
        raise ValueError("estimator must preserve both encoded classes")
    probs = model.predict_proba(x)
    if isinstance(probs, pd.DataFrame) and not probs.index.equals(x.index):
        raise ValueError("predict_proba changed row order")
    p = np.asarray(probs, dtype=float)
    if (
        p.shape != (len(x), 2)
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
        or not np.allclose(p.sum(axis=1), 1)
    ):
        raise ValueError("Expected two finite class probabilities per row")
    return p[:, int(classes[0] == 0)].copy()


def _evaluate(y, score, clock):
    pair = np.column_stack((1 - score, score))
    return ap_only(y, score), _delete_scores(y, pair, clock)


def _compare(reference, candidate, loss, scale, *, same):
    score, deleted = candidate
    delta = score - reference[0]
    se = 0.0 if same else _paired_se(deleted - reference[1])
    slack = delta + loss - (scale * se if scale else 0.0)
    return dict(
        ap=score,
        reference_ap=reference[0],
        delta=delta,
        paired_se=se,
        slack=slack,
        eligible=bool(np.isfinite(slack) and slack >= 0),
    )


def _binary(y, classes, rows):
    values = pd.Index(y[rows])
    codes = classes.get_indexer(values)
    if np.any(codes < 0):
        raise ValueError("Missing or previously unseen class on eligible rows")
    return codes


class _Path:
    """Hold summaries and replay checksums, never the entire path of models."""

    def __init__(self, op, frame, y, columns, fixed, parts, plan, classes):
        self.op = op
        self.frame = frame
        self.columns = columns
        self.fixed = fixed
        self.train, self.tune, self.audit = parts
        self.plan = plan
        self.classes = classes
        self.y = y
        self.train_y = _binary(y, classes, self.train)
        self.tune_y = _binary(y, classes, self.tune)
        if np.unique(self.tune_y).size != 2:
            raise ValueError("Tuning requires both classes")
        self.fingerprints = {}
        self.rows = []
        self.models = 0

    def _x(self, rows, names):
        # Slice rows and columns together. Never encode the external audit in fit.
        return self.frame.iloc[rows, self.frame.columns.get_indexer(list(names))]

    def _fit(self, names):
        model = clone(self.op.estimator)
        model.fit(self._x(self.train, names), self.train_y.copy())
        self.models += 1
        return model

    def _clock(self, rows):
        return None if self.plan is None else self.plan.clock[rows]

    def _offer(self, source, names, next_size=None):
        if names in self.fingerprints:
            return
        model = self._fit(names)
        predict = _probabilities(model, self._x(self.tune, names))
        result = _evaluate(self.tune_y, predict, self._clock(self.tune))
        if not self.rows:
            self.reference = result
        evidence = _compare(
            self.reference, result, self.op.max_ap_loss, self.op.safety, same=names == self.columns
        )
        self.rows.append(dict(source=source, features=names, width=len(names), **evidence))
        self.fingerprints[names] = sha256(predict).digest()
        if next_size is None:
            return
        scores = _importance(model, self.op.importance_getter, len(names))
        ranked = [
            names[i] for i in np.argsort(-scores, kind="stable") if names[i] not in self.fixed
        ]
        keep = self.fixed | set(ranked[: next_size - len(self.fixed)])
        return tuple(c for c in names if c in keep)

    def choose(self, sizes, proposals):
        names = self.columns
        for i, width in enumerate([*sizes, None]):
            names = self._offer("full" if i == 0 else "rfe", names, width)
        for tag, names in proposals:
            self._offer(tag, names)
        allowed = [r for r in self.rows if r["eligible"]]
        best = max(r["ap"] for r in allowed)
        near = [r for r in allowed if r["ap"] + self.op.max_ap_loss >= best]
        winner = min(near, key=lambda r: (r["width"], -r["ap"]))
        for r in self.rows:
            r.update(
                competitive=bool(r["eligible"] and r["ap"] + self.op.max_ap_loss >= best),
                selected=r is winner,
            )
        return winner["features"]

    def _replay(self, names):
        model = self._fit(names)
        current = _probabilities(model, self._x(self.tune, names))
        if self.fingerprints[names] != sha256(current).digest():
            raise ValueError(
                "Training did not reproduce tuning predictions. Fix all estimator seeds"
            )
        return _probabilities(model, self._x(self.audit, names))

    def check(self, chosen):
        baseline = self._replay(self.columns)
        same = self.columns == chosen
        candidate = baseline if same else self._replay(chosen)
        # Read the outcomes of the last block only after the pair is locked.
        y = _binary(self.y, self.classes, self.audit)
        time = self._clock(self.audit)
        result = _compare(
            _evaluate(y, baseline, time),
            _evaluate(y, candidate, time),
            self.op.max_ap_loss,
            self.op.safety,
            same=same,
        )
        if not np.isfinite(result["ap"]):
            decision = "insufficient"
        elif same:
            decision = "reference"
        elif result["eligible"]:
            decision = "confirmed"
        else:
            decision = "unconfirmed"
        return dict(
            decision=decision,
            rows=len(y),
            positives=int(y.sum()),
            width=len(chosen),
            original_width=len(self.columns),
            **result,
        )


class ReductionSelector(TransformerMixin, CheckedInputs, BaseEstimator):
    """Compare smaller sets with a full binary classifier before dropping inputs.

    Fit a new deterministic clone at each width using the same discovery rows.
    Keep the smallest eligible alternative within max_ap_loss of the best
    eligible tuning AP. An outer audit cannot change the chosen columns.
    Block deletion is a robustness diagnostic, not a confidence guarantee.
    The fitted transformer retains no classifiers or predictions.
    """

    def __init__(
        self,
        estimator,
        *,
        features=None,
        conditional=None,
        sizes="auto",
        proposals=None,
        importance_getter=None,
        positive_label=None,
        max_ap_loss=0.0,
        safety=1.0,
        on_unconfirmed="warn",
    ):
        self.estimator = estimator
        self.features = features
        self.conditional = conditional
        self.sizes = sizes
        self.proposals = proposals
        self.importance_getter = importance_getter
        self.positive_label = positive_label
        self.max_ap_loss = max_ap_loss
        self.safety = safety
        self.on_unconfirmed = on_unconfirmed

    def fit(self, X, y, *, split=None):
        """Learn from a table in decision order. Supply split as three row arrays or as_of_split."""
        for key in list(vars(self)):
            if key.endswith("_"):
                delattr(self, key)
        for name, value, maximum in (
            ("max_ap_loss", self.max_ap_loss, 1.0),
            ("safety", self.safety, np.inf),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or not 0 <= value <= maximum
            ):
                raise ValueError(f"Invalid {name}")
        if self.on_unconfirmed not in ("warn", "raise"):
            raise ValueError("on_unconfirmed must be 'warn' or 'raise'")
        if self.importance_getter is not None and not callable(self.importance_getter):
            raise ValueError("importance_getter must be callable")
        guard_table("reduction_path", X, 80)
        frame = _frame(X)
        skip = set()
        if isinstance(y, (str, int, np.integer)):
            if y not in frame:
                raise ValueError("Unknown target column")
            skip.add(y)
            y = frame[y]
        if isinstance(y, pd.Series):
            if not y.index.equals(frame.index):
                raise ValueError("Target index must match data.index in order")
            if y.name in frame and y.equals(frame[y.name]):
                skip.add(y.name)
        y = np.asarray(y)
        if y.shape != (len(frame),):
            raise ValueError("Target must have one value per row")
        parts, plan = _partitions(frame, split)
        if plan is not None:
            skip.update(plan.metadata)
        train = parts[0]
        if pd.isna(y[train]).any():
            raise ValueError("Missing training labels")
        _, classes = pd.factorize(y[train], sort=True)
        classes = pd.Index(classes)
        if len(classes) != 2 or (
            self.positive_label is not None
            and (
                not pd.api.types.is_scalar(self.positive_label)
                or pd.isna(self.positive_label)
                or self.positive_label not in classes
            )
        ):
            raise ValueError("Expected a binary training target and known positive_label")
        if self.positive_label is not None and classes[0] == self.positive_label:
            classes = classes[::-1]
        given = _names(self.conditional)
        fixed = set(given)
        options = (
            _names(self.features)
            if self.features is not None
            else [c for c in frame if c not in skip and c not in fixed]
        )
        wanted = set(options + given)
        if (
            not options
            or len(wanted) != len(options) + len(given)
            or wanted & skip
            or not wanted.issubset(frame.columns)
        ):
            raise ValueError(
                "Expected unique features disjoint from conditional, metadata and target"
            )
        columns = tuple(c for c in frame if c in wanted)
        widths = _sizes(self.sizes, len(columns), len(fixed))
        proposals = list(_candidates(self.proposals, columns, fixed))
        # One classifier at a time. Third-party estimators control their own workspaces.
        cost = sum(max(8, int(getattr(frame[c].dtype, "itemsize", 8) or 8)) for c in columns)
        guard(
            "reduction_path",
            len(frame) * (2 * cost + 128) + max(map(len, parts[1:])) * 128,
        )
        path = _Path(self, frame, y, columns, fixed, parts, plan, classes)
        for c in columns:
            if target_proxy(
                frame[c].iloc[train], path.train_y, numeric=pd.api.types.is_numeric_dtype(frame[c])
            ):
                raise ValueError(f"Possible training target proxy: {c!r}. Exclude it explicitly")
        chosen = path.choose(widths, proposals)
        audit = path.check(chosen)
        confirmed = audit["decision"] in ("reference", "confirmed")
        if not confirmed:
            message = (
                "Reduction audit "
                + audit["decision"]
                + ". The proposed set has not passed the comparison with all inputs."
            )
            if self.on_unconfirmed == "raise":
                raise ValueError(message)
            warnings.warn(message, UnconfirmedSelectionWarning, stacklevel=2)
        self.report_ = pd.DataFrame(path.rows)
        self.audit_ = pd.DataFrame([audit])
        self.n_fits_ = path.models
        self.split_sizes_ = tuple(map(len, parts))
        self.classes_ = classes.to_numpy()
        self.positive_label_ = classes[1]
        self.selected_features_ = list(chosen)
        self.required_features_ = list(chosen)
        self.confirmed_features_ = list(chosen) if confirmed else []
        self._input_profile_ = capture(frame, chosen, train)
        self.n_features_in_ = frame.shape[1]
        self._array_ = not isinstance(X, pd.DataFrame) and not hasattr(X, "to_pandas")
        if all(isinstance(c, str) for c in frame):
            self.feature_names_in_ = frame.columns.to_numpy(dtype=object, copy=True)
        self.support_ = frame.columns.isin(chosen)
        return self

    def _validation_frame(self, X):
        frame = _frame(X)
        if self._array_ and frame.shape[1] != self.n_features_in_:
            raise ValueError("Array width must match training")
        if self._array_ == (isinstance(X, pd.DataFrame) or hasattr(X, "to_pandas")):
            raise ValueError("Use the training input type")
        return frame

    def transform(self, X):
        """Return the chosen columns in original order without fitting a classifier."""
        check_is_fitted(self, "support_")
        frame = self._validation_frame(X)
        missing = [c for c in self.required_features_ if c not in frame]
        if missing:
            raise ValueError(f"Missing selected columns: {missing[:10]}")
        selected = frame.loc[:, self.required_features_]
        return selected.to_numpy(copy=False) if self._array_ else selected

    def get_support(self, indices=False):
        """Return a mask or positions relative to the original input table."""
        check_is_fitted(self, "support_")
        return np.flatnonzero(self.support_) if indices else self.support_.copy()

    def get_feature_names_out(self, input_features=None):
        """Return the chosen column labels, including any protected inputs."""
        check_is_fitted(self, "support_")
        if input_features is not None:
            if len(input_features) != self.n_features_in_ or (
                hasattr(self, "feature_names_in_")
                and list(input_features) != list(self.feature_names_in_)
            ):
                raise ValueError("Expected original input feature names")
            return np.asarray(input_features, dtype=object)[self.support_]
        return np.asarray(self.required_features_, dtype=object)


def reduction_path(
    data,
    target,
    *,
    estimator,
    features=None,
    conditional=None,
    sizes="auto",
    proposals=None,
    importance_getter=None,
    positive_label=None,
    max_ap_loss=0.0,
    safety=1.0,
    on_unconfirmed="warn",
    split=None,
):
    """Fit a ReductionSelector on original columns with a train/tune/audit split."""
    return ReductionSelector(
        estimator,
        features=features,
        conditional=conditional,
        sizes=sizes,
        proposals=proposals,
        importance_getter=importance_getter,
        positive_label=positive_label,
        max_ap_loss=max_ap_loss,
        safety=safety,
        on_unconfirmed=on_unconfirmed,
    ).fit(data, target, split=split)
