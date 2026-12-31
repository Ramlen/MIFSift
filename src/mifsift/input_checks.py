"""Small discovery-only profiles for optional, label-free preflight checks."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted

from .history import time_ns

_LIMIT = 8192
_TOP = 64
_COLUMNS = [
    "feature",
    "status",
    "reasons",
    "expected",
    "observed",
    "profile",
    "n_reference",
    "n_checked",
    "reference_missing",
    "missing",
    "psi",
    "outside_rate",
    "unknown_rate",
]


@dataclass(frozen=True)
class Field:
    name: object
    kind: str
    profile: str
    dim: int | None
    n: int
    missing: float
    keys: tuple
    counts: tuple
    complete: bool


def positions(n, rows=None, limit=_LIMIT):
    """Fixed-seed subset with a bounded index vector even on very large tables."""
    size = n if rows is None else len(rows)
    if size <= limit:
        return slice(None) if rows is None else rows
    idx = np.sort(np.random.default_rng(42).choice(size, limit, replace=False))
    return idx if rows is None else rows[idx]


def kind(s):
    if not len(s) or s.isna().all():
        return "empty"
    if pd.api.types.is_bool_dtype(s.dtype):
        return "boolean"
    if pd.api.types.is_numeric_dtype(s.dtype):
        return "number"
    if pd.api.types.is_datetime64_any_dtype(s.dtype):
        return "datetime"
    if isinstance(s.dtype, pd.CategoricalDtype):
        s = s.astype(object)
    dtype = pd.api.types.infer_dtype(s, skipna=True)
    if dtype in ("integer", "floating", "mixed-integer-float", "decimal"):
        return "number"
    return {"string": "text", "datetime64": "datetime", "date": "datetime"}.get(dtype, dtype)


def _clock(s):
    _, aware = time_ns(s, return_aware=True, allow_nat=True)
    return "empty" if aware is None else ("aware" if aware else "naive")


def _lengths(s, dim):
    lengths = np.full(len(s), np.nan)
    for i, v in enumerate(s.array):
        if pd.api.types.is_scalar(v):
            if pd.isna(v):
                continue
            raise ValueError("Expected arrays")
        if np.ndim(v) != 1 or (dim is not None and len(v) != dim):
            raise ValueError("Wrong shape")
        lengths[i] = len(v)
    return lengths


def _numbers(s):
    return pd.to_numeric(s, errors="coerce").to_numpy(float, na_value=np.nan)


def _codes(s, dtype):
    # Store only bounded frequency sketches. Hashes are not anonymization.
    valid = s[s.notna()]
    if dtype == "number":
        # A nullable integer column often arrives as float at prediction time.
        # Preserve its exact integer keys, including identifiers above 2**53.
        if pd.api.types.is_integer_dtype(valid.dtype):
            valid = valid.astype(str)
        else:

            def canonical(v):
                if isinstance(v, (int, np.integer)):
                    return str(int(v))
                if np.isfinite(float(v)) and v == int(v):
                    return str(int(v))
                return str(v)

            valid = pd.Series([canonical(v) for v in valid.array], dtype=object)
    elif isinstance(valid.dtype, pd.CategoricalDtype):
        valid = valid.astype(object)
    return pd.util.hash_pandas_object(valid, index=False, categorize=False).to_numpy()


def _hist(s, dtype, profile, dim, reference=None):
    if profile in ("identifier", "clock", "opaque"):
        return float(s.isna().mean()), (), (), False
    if profile == "levels":
        values = _codes(s, dtype)
        if reference is None:
            counts = pd.Series(values).value_counts()
            keys = tuple(counts.index[:_TOP].tolist())
            complete = len(counts) <= _TOP
        else:
            keys, complete = reference.keys, reference.complete
        idx = pd.Index(keys, dtype="uint64").get_indexer(values)
        idx[idx < 0] = len(keys)
    else:
        values = _lengths(s, dim) if profile == "length" else _numbers(s)
        values = values[np.isfinite(values)]
        keys = (
            reference.keys
            if reference is not None
            else tuple(np.unique(np.quantile(values, np.arange(1, 10) / 10)))
            if len(values)
            else ()
        )
        idx = np.searchsorted(keys, values)
        complete = False
    missing = len(s) - len(idx)
    counts = np.bincount(idx, minlength=len(keys) + 1).tolist()
    return missing / len(s), keys, (*counts, missing), complete


def capture(
    frame, names, rows=None, *, categorical=(), identifiers=(), clocks=(), arrays=(), vectors=None
):
    """Discard row positions and samples. Never retain a table or identifiers here."""
    idx = positions(len(frame), rows)
    vectors = vectors or {}
    fields = []
    for name in names:
        s = frame[name].iloc[idx]
        dtype = kind(s)
        dim = vectors.get(name)
        try:
            if dim is not None or name in arrays:
                dtype, profile = "array", "length"
            elif name in clocks:
                dtype, profile = _clock(s), "clock"
            elif name in identifiers:
                profile = "identifier"
            elif dtype == "number" and name not in categorical:
                profile = "quantile"
            elif dtype in ("boolean", "text", "number", "bytes"):
                profile = "levels"
            else:
                profile = "opaque"
            stats = _hist(s, dtype, profile, dim)
        except (ValueError, TypeError, OverflowError):
            # A profile must not reject data accepted by an existing typed builder.
            profile = "opaque"
            stats = _hist(s, dtype, profile, dim)
        fields.append(Field(name, dtype, profile, dim, len(s), *stats))
    return tuple(fields)


def _psi(ref, new):
    # Jeffreys smoothing includes missing and (for categories) the complement.
    a, b = np.asarray(ref, float) + 0.5, np.asarray(new, float) + 0.5
    a, b = a / a.sum(), b / b.sum()
    return float((a - b) @ np.log(a / b))


def _check(field, frame, idx, miss, psi, unknown):
    result = dict(
        feature=field.name,
        status="ok",
        reasons=(),
        expected=field.kind,
        observed=None,
        profile=field.profile,
        n_reference=field.n,
        n_checked=0,
        reference_missing=field.missing,
        missing=np.nan,
        psi=np.nan,
        outside_rate=np.nan,
        unknown_rate=np.nan,
    )
    if field.name not in frame:
        return dict(result, status="error", reasons=("missing_column",))
    s = frame[field.name].iloc[idx]
    result.update(n_checked=len(s), observed=kind(s))
    if not len(s):
        return dict(result, status="warning", reasons=("empty_batch",))
    try:
        if field.profile == "clock":
            result["observed"] = _clock(s)
        if field.profile == "length":
            result["observed"] = "array"
        if result["observed"] not in (field.kind, "empty") and field.kind != "empty":
            return dict(result, status="error", reasons=("incompatible_type",))
        missing, _, counts, _ = _hist(s, field.kind, field.profile, field.dim, field)
    except (ValueError, TypeError, OverflowError):
        return dict(result, status="error", reasons=("invalid_values",))
    result["missing"] = missing
    warnings = []
    if missing - field.missing > miss:
        warnings.append("more_missing")
    if counts:
        result["psi"] = _psi(field.counts, counts)
        if result["psi"] > psi:
            warnings.append("distribution_shift")
    if field.profile == "levels" and len(s) > counts[-1]:
        result["outside_rate"] = counts[-2] / (len(s) - counts[-1])
        if field.complete:
            result["unknown_rate"] = result["outside_rate"]
            if result["unknown_rate"] > unknown:
                warnings.append("unknown_levels")
    if warnings:
        result.update(status="warning", reasons=tuple(warnings))
    return result


class CheckedInputs:
    """Optional preflight, deliberately separate from every prediction call."""

    @property
    def input_schema_(self):
        """Return discovery metadata for required inputs without stored levels or row data."""
        return pd.DataFrame(
            [
                dict(
                    name=f.name,
                    kind=f.kind,
                    profile=f.profile,
                    dim=f.dim,
                    n_reference=f.n,
                    reference_missing=f.missing,
                )
                for f in self._input_profile_
            ],
            columns=["name", "kind", "profile", "dim", "n_reference", "reference_missing"],
        )

    def validate_input(
        self,
        X,
        *,
        max_missing_increase=0.1,
        max_psi=0.25,
        max_unknown_rate=0.1,
        sample_size=8192,
        strict=False,
    ):
        """Compare required inputs to discovery. Strict mode raises on any warning or error."""
        check_is_fitted(self, "selected_features_")
        if not hasattr(self, "_input_profile_"):
            raise ValueError("Refit to capture a discovery input profile")
        for value, maximum in ((max_missing_increase, 1), (max_psi, np.inf), (max_unknown_rate, 1)):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or not 0 <= value <= maximum
            ):
                raise ValueError("Use finite, nonnegative thresholds and rates in [0,1]")
        if (
            isinstance(sample_size, (bool, np.bool_))
            or not isinstance(sample_size, (int, np.integer))
            or not 1 <= sample_size <= 65536
        ):
            raise ValueError("sample_size must be an integer in [1,65536]")
        if not isinstance(strict, (bool, np.bool_)):
            raise ValueError("strict must be boolean")
        frame = self._validation_frame(X)
        idx = positions(len(frame), limit=int(sample_size))
        result = pd.DataFrame(
            [
                _check(f, frame, idx, max_missing_increase, max_psi, max_unknown_rate)
                for f in self._input_profile_
            ],
            columns=_COLUMNS,
        )
        if strict and not result.empty and (result.status != "ok").any():
            failures = [(r.feature, r.reasons) for r in result.itertuples() if r.status != "ok"]
            raise ValueError(f"Input check failed: {failures[:10]}")
        return result

    def export_plan(self, path=None):
        """Freeze scalar formulas, rules and pass-through columns into a portable FeaturePlan."""
        from .feature_plan import export_plan

        check_is_fitted(self, "selected_features_")
        return export_plan(self, path)
