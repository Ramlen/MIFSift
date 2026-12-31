"""Typed vector columns. All features use the original Euclidean coordinate system."""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .asof import timestamps
from .auto_schema import memory_limit
from .history import _NAT, time_ns


@dataclass(frozen=True)
class VectorSpec:
    """Fixed dimension and declared encoder space. Unknown versions are unavailable."""

    dim: int
    space: str
    version: str
    version_column: str | None = None
    available_at: str | None = None
    encoder_at: str | None = None

    def __post_init__(self):
        if not isinstance(self.dim, int) or self.dim < 1 or not self.space or not self.version:
            raise ValueError("VectorSpec requires dim, space and version")

    @property
    def identity(self):
        return self.dim, self.space, self.version


def _matrix(frame, key, spec, time):
    if not isinstance(spec, VectorSpec):
        raise ValueError("Declare each vector as a VectorSpec")
    if len(frame) * spec.dim * 8 > memory_limit() // 4:
        raise MemoryError("Use smaller batches for large vectors")
    release = None
    if spec.available_at or spec.encoder_at:
        if not time:
            raise ValueError("Supply time for versioned publication")
        t, *dates = timestamps(frame, time, spec.available_at, spec.encoder_at)
        release = np.full(len(t), np.iinfo(np.int64).min + 1, dtype=np.int64)
        for v in dates:
            if v is not None:
                release = np.maximum(release, np.where(v == _NAT, np.iinfo(np.int64).max, v))
    values = np.full((len(frame), spec.dim), np.nan)
    ok = np.ones(len(frame), bool)
    if spec.version_column is not None:
        ok = frame[spec.version_column].eq(spec.version).fillna(False).to_numpy(dtype=bool)
    for i, x in enumerate(frame[key].array):
        if not ok[i] or (pd.api.types.is_scalar(x) and pd.isna(x)):
            continue
        v = np.asarray(x)
        if v.shape == (spec.dim,) and v.dtype.kind == "O" and pd.isna(v).any():
            continue
        if v.shape != (spec.dim,) or v.dtype.kind not in "iuf":
            raise ValueError(f"{key} must contain real {spec.dim}-vectors")
        if np.all(np.isfinite(v)):
            values[i] = v
    return values, release


def _unit(x):
    r = np.linalg.norm(x, axis=1)
    return r, np.divide(x, r[:, None], out=np.full_like(x, np.nan), where=r[:, None] > 0)


def _cos(x, y):
    return np.clip(np.einsum("ij,ij->i", x, y), -1.0, 1.0)


def _put_angle(out, prefix, x, y):
    c = _cos(x, y)
    out[prefix + "__cos"] = c
    out[prefix + "__angle"] = np.arccos(c)


class EmbeddingFeatures(TransformerMixin, BaseEstimator):
    """Stateless vector geometry with optional in-order direction history and fixed anchors."""

    def __init__(
        self,
        specs,
        *,
        pairs=(),
        anchors=None,
        time=None,
        entity=None,
        coordinates=False,
        angles=False,
    ):
        self.specs = specs
        self.pairs = pairs
        self.anchors = anchors
        self.time = time
        self.entity = entity
        self.coordinates = coordinates
        self.angles = angles

    def _layout(self):
        if not self.specs:
            raise ValueError("Specify vectors")
        if not all(isinstance(s, VectorSpec) for s in self.specs.values()):
            raise ValueError("Declare each vector as a VectorSpec")
        if set(self.anchors or {}) - set(self.specs):
            raise ValueError("Unknown anchor source")
        return sum(
            10
            + len((self.anchors or {}).get(c, {})) * 3
            + (2 * self.coordinates + 3 * self.angles) * s.dim
            for c, s in self.specs.items()
        ) + len(self.pairs) * (7 + int(self.coordinates) * max(s.dim for s in self.specs.values()))

    def _batch(self, X, state):
        if not self.specs or (self.entity and not self.time):
            raise ValueError("Specify vectors and time for direction history")
        out = {}
        current = {}
        if self.time:
            clock, zone = time_ns(X[self.time], return_aware=True)
            if len(X) and (
                self._zone != zone or (state["last"] is not None and clock.min() < state["last"])
            ):
                raise ValueError("Inconsistent timezone or out-of-order batches")
            if len(X):
                state["last"] = clock.max()
        if self.entity:
            keys = X[self.entity].to_numpy()
            if pd.isna(keys).any():
                raise ValueError("Missing entity")
        width = self._layout()
        if (
            width * len(X) * 8 + len(X) * sum(s.dim for s in self.specs.values()) * 32
            > memory_limit() // 2
        ):
            raise MemoryError("Vector output exceeds budget. Use transform_batches")
        per_space = memory_limit() // (2 * len(self.specs))
        for c, spec in self.specs.items():
            raw, dates = _matrix(X, c, spec, self.time)
            x = raw
            if dates is not None:
                x = raw.copy()
                x[dates > clock] = np.nan
            r, u = _unit(x)
            current[c] = x, r, u
            p = f"vec__{c}"
            out[p + "__norm"] = r
            for key, fn in [("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)]:
                out[p + "__" + key] = fn(x, axis=1)
            if self.coordinates:
                for j in range(spec.dim):
                    out[f"{p}__x{j}"] = x[:, j]
                    out[f"{p}__u{j}"] = u[:, j]
            if self.angles and spec.dim > 1:
                tail = np.sqrt(np.cumsum(u[:, ::-1] ** 2, axis=1)[:, ::-1])
                for j in range(spec.dim - 1):
                    last = j == spec.dim - 2
                    phi = np.arctan2(u[:, j + 1] if last else tail[:, j + 1], u[:, j])
                    phi[tail[:, j] <= 1e-14] = np.nan
                    out[f"{p}__phi{j}"] = phi
                    if last:
                        out[p + "__az_sin"] = np.sin(phi)
                        out[p + "__az_cos"] = np.cos(phi)
            for name, vec in (self.anchors or {}).get(c, {}).items():
                a = np.asarray(vec, float)
                if a.shape != (spec.dim,) or not np.isfinite(a).all() or not np.linalg.norm(a):
                    raise ValueError("Anchor must be a finite nonzero vector in the declared space")
                axis = np.broadcast_to(a / np.linalg.norm(a), x.shape)
                prefix = p + "__anchor_" + str(name)
                out[prefix + "__projection"] = np.einsum("ij,ij->i", x, axis)
                _put_angle(out, prefix, u, axis)
            if self.entity:
                pending, latest = state.setdefault((c,), ([], {}))
                before = np.full_like(x, np.nan)
                for i in np.argsort(clock, kind="stable"):
                    now = clock[i]
                    while pending and pending[0][0] < now:
                        _, t, serial, k, v = heapq.heappop(pending)
                        if k not in latest or (t, serial) > latest[k][:2]:
                            latest[k] = (t, serial, v)
                    k = keys[i]
                    if k in latest:
                        before[i] = latest[k][2]
                    if np.isfinite(raw[i, 0]):
                        at = now if dates is None else max(now, dates[i])
                        if at < np.iinfo(np.int64).max:
                            state["serial"] += 1
                            heapq.heappush(pending, (at, now, state["serial"], k, raw[i].copy()))
                            if (len(latest) + len(pending)) * (8 * spec.dim + 512) > per_space:
                                raise MemoryError("Direction history exceeds memory budget")
                _put_angle(out, p + "__previous", u, _unit(before)[1])
        for a, b in self.pairs:
            if (
                a == b
                or a not in current
                or b not in current
                or self.specs[a].identity != self.specs[b].identity
            ):
                raise ValueError(
                    "Pairs require distinct compatible dimensions, spaces and versions"
                )
            x, rx, u = current[a]
            y, ry, v = current[b]
            p = f"pair__{a}__{b}"
            if p + "__cos" in out:
                raise ValueError("Duplicate or ambiguous pair names")
            _put_angle(out, p, u, v)
            if self.coordinates:
                for j in range(x.shape[1]):
                    out[f"{p}__delta{j}"] = x[:, j] - y[:, j]
            out[p + "__l2"] = np.linalg.norm(x - y, axis=1)
            out[p + "__dot"] = np.einsum("ij,ij->i", x, y)
            out[p + "__norm_difference"] = rx - ry
            out[p + "__norm_ratio"] = np.divide(rx, ry, out=np.full_like(rx, np.nan), where=ry > 0)
        return pd.DataFrame(out, index=X.index)

    def fit(self, X, y=None):
        self.__dict__.pop("state_", None)
        self._train(X)
        return self

    def _train(self, X):
        self.__dict__.pop("state_", None)
        self._zone = time_ns(X[self.time], return_aware=True)[1] if self.time else None
        state = dict(last=None, serial=0)
        out = self._batch(X, state)
        self.state_ = state
        self.names_ = out.columns.to_numpy()
        return out

    def fit_transform(self, X, y=None):
        return self._train(X)

    def transform_batches(self, X):
        from copy import deepcopy

        check_is_fitted(self, "state_")
        state = deepcopy(self.state_)
        for part in X:
            yield self._batch(part, state)

    def transform(self, X):
        return next(self.transform_batches([X]))

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "state_")
        return self.names_.copy()
