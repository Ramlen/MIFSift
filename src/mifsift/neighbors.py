"""Exact historical class geometry. Validation labels are never inputs to transform."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import betaln
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .asof import timestamps
from .auto_schema import memory_limit
from .history import _NAT, time_ns
from .vectors import _matrix


def nearest_positive_tail(n, j, m):
    """Probability of at least one positive in the closed ball. Arrays denote strata."""
    n, j, m = map(lambda x: np.atleast_1d(x), (n, j, m))
    if (
        any(v.dtype.kind not in "ui" or v.shape != n.shape or v.ndim != 1 for v in (n, j, m))
        or not n.size
        or np.any(n < 0)
        or np.any(m < 0)
        or np.any(j < 0)
        or np.any(j > n)
        or np.any(m > n)
    ):
        raise ValueError("Supply aligned strata with 0 <= j,m <= n")
    if not m.any():
        return np.nan
    total = 0.0
    for a, b, c in zip(n, j, m):
        a, b, c = int(a), int(b), int(c)
        if b + c > a:
            return 1.0
        # Symmetrize the hypergeometric product. log1p avoids subtraction
        # of nearly equal log binomials at small probabilities.
        k, u = sorted((b, c))
        if not k:
            continue
        if k <= 4096:
            total += np.log1p(-u / (a - np.arange(k, dtype=float))).sum()
        else:
            total += betaln(a - k + 1, k) - betaln(a - u - k + 1, k)
    return float(np.clip(-np.expm1(total), 0.0, 1.0))


def _rank(dist, labels, strata):
    n = len(labels)
    m = int(labels.sum())
    if not m:
        return np.nan, np.nan
    ball = dist <= dist[labels == 1].min()
    j = int(ball.sum())
    if strata is None:
        return j, nearest_positive_tail(n, j, m)
    codes = pd.factorize(strata)[0]
    return j, nearest_positive_tail(
        np.bincount(codes),
        np.bincount(codes[ball], minlength=codes.max() + 1),
        np.bincount(codes[labels == 1], minlength=codes.max() + 1),
    )


def _id(X, key):
    if key is None:
        return None
    if X[key].isna().any():
        raise ValueError("Identifiers and strata must be complete")
    return X[key].to_numpy(copy=True)


class HistoricalNeighbors(TransformerMixin, BaseEstimator):
    """Prequential binary reference bank. scope='both' separates personal and other histories."""

    def __init__(
        self,
        features,
        time,
        *,
        label_available_at=None,
        index_at=None,
        available_at=None,
        vector_spec=None,
        entity=None,
        event_id=None,
        scope="all",
        strata=None,
        k=5,
        max_refs=None,
        exchangeable=False,
    ):
        self.features = features
        self.time = time
        self.label_available_at = label_available_at
        self.index_at = index_at
        self.available_at = available_at
        self.vector_spec = vector_spec
        self.entity = entity
        self.event_id = event_id
        self.scope = scope
        self.strata = strata
        self.k = k
        self.max_refs = max_refs
        self.exchangeable = exchangeable

    def _values(self, frame):
        t, a = timestamps(frame, self.time, self.available_at)
        if time_ns(frame[self.time], return_aware=True)[1] != self._zone:
            raise ValueError("Inconsistent timezone awareness")
        release = t.copy()
        if self.vector_spec is not None:
            x, v = _matrix(frame, self.features, self.vector_spec, self.time)
            if v is not None:
                release = np.maximum(release, v)
        else:
            cols = [self.features] if isinstance(self.features, str) else list(self.features)
            if not cols or len(cols) != len(set(cols)):
                raise ValueError("Expected distinct input coordinates")
            if len(frame) * len(cols) * 32 > memory_limit():
                raise MemoryError("Coordinate bank exceeds budget")
            x = frame[cols].to_numpy(dtype=float, na_value=np.nan, copy=True)
        if a is not None:
            release = np.maximum(release, np.where(a == _NAT, np.iinfo(np.int64).max, a))
        return x, t, release

    def fit(self, X, y):
        self.__dict__.pop("bank_", None)
        if not isinstance(self.exchangeable, (bool, np.bool_)):
            raise ValueError("exchangeable requires a boolean assertion")
        if self.scope not in ("all", "personal", "other", "both") or (
            self.scope != "all" and not self.entity
        ):
            raise ValueError("Specify entity for personal/other/both scope")
        if any(
            isinstance(v, bool) or not isinstance(v, int) or v < 1
            for v in [self.k] + ([] if self.max_refs is None else [self.max_refs])
        ):
            raise ValueError("k and max_refs must be positive integers")
        if isinstance(y, pd.Series) and not y.index.equals(X.index):
            raise ValueError("Align y with reference rows")
        if isinstance(y, pd.Series) and y.name in X and y.equals(X[y.name]):
            if y.name in ([self.features] if isinstance(self.features, str) else self.features):
                raise ValueError("Do not use the target as a coordinate")
        labels = pd.Series(np.asarray(y), dtype="Float64").to_numpy(float, na_value=np.nan)
        if len(labels) != len(X) or not np.isin(labels[~np.isnan(labels)], [0, 1]).all():
            raise ValueError("Expected binary 0/1 reference labels")
        self._zone = time_ns(X[self.time], return_aware=True)[1]
        x, _t, release = self._values(X)
        _, known, index = timestamps(X, self.time, self.label_available_at, self.index_at)
        if known is not None and np.any((known != _NAT) & (known < _t)):
            raise ValueError("Reference label precedes its event")
        for date in (known, index):
            if date is not None:
                release = np.maximum(release, np.where(date == _NAT, np.iinfo(np.int64).max, date))
        uid = _id(X, self.event_id)
        if uid is not None and pd.Index(uid).has_duplicates:
            raise ValueError("One immutable reference per event_id required")
        valid = np.isfinite(x).all(1) & np.isfinite(labels) & (release < np.iinfo(np.int64).max)
        idx = np.flatnonzero(valid)
        idx = idx[np.argsort(release[idx], kind="stable")]

        def sub(a):
            return a[idx] if a is not None else None

        self.scopes_ = ("personal", "other") if self.scope == "both" else (self.scope,)
        self.fields_ = [
            "n",
            "positives",
            "prior",
            "mean_knn",
            "radius",
            "density",
            "inside",
            "p_value" if self.exchangeable else "rank_tail",
        ]
        for label in (0, 1):
            self.fields_ += [f"{op}_{label}" for op in ("nearest", "mean_knn", "centroid", "angle")]
        self.fields_ += ["ratio"]
        self.names_ = [f"ref__{s}__{f}" for s in self.scopes_ for f in self.fields_]
        self.bank_ = (
            release[idx],
            x[idx],
            labels[idx].astype(np.int8),
            sub(_id(X, self.entity)),
            sub(uid),
            sub(_id(X, self.strata)),
        )
        return self

    def split_transform(self, X, y, split, *, stage="audit"):
        """Fit on mature training rows and return two feature frames in split order.

        For tune: train = screen. For audit: train = screen + tune.
        Labels outside the training positions are never passed to fit.
        """
        from .asof import AsOfSplit

        if not isinstance(split, AsOfSplit) or stage not in ("tune", "audit"):
            raise ValueError("Supply as_of_split and stage tune or audit")
        split._check(X)
        if split.date_key != self.time or (
            split.label_key and self.label_available_at != split.label_key
        ):
            raise ValueError("Align decision and label times with the split")
        if isinstance(y, pd.Series) and not y.index.equals(X.index):
            raise ValueError("Misaligned y")
        if np.shape(y) != (len(X),):
            raise ValueError("Expected a complete vector aligned to X")
        cut = 1 if stage == "tune" else 2
        tr = np.concatenate(split.parts[:cut])
        va = split[cut]
        train = self.fit_transform(
            X.iloc[tr], y.iloc[tr] if isinstance(y, pd.Series) else np.asarray(y)[tr]
        )
        return train, self.transform(X.iloc[va])

    def _describe(self, x, query, y, d, idx, strata):
        n = len(idx)
        if n == 0:
            return [0, 0] + [np.nan] * (len(self.fields_) - 2)
        dist = d[idx]
        labels = y[idx]
        near = np.partition(dist, min(self.k, n) - 1)[: self.k]
        j, tail = _rank(dist, labels, None if strata is None else strata[idx])
        radius = near.max()
        row = [
            n,
            int(labels.sum()),
            labels.mean(),
            near.mean(),
            radius,
            1 / radius if radius > 0 else np.nan,
            j,
            tail,
        ]
        closest = []
        for c in (0, 1):
            mask = labels == c
            subset = dist[mask]
            if not len(subset):
                row.extend([np.nan] * 4)
                closest.append(np.nan)
                continue
            closest.append(subset.min())
            knn = np.partition(subset, min(self.k, len(subset)) - 1)[: self.k]
            center = x[idx[mask]].mean(axis=0)
            scale = np.linalg.norm(query) * np.linalg.norm(center)
            angle = np.arccos(np.clip(query @ center / scale, -1.0, 1.0)) if scale else np.nan
            row.extend([closest[-1], knn.mean(), np.linalg.norm(query - center), angle])
        row.append(closest[1] / closest[0] if closest[0] > 0 else np.nan)
        return row

    def transform(self, X):
        check_is_fitted(self, "bank_")
        ready, x, y, entities, uid, strata = self.bank_
        if len(X) * len(self.names_) * 8 > memory_limit() // 3:
            raise MemoryError("Use smaller query batches")
        query, t, avail = self._values(X)
        result = np.full((len(X), len(self.names_)), np.nan)
        people, events = _id(X, self.entity), _id(X, self.event_id)
        for i in np.flatnonzero((avail <= t) & np.isfinite(query).all(1)):
            end = np.searchsorted(ready, t[i], "left")
            start = 0 if self.max_refs is None else max(0, end - self.max_refs)
            d = cdist(query[i : i + 1], x[start:end])[0]
            idx = np.arange(len(d))
            if uid is not None:
                idx = idx[uid[start:end] != events[i]]
            for j, s in enumerate(self.scopes_):
                pos = (
                    idx
                    if s == "all"
                    else idx[(entities[start:end][idx] == people[i]) == (s == "personal")]
                )
                result[i, j * len(self.fields_) : (j + 1) * len(self.fields_)] = self._describe(
                    x[start:end],
                    query[i],
                    y[start:end],
                    d,
                    pos,
                    None if strata is None else strata[start:end],
                )
        out = pd.DataFrame(result, index=X.index, columns=self.names_)
        out.attrs["geometry"] = "exact"
        out.attrs["tail"] = "conditional_exchangeability" if self.exchangeable else "diagnostic"
        return out

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "bank_")
        return np.asarray(self.names_, object)
