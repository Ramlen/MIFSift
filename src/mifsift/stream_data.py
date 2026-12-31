"""Replayable bounded batches, frozen encoders and mergeable sufficient statistics."""

from __future__ import annotations

from itertools import chain
from numbers import Integral
from zlib import crc32

import numpy as np
import pandas as pd

from .backend import bucketize, reduce_bins
from .data import chunks
from .devices import map_rows


def _numeric(s):
    try:
        x = s.to_numpy(dtype=float, na_value=np.nan, copy=False)
    except (TypeError, ValueError):
        x = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return x


def _cuts(values, bins):
    if not len(values):
        return np.empty(0)
    q = np.arange(1, bins) / bins
    edges = np.unique(np.quantile(values, q, method="inverted_cdf"))
    if len(edges) < len(q) or edges[-1] == values.max():
        levels = pd.unique(values)
        if len(levels) <= bins:
            return np.sort(levels)[:-1]
        edges = edges[edges < values.max()]
    return edges


def _encode_labels(y, labels):
    if pd.isna(y).any():
        raise ValueError("Missing target labels are not allowed")
    local, levels = pd.factorize(y)
    mapping = []
    for v in levels:
        if v not in labels:
            if len(labels) >= 128:
                raise ValueError("Expected 2..128 target classes")
            labels[v] = len(labels)
        mapping.append(labels[v])
    return np.asarray(mapping, dtype=np.int32)[local]


def _batches(data, target, size):
    source = data() if callable(data) else (data,)
    if isinstance(source, pd.DataFrame):
        source = (source,)
    vector = not isinstance(target, (str, Integral))
    if vector and np.ndim(target) != 1:
        raise ValueError("target must be an aligned vector")
    seen = 0
    for frame in source:
        if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
            raise ValueError("Expected DataFrame batches with unique columns")
        if not vector and target not in frame:
            raise ValueError("Missing target column")
        for i in range(0, len(frame), size):
            part = frame.iloc[i : i + size]
            if vector:
                end = seen + len(part)
                if end > len(target):
                    raise ValueError("target is shorter than the stream")
                if isinstance(target, pd.Series):
                    yy = target.iloc[seen:end]
                    if not part.index.equals(yy.index):
                        raise ValueError("target index must match stream order")
                else:
                    yy = target[seen:end]
            else:
                yy = part[target]
            seen += len(part)
            yield part, np.asarray(yy)
    if vector and seen != len(target):
        raise ValueError("target length does not match stream")


class StreamingData:
    """Aggregate observed X,Y tables by stratum, optionally with raw numeric moments."""

    def __init__(
        self,
        data,
        target,
        features,
        given,
        cats,
        positive_label,
        size,
        fit_rows,
        discrete,
        cfg,
        budget,
        plan,
        schema,
        methods,
        cpu=1,
    ):
        self.data, self.target, self.size, self.budget = data, target, size, budget
        self.cfg, self.discrete, self.plan = cfg, discrete, plan
        self.cpu = cpu
        self.passes = 1
        self.n = 0
        self.moments = bool(set(methods) & {"pearson", "anova"}) and not discrete
        self.joint = bool(given) and set(methods) != {"mrmr"}
        self.check = "mrmr" in methods
        stream = _batches(data, target, size)
        first = next(stream, None)
        if first is None:
            raise ValueError("Empty stream")
        self.names = schema(first[0], target, features, given, cats)
        self.given, self.cats = given, cats.copy()
        self.columns = self.names + given
        self.matches = {}
        self.encoders = {}
        self.labels = {}
        self.width = 256 if discrete else max(cfg.bins, cfg.max_categories) + 1
        p = len(self.names)
        self.missing = np.zeros(p, dtype=np.int64)
        self.minimum = np.full(p, np.inf)
        self.maximum = np.full(p, -np.inf)
        self.scale = np.zeros(p)
        self.impute = np.zeros(p)
        self.fingerprint = dict.fromkeys(self.columns, 0)
        self.counts = None
        # A prefix is retained only while learning bin edges and category dictionaries.
        iterator = chain(iter([first]), stream)
        del first
        if discrete:
            self.fit_rows = 0
        else:
            cap = min(fit_rows, max(1, budget // (64 * (len(self.columns) + 1))))
            iterator = self._fit(iterator, cap)
        self.lookups = []
        if self.joint:
            for _ in given:
                self.lookups.append({})
        for frame, labels in iterator:
            self._collect(frame, labels)
        self.duplicates = set(self.matches)
        if len(self.labels) < 2:
            raise ValueError("Expected at least two target classes")
        from .association import BINARY_EFFECTS

        if len(self.labels) != 2 and set(methods) & {"pearson", *BINARY_EFFECTS}:
            raise ValueError("pearson, hellinger, iv and balanced_js require a binary target")
        ordered = pd.Index(list(self.labels)).sort_values()
        if positive_label is not None:
            if len(ordered) != 2 or positive_label not in ordered:
                raise ValueError("positive_label must be a known binary label")
            if ordered[0] == positive_label:
                ordered = ordered[::-1]
        permutation = [self.labels[label] for label in ordered]
        if permutation != list(range(len(ordered))):
            self.counts = self.counts[:, :, :, permutation]
            if self.moments:
                self.means, self.m2 = self.means[:, :, permutation], self.m2[:, :, permutation]
        self.labels = ordered.to_numpy()
        self.constant = (self.counts.sum(axis=(1, 3)) > 0).sum(axis=1) < 2
        if not discrete:
            for i, c in enumerate(self.names):
                if c not in self.cats:
                    self.constant[i] = self.missing[i] == self.n or (
                        not self.missing[i] and self.minimum[i] == self.maximum[i]
                    )

    def _fit(self, iterator, cap):
        parts = []
        remaining = cap
        for x, y in iterator:
            if set(self.columns) - set(x):
                raise ValueError("Batch is missing required columns")
            k = min(len(x), remaining)
            parts.append((x.iloc[:k][self.columns].copy(), y[:k].copy()))
            remaining -= k
            if not remaining:
                if k < len(x):
                    iterator = chain(iter([(x.iloc[k:], y[k:])]), iterator)
                break
        self.fit_rows = cap - remaining
        for j, c in enumerate(self.columns):
            s = pd.concat([x[c] for x, _ in parts], ignore_index=True)
            is_number = pd.api.types.is_numeric_dtype(s) or (
                s.dtype.kind == "O"
                and pd.api.types.infer_dtype(s, skipna=True)
                in {"integer", "floating", "mixed-integer-float", "decimal"}
            )
            if c in self.cats or not is_number or pd.api.types.is_bool_dtype(s):
                self.cats.add(c)
                counts = s.value_counts()
                self.encoders[c] = counts[counts > 0].nlargest(self.cfg.max_categories - 1).index
            else:
                a = _numeric(s)
                a = a[np.isfinite(a)]
                self.encoders[c] = _cuts(a, self.cfg.bins)
                if self.moments and j < len(self.names) and len(a):
                    # Avoid overflow at the midpoint of two extreme observations.
                    mid = (len(a) - 1) // 2
                    a.partition((mid, len(a) // 2))
                    self.impute[j] = a[mid] * 0.5 + a[len(a) // 2] * 0.5
        # Release the calibration sample before reading the rest of the stream.
        return chain(iter(parts), iterator)

    def _column(self, c, series, *, index=None, checksum=None):
        raw = None
        if self.discrete:
            if series.dtype != np.dtype("uint8"):
                raise ValueError("discrete=True requires uint8 feature columns")
            code = series.to_numpy(copy=False)
        elif c in self.cats:
            code = (self.encoders[c].get_indexer(series) + 2).astype(np.uint8)
            code[series.isna().to_numpy()] = 0
        else:
            raw = _numeric(series)
            code = bucketize(raw, self.encoders[c], self.size, self.plan)
        if self.check:
            checksum[c] = crc32(np.ascontiguousarray(code), checksum[c])
        if index is not None and not self.discrete:
            self.missing[index] += np.count_nonzero(code == 0)
            if raw is not None:
                valid = raw[code != 0]
                self.minimum[index] = min(self.minimum[index], valid.min(initial=np.inf))
                self.maximum[index] = max(self.maximum[index], valid.max(initial=-np.inf))
        return code, raw

    def _strata(self, x):
        z = None
        for c, lookup in zip(self.given, self.lookups):
            codes, _ = self._column(c, x[c], checksum=self.fingerprint)
            key = codes if z is None else z.astype(np.int64) * 256 + codes
            # A sparse, high numbered stratum must not allocate a dense map up to
            # max_strata * 256 when processing only a few rows.
            high = int(key.max())
            sparse = high > min(self.budget // 24, max(65536, 16 * len(x)))
            if sparse:
                active, inverse = np.unique(key, return_inverse=True)
            else:
                active = np.flatnonzero(np.bincount(key))
            for k in active:
                if k not in lookup:
                    if len(lookup) >= self.cfg.max_strata:
                        raise ValueError(
                            "Too many joint strata for select_stream. Reduce bins or conditional columns."
                        )
                    lookup[k] = len(lookup)
            levels = np.array([lookup[k] for k in active], dtype=np.int32)
            if sparse:
                z = levels[inverse]
            else:
                mapping = np.empty(high + 1, np.int32)
                mapping[active] = levels
                z = mapping[key]
        if self.check and not self.joint:
            for c in self.given:
                self._column(c, x[c], checksum=self.fingerprint)
        return z

    def _grow(self, nz, nk):
        if self.counts is not None and self.counts.shape[1::2] == (nz, nk):
            return
        shape = (len(self.names), nz, self.width, nk)
        if 24 * int(np.prod(shape)) > self.budget:
            raise MemoryError(
                "Stream histograms exceed memory budget. Reduce bins, strata or candidates."
            )

        def expand(a, shape, dtype):
            out = np.zeros(shape, dtype=dtype)
            if a is not None:
                out[tuple(slice(0, v) for v in a.shape)] = a
            return out

        self.counts = expand(self.counts, shape, np.int64)
        if self.moments:
            shape = (len(self.names), nz, nk)
            self.means = expand(getattr(self, "means", None), shape, float)
            self.m2 = expand(getattr(self, "m2", None), shape, float)

    def _add_moments(self, i, raw, ids, sizes, previous):
        # Chan's parallel variance formula after a shared affine transform.
        anchor = self.impute[i]
        x = np.where(np.isfinite(raw), raw, anchor)
        peak = max(abs(x.min()), abs(x.max()), abs(anchor))
        old = self.scale[i]
        if peak and (not old or peak > 1e100 or old != 1):
            unit = max(old, peak if peak > 1e100 or peak < 1e-100 else 1.0)
            if old and unit != old:
                factor = old / unit
                self.means[i] *= factor
                self.m2[i] *= factor * factor
            self.scale[i] = unit
        unit = self.scale[i] or 1.0
        if unit > 1e100:
            x = x / unit - anchor / unit
        else:
            x = (x - anchor) / unit
        n = sizes.ravel()
        # With strata, a column can be constant within every group but vary
        # between groups. Center each group before summing to avoid inventing
        # a within-group signal from accumulation error at unequal class sizes.
        if len(sizes) > 1:
            reference = np.zeros(n.size)
            reference[ids] = x
            mean = reference + np.bincount(
                ids, weights=x - reference[ids], minlength=n.size
            ) / np.maximum(n, 1)
        else:
            mean = np.bincount(ids, weights=x, minlength=n.size) / np.maximum(n, 1)
        residue = x - mean[ids]
        m2 = np.bincount(ids, weights=residue * residue, minlength=n.size).reshape(sizes.shape)
        total = np.maximum(sizes + previous, 1)
        delta = mean.reshape(sizes.shape) - self.means[i]
        self.means[i] += delta * (sizes / total)
        self.m2[i] += m2 + delta**2 * (previous * (sizes / total))

    def _match_given(self, x):
        # A signature can only exclude a match. Confirm exact raw equality on every row.
        if not self.n:

            def signature(c):
                return tuple(None if pd.isna(v) else v for v in x[c].iloc[:64].tolist())

            lookup = {}
            for old in self.given:
                lookup.setdefault(signature(old), []).append(old)
            self.matches = {c: lookup[signature(c)] for c in self.names if signature(c) in lookup}

        def same(a, b):
            if a.equals(b):
                return True
            valid = a.notna()
            if not valid.equals(b.notna()):
                return False
            return a[valid].astype(object).eq(b[valid].astype(object)).all()

        for c in list(self.matches):
            self.matches[c] = [old for old in self.matches[c] if same(x[c], x[old])]
            if not self.matches[c]:
                del self.matches[c]

    def _parallel_counts(self, x, ids, nz, nk):
        """Parallel CPU scan of already encoded tiles, retaining no row data.

        Prepare pandas views and optional checksums on the owning thread.
        Each worker then owns a disjoint range of histogram slots. Reuse
        the pool for this invocation only, even when the stream is long.
        """
        n, p = len(x), len(self.names)
        if self.plan != "cpu" or not self.discrete or n < 32768 or n * p < 1_048_576:
            return False
        cells = self.width * nz * nk
        if cells > 16_777_216:
            return False
        scratch = 24 * n + 16 * cells
        workers = min(
            6, self.cpu, p, (n * p + 1_048_575) // 1_048_576, self.budget // (4 * scratch)
        )
        if workers < 2:
            return False
        views = [self._column(c, x[c], checksum=self.fingerprint)[0] for c in self.names]

        def partial(device, part):
            for i in range(part.start, part.stop):
                hist = reduce_bins(
                    [views[i]], self.width, self.size, device, context=ids, levels=nz * nk
                )
                self.counts[i] += hist.reshape(self.width, nz, nk).transpose(1, 0, 2)

        map_rows(("cpu",) * workers, p, partial)
        return True

    def _collect(self, x, y):
        if set(self.columns) - set(x):
            raise ValueError("Batch is missing required columns")
        if self.given:
            self._match_given(x)
        y = _encode_labels(y, self.labels)
        z = self._strata(x)
        nz = len(self.lookups[-1]) if self.joint else 1
        nk = len(self.labels)
        self._grow(nz, nk)
        ids = y if z is None else z * nk + y
        if self._parallel_counts(x, ids, nz, nk):
            self.n += len(x)
            return
        if self.moments:
            previous = self.counts[0].sum(axis=1)
            sizes = np.bincount(ids, minlength=nz * nk).reshape(nz, nk)
        width = max(1, min(self.cfg.feature_batch_size, 16_777_216 // (nz * nk * self.width)))
        for indices in chunks(range(len(self.names)), width):
            block = []
            for i in indices:
                c = self.names[i]
                code, raw = self._column(c, x[c], index=i, checksum=self.fingerprint)
                block.append(code)
                if self.moments and raw is not None:
                    self._add_moments(i, raw, ids, sizes, previous)
            hist = reduce_bins(block, self.width, self.size, self.plan, context=ids, levels=nz * nk)
            self.counts[indices.start : indices.stop] += hist.reshape(
                len(indices), self.width, nz, nk
            ).transpose(0, 2, 1, 3)
        self.n += len(x)

    def pair_tables(self, reference, active):
        """One additional scan per chosen reference, with a bounded pair histogram."""
        p = len(active)
        used = np.flatnonzero(self.counts.sum(axis=(0, 1, 3)))
        w = int(used[-1]) + 1
        v = w if reference in self.names else self.width
        if self.counts.nbytes + 16 * p * w * v > self.budget:
            raise MemoryError("mrmr exceeds the stream memory budget. Reduce bins or candidates.")
        pairs = np.zeros((p, w, v), np.int64)
        seen = 0
        checksum = dict.fromkeys(self.columns, 0)
        for x, _ in _batches(self.data, self.target, self.size):
            if set(self.columns) - set(x):
                raise ValueError("Batch is missing required columns during replay")
            z, _ = self._column(reference, x[reference], checksum=checksum)
            if len(z) and int(z.max()) >= v:
                raise ValueError("Data changed during mrmr replay")
            for indices in chunks(
                range(p), min(self.cfg.feature_batch_size, 16_777_216 // (w * v))
            ):
                block = []
                for j in indices:
                    c = self.names[active[j]]
                    codes, _ = self._column(c, x[c], checksum=checksum)
                    if len(codes) and int(codes.max()) >= w:
                        raise ValueError("Data changed during mrmr replay")
                    block.append(codes)
                tab = reduce_bins(block, w, self.size, self.plan, context=z, levels=v)
                pairs[indices.start : indices.stop] += tab.reshape(len(indices), w, v)
            seen += len(x)
        checked = [reference] + [self.names[i] for i in active]
        if seen != self.n or any(checksum[c] != self.fingerprint[c] for c in checked):
            raise ValueError("mrmr requires repeatable batches in the same order for each pass")
        self.passes += 1
        return pairs
