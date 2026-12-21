"""Bounded class-conditional geometry. The caller supplies disjoint query folds."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .memory_guard import guard
from .resources import memory_budget
from .sampling import take_rows


def geometry_specs(columns, classes, effort):
    """Describe features in the same order for every fold, including absent classes."""
    if effort == "light" or len(columns) == 0:
        return []
    ops = [
        ("nearest", 1, "min_{z ∈ R_c} ‖x − z‖₂", "Расстояние до ближайшей опоры класса"),
        ("mean_distance", 3, "mean d₁…₃(x, c)", "Среднее расстояние до трёх ближайших опор класса"),
        (
            "log_margin",
            3,
            "log1p(min_{j ≠ c} D₃(j)) − log1p(D₃(c))",
            "Преимущество класса перед ближайшим соперником. D₃ — среднее расстояние до трёх ближайших опор",
        ),
    ]
    if effort == "heavy":
        ops += [
            (
                "log_distance",
                10,
                "log1p(mean d₁…₁₀(x, c))",
                "Логарифм единицы плюс среднее расстояние до десяти ближайших опор класса",
            ),
            (
                "local_center",
                32,
                "‖x − mean(N₃₂(x, c))‖₂",
                "Расстояние до центра 32 ближайших опор класса",
            ),
            (
                "neighbor_share",
                16,
                "mean(1[y = c] for N₁₆(x))",
                "Доля класса среди 16 ближайших опор всех классов",
            ),
        ]
    result = []
    for op, k, formula, meaning in ops:
        for i, label in enumerate(classes):
            if len(classes) == 2 and i == 0 and op in ("log_margin", "neighbor_share"):
                continue
            result.append(
                dict(
                    op=op,
                    label_index=i,
                    k=k,
                    formula=f"{formula}, c = {label}",
                    description=(
                        f"Класс «{label}». {meaning}. Евклидово расстояние после "
                        "масштабирования по медиане и межквартильному размаху."
                    ),
                )
            )
    return result


def _sample(y, n_classes, cap, seed, rows):
    """Uniform sample without replacement per class, bounded even for long frames."""
    # A row's independent priority survives exactly when it is among the class's
    # smallest 'cap' priorities. Never allocate one permutation per full class.
    rng = np.random.default_rng(seed)
    retained = {}
    for start in range(0, len(y) if rows is None else len(rows), 65536):
        block = slice(start, start + 65536)
        labels = y[block if rows is None else rows[block]]
        priority = rng.random(len(labels))
        for label in np.unique(labels):
            if not 0 <= label < n_classes:
                raise ValueError("Invalid reference class code")
            pos = np.flatnonzero(labels == label)
            weights = priority[pos]
            pos += start
            if rows is not None:
                pos = rows[pos]
            if label in retained:
                old_pos, old_weights = retained[label]
                pos = np.concatenate((old_pos, pos))
                weights = np.concatenate((old_weights, weights))
            if len(pos) > cap:
                keep = np.argpartition(weights, cap - 1)[:cap]
                pos, weights = pos[keep], weights[keep]
            retained[label] = pos, weights
    if not retained:
        return np.empty(0, dtype=int)
    return np.sort(np.concatenate([pos for pos, _ in retained.values()]))


def _weights(distances, k):
    """Fractional inclusion weights for observations tied at the k-th radius."""
    k = min(k, distances.shape[1])
    radius = np.partition(distances, k - 1, axis=1)[:, k - 1, None].copy()
    inside = distances < radius
    tied = distances == radius
    share = (k - inside.sum(axis=1)) / tied.sum(axis=1)
    weights = tied * share[:, None]
    weights += inside
    weights /= k
    return weights


class Geometry:
    """Reference-backed Euclidean features in training-only robust coordinates.

    compute() accepts new or held-out rows. There is intentionally no attempt
    to infer self-neighbors by value, since legitimate duplicates may occur.
    """

    def __init__(
        self,
        columns,
        n_classes,
        *,
        max_per_class=1024,
        random_state=42,
        batch_size=1024,
        memory_mb=64,
    ):
        for value in (n_classes, max_per_class, batch_size, memory_mb):
            if (
                not isinstance(value, (int, np.integer))
                or isinstance(value, (bool, np.bool_))
                or value < 1
            ):
                raise ValueError("Geometry sizes must be positive integers")
        self.columns = tuple(columns)
        self.n_classes = int(n_classes)
        self.max_per_class = int(max_per_class)
        self.random_state = random_state
        self.batch_size = int(batch_size)
        self.memory_mb = int(memory_mb)

    def _matrix(self, frame, *, learn=False):
        result = np.empty((len(frame), len(self.columns)), dtype=float)
        if learn:
            self.scaling_ = []
        for j, c in enumerate(self.columns):
            col = frame[c]
            if col.dtype.kind == "O":
                col = pd.to_numeric(col, errors="coerce")
            x = col.to_numpy(dtype=float, na_value=np.nan)
            ok = np.isfinite(x)
            z = result[:, j]
            if learn:
                # A preliminary rescaling avoids overflow in the IQR for inputs
                # close to the extrema of float64. It cancels in the final ratio.
                finite = x[ok]
                span, center, scale = 1.0, 0.0, 0.0
                if len(finite) > 1 and finite.max() != finite.min():
                    span = np.max(np.abs(finite))
                    finite /= span
                    lo, center, hi = np.quantile(finite, (0.25, 0.5, 0.75))
                    scale = (hi - lo) or finite.std()
                self.scaling_.append((span, center, scale))
            span, center, scale = self.scaling_[j]
            if not scale:
                z.fill(0.0)
                continue
            with np.errstate(over="ignore"):
                np.divide(x, span, out=z)
                z -= center
                z /= scale
            z[~ok] = 0.0
            np.clip(z, -1e100, 1e100, out=z)
        return result

    def fit(self, frame, y, *, rows=None):
        """Limit both references and scaling to positions already labelled at query time."""
        labels = np.asarray(y)
        if (
            labels.ndim != 1
            or len(labels) != len(frame)
            or (len(labels) and labels.dtype.kind not in "iu")
        ):
            raise ValueError("Expected one integer class code per reference")
        n = len(labels)
        if rows is not None:
            rows = np.asarray(rows)
            if rows.ndim != 1 or (
                rows.size and (rows.dtype.kind not in "iu" or rows.min() < 0 or rows.max() >= n)
            ):
                raise ValueError("Invalid reference rows")
            if (rows[1:] <= rows[:-1]).any() and len(np.unique(rows)) != len(rows):
                raise ValueError("Duplicate reference rows")
            n = len(rows)
        capacity = min(n, self.n_classes * self.max_per_class)
        guard(
            "geometry references",
            capacity * (48 * len(self.columns) + 64) + 64 * min(n, 65536),
        )
        chosen = _sample(labels, self.n_classes, self.max_per_class, self.random_state, rows)
        sample = take_rows(frame, chosen, self.columns) if len(chosen) else frame.iloc[:0]
        matrix = self._matrix(sample, learn=True)
        codes = labels[chosen]
        self.references_ = matrix[np.argsort(codes, kind="stable")]
        self.slices_ = {}
        start = 0
        for c, n in zip(*np.unique(codes, return_counts=True)):
            self.slices_[int(c)] = slice(start, start + n)
            start += n
        return self

    def compute(self, frame, specs):
        """Generate exactly the requested columns, in input order."""
        if not specs or not len(frame) or not len(self.references_):
            guard("geometry output", 8 * len(frame) * len(specs))
            return np.full((len(frame), len(specs)), np.nan)
        required = {}
        for j, spec in enumerate(specs):
            required.setdefault(spec["label_index"], {})[spec["op"]] = j
        share = any("neighbor_share" in ops for ops in required.values())
        margin = any("log_margin" in ops for ops in required.values())
        width = (
            len(self.references_) if share else max(s.stop - s.start for s in self.slices_.values())
        )
        # Distance matrix, kth-radius scratch, fractional tie weights, class
        # means and the two coordinate matrices. The output is budgeted apart.
        per_row = 32 * width + 64 * len(self.columns) + 24 * self.n_classes + 256
        output = 8 * len(frame) * len(specs)
        guard("geometry output", output + per_row)
        budget = min(self.memory_mb << 20, memory_budget() - output)
        batch = min(self.batch_size, budget // per_row)
        if batch < 1:
            raise MemoryError("Insufficient geometry workspace. Reduce the reference size.")
        result = np.full((len(frame), len(specs)), np.nan)
        for start in range(0, len(frame), batch):
            block = slice(start, start + batch)
            query = self._matrix(frame.iloc[block])
            self._block(query, result[block], required, share, margin)
        return result

    def _block(self, query, out, required, share, margin):
        # Only pooled voting requires a block spanning all represented classes.
        if share:
            pooled = cdist(query, self.references_)
            votes = _weights(pooled, 16)
            for c, sl in self.slices_.items():
                if "neighbor_share" in required.get(c, {}):
                    out[:, required[c]["neighbor_share"]] = votes[:, sl].sum(axis=1)
            del votes
        if margin:
            means = np.full((len(query), self.n_classes), np.inf)
        for c, sl in self.slices_.items():
            ops = required.get(c, {})
            if not margin and not ops.keys() - {"neighbor_share"}:
                continue
            points = self.references_[sl]
            dist = pooled[:, sl] if share else cdist(query, points)
            if "local_center" in ops:
                center = _weights(dist, 32) @ points
                out[:, ops["local_center"]] = np.linalg.norm(query - center, axis=1)
            if "nearest" in ops:
                out[:, ops["nearest"]] = dist.min(axis=1)
            top = []
            if margin or "mean_distance" in ops:
                top.append(min(3, len(points)) - 1)
            if "log_distance" in ops:
                top.append(min(10, len(points)) - 1)
            if top:
                dist.partition(top, axis=1)
            if margin or "mean_distance" in ops:
                d3 = dist[:, :3].mean(axis=1)
                if margin:
                    means[:, c] = d3
                if "mean_distance" in ops:
                    out[:, ops["mean_distance"]] = d3
            if "log_distance" in ops:
                out[:, ops["log_distance"]] = np.log1p(dist[:, :10].mean(axis=1))
        if margin and len(self.slices_) > 1:
            first = means.argmin(axis=1)
            best = np.partition(means, 1, axis=1)[:, :2]
            for c in self.slices_:
                if "log_margin" in required.get(c, {}):
                    rival = np.where(first == c, best[:, 1], best[:, 0])
                    out[:, required[c]["log_margin"]] = np.log1p(rival) - np.log1p(means[:, c])
