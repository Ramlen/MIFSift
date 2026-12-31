"""Input validation, fold handling and train-only encoders."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, TimeSeriesSplit

from .backend import bucketize
from .devices import validate_device
from .early_sample import gather
from .normalization import MODES
from .objective import Objective
from .sampling import take_rows


@dataclass(frozen=True)
class Config:
    """Optional tuning knobs, shared by every invocation of select."""

    bins: int = 16
    max_categories: int = 64
    bin_sample: int | None = 200_000
    max_strata: int = 128
    conditioning: str = "auto"
    feature_batch_size: int = 16
    row_batch_size: int = 131_072
    bias_correction: bool = True
    extra_metrics: bool = True
    fdr: str = "bh"
    depth: int = 3
    iterations: int = 24
    learning_rate: float = 0.12
    min_leaf: int = 20
    l2: float = 5.0
    repeats: int = 3
    threads: int = 2
    alert_fraction: float = 0.01
    max_fpr: float = 0.01
    neural_steps: int = 150
    gate_steps: int = 150
    neural_batch_size: int = 2048
    hidden: int = 32
    neural_lr: float = 0.003
    gate_lr: float = 0.025
    sparsity: float = 0.01
    drift: float = 0.01
    gate_radius: float = 1.0
    mine_loss: str = "dv"
    cat_encoding: str = "native"
    cat_overrides: Mapping = field(default_factory=dict)
    cat_order: str = "time"
    cat_smoothing: float = 20.0
    cat_prior: float | None = None
    cat_permutations: int = 3
    cat_onehot_limit: int = 12
    cat_pilot_size: int = 50_000
    cat_metric: str | Callable = "ap"
    mrmr_variant: str = "normalized"
    mrmr_trace: bool = False
    gate_regularizer: str = "ratio"
    interval_strength: float = 0.01
    project_gates: bool = False
    pair_max_pairs: int = 4096
    pair_memory_mb: int = 256
    classic_max_rows: int | None = None
    mi_normalization: str = "target"
    mi_report_all: bool = False
    joint_max_states: int = 65_536
    shapley_permutations: int = 128
    shapley_exact_max: int = 8
    loco_model: str = "boost"
    mask_batch_size: int = 8

    @property
    def temporal(self):
        return self.cat_order == "time" and any(
            x in ("auto", "ordered", "frequency")
            for x in (self.cat_encoding, *self.cat_overrides.values())
        )

    def __post_init__(self):
        if not isinstance(self.loco_model, str) or self.loco_model not in ("boost", "tree"):
            raise ValueError("loco_model must be 'boost' or 'tree'")
        if not isinstance(self.mi_normalization, str) or self.mi_normalization not in MODES:
            raise ValueError(f"Choose mi_normalization from {MODES}")
        if not isinstance(self.mi_report_all, (bool, np.bool_)):
            raise ValueError("mi_report_all must be boolean")
        if (
            not isinstance(self.shapley_exact_max, int)
            or isinstance(self.shapley_exact_max, bool)
            or not 0 <= self.shapley_exact_max <= 12
        ):
            raise ValueError("shapley_exact_max must be an integer in [0,12]")
        for name in (
            "mask_batch_size",
            "joint_max_states",
            "shapley_permutations",
            "pair_max_pairs",
            "pair_memory_mb",
            "bins",
            "max_categories",
            "max_strata",
            "feature_batch_size",
            "row_batch_size",
            "depth",
            "iterations",
            "min_leaf",
            "repeats",
            "threads",
            "neural_steps",
            "gate_steps",
            "neural_batch_size",
            "hidden",
            "cat_permutations",
            "cat_onehot_limit",
            "cat_pilot_size",
        ):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not (2 <= self.bins <= 254 and 2 <= self.max_categories <= 254):
            raise ValueError("bins and max_categories must be in [2,254]")
        if self.bin_sample is not None and (
            not isinstance(self.bin_sample, int) or self.bin_sample < 2
        ):
            raise ValueError("bin_sample must be None or an integer >= 2")
        if self.classic_max_rows is not None and (
            isinstance(self.classic_max_rows, bool)
            or not isinstance(self.classic_max_rows, int)
            or self.classic_max_rows < 2
        ):
            raise ValueError("classic_max_rows must be None or an integer >= 2")
        if self.mrmr_variant not in ("normalized", "mid"):
            raise ValueError("Choose mrmr_variant='normalized' or 'mid'")
        if not isinstance(self.mrmr_trace, (bool, np.bool_)):
            raise ValueError("mrmr_trace must be boolean")
        options = ("native", "auto", "ordered", "frequency", "onehot")
        if (
            not isinstance(self.cat_overrides, Mapping)
            or self.cat_encoding not in options
            or any(opt not in options for opt in self.cat_overrides.values())
        ):
            raise ValueError(f"Choose cat_encoding and cat_overrides from {options}")
        if self.cat_order not in ("time", "random") or not (
            callable(self.cat_metric)
            or (
                isinstance(self.cat_metric, str) and self.cat_metric in ("ap", "logloss", "roc_auc")
            )
        ):
            raise ValueError(
                "Choose cat_order=time/random and cat_metric=ap/logloss/roc_auc or callable"
            )
        if self.cat_prior is not None and not 0 <= self.cat_prior <= 1:
            raise ValueError("cat_prior must be a probability or None")
        if not np.isfinite(self.cat_smoothing) or self.cat_smoothing <= 0:
            raise ValueError("cat_smoothing must be finite and positive")
        if self.cat_onehot_limit > 254:
            raise ValueError("cat_onehot_limit must be at most 254")
        if self.conditioning not in ("auto", "joint", "risk"):
            raise ValueError("conditioning must be auto, joint or risk")
        if self.fdr not in ("bh", "by") or self.mine_loss not in ("dv", "nwj", "js"):
            raise ValueError("Use fdr=bh/by and mine_loss=dv/nwj/js")
        for name in ("learning_rate", "l2", "neural_lr", "gate_lr", "gate_radius"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not (0 < self.alert_fraction <= 1 and 0 < self.max_fpr <= 1):
            raise ValueError("alert_fraction and max_fpr must be in (0, 1]")
        if not (0 <= self.sparsity < np.inf and 0 <= self.drift < np.inf):
            raise ValueError("sparsity and drift must be finite and non-negative")
        if self.gate_regularizer not in ("ratio", "interval", "interval_l1", "segment_l2", "none"):
            raise ValueError(
                "gate_regularizer must be ratio, interval, interval_l1, segment_l2 or none"
            )
        if not isinstance(self.project_gates, (bool, np.bool_)):
            raise ValueError("project_gates must be boolean")
        if (
            isinstance(self.interval_strength, (bool, np.bool_))
            or not isinstance(self.interval_strength, (int, float, np.integer, np.floating))
            or not 0 <= self.interval_strength < np.inf
        ):
            raise ValueError("interval_strength must be finite and non-negative")


def sample_rows(y, limit, rng):
    """Proportional sample in original order, keeping every observed class."""
    if limit is None or len(y) <= limit:
        return None
    counts = np.bincount(y)
    if limit < np.count_nonzero(counts):
        raise ValueError("classic_max_rows must allow at least one row per class")
    quota = counts * (limit / len(y))
    sizes = np.maximum(np.floor(quota).astype(int), counts > 0)
    # Adjust the rounding residual while respecting small and singleton classes.
    while sizes.sum() < limit:
        sizes[np.argmax(np.where(sizes < counts, quota - sizes, -np.inf))] += 1
    while sizes.sum() > limit:
        sizes[np.argmax(np.where(sizes > 1, sizes - quota, -np.inf))] -= 1
    if len(counts) == 2:
        groups = [np.flatnonzero(y == k) for k in range(2)]
    else:
        groups = np.split(np.argsort(y, kind="stable"), np.cumsum(counts)[:-1])
    return np.sort(
        np.concatenate([rng.choice(g, size=n, replace=False) for g, n in zip(groups, sizes)])
    )


def chunks(seq, size):
    for start in range(0, len(seq), size):
        yield seq[start : start + size]


def _names(value):
    if value is None:
        return []
    if isinstance(value, (str, int, np.integer)):
        return [value]
    return list(value)


def _vector(x, frame, name):
    if isinstance(x, pd.Series) and not x.index.equals(frame.index):
        raise ValueError(f"{name} Series index must match data.index in order")
    a = np.asarray(x)
    if a.ndim != 1 or len(a) != len(frame):
        raise ValueError(f"{name} must be a 1D vector of length {len(frame)}")
    if pd.isna(a).any():
        raise ValueError(f"{name} contains missing values")
    return a


def _metric_vectors(data, frame, sample=None):
    """Align row metadata once. Keep evaluation-only columns out of automatic selection."""
    vectors = {}
    reserved = set()
    if data is None:
        return vectors, reserved
    if not isinstance(data, Mapping):
        raise ValueError("metric_data must map keyword names to columns or 1D arrays")
    for key, value in data.items():
        if not isinstance(key, str) or not key.isidentifier():
            raise ValueError("metric_data keys must be valid keyword names")
        if isinstance(value, (str, int, np.integer)):
            if value not in frame:
                raise ValueError(f"Unknown metric_data column: {value!r}")
            reserved.add(value)
            value = frame[value]
        if isinstance(value, pd.Series):
            if not value.index.equals(frame.index):
                raise ValueError(
                    f"metric_data[{key!r}] Series index must match data.index in order"
                )
            if value.name in frame and value.equals(frame[value.name]):
                reserved.add(value.name)
        if sample is not None:
            vectors[key] = gather(value, frame, f"metric_data[{key!r}]", sample.rows)
            continue
        array = np.asarray(value)
        if array.ndim != 1 or len(array) != len(frame):
            raise ValueError(f"metric_data[{key!r}] must be a 1D vector of length {len(frame)}")
        vectors[key] = array
    return vectors, reserved


def _indices(vals, n):
    vals = np.asarray(vals)
    if vals.dtype.kind == "b" and vals.shape == (n,):
        vals = np.flatnonzero(vals)
    if (
        vals.ndim != 1
        or vals.dtype.kind not in "iu"
        or not len(vals)
        or vals.max() >= n
        or vals.min() < 0
    ):
        raise ValueError("Invalid train/validation indices")
    return vals


class Data:
    def __init__(
        self,
        data,
        target,
        features,
        conditional,
        categorical,
        positive_label,
        cv,
        groups,
        baseline,
        baseline_kind,
        device,
        random_state,
        config,
        *,
        defer_object_types=False,
        metric_data=None,
        greater_is_better=True,
        _sample=None,
        _plan=None,
    ):
        if not isinstance(data, pd.DataFrame):
            if hasattr(data, "to_pandas"):
                data = data.to_pandas()
            else:
                array = np.asarray(data)
                if array.ndim != 2:
                    raise ValueError("data must be 2-dimensional")
                data = pd.DataFrame(array, copy=False)
        if not data.columns.is_unique or not len(data):
            raise ValueError("Expected nonempty data with unique column names")
        self.frame, self.cfg, self.n = data, config, len(data)
        self.seed, self.device = random_state, device
        validate_device(device)
        excluded = set()

        def input_vector(value, name):
            column = None
            if isinstance(value, (str, int, np.integer)):
                if value not in data:
                    raise ValueError(f"Unknown {name} column: {value!r}")
                column, value = value, data[value]
            elif (
                isinstance(value, pd.Series)
                and value.name in data
                and value.equals(data[value.name])
            ):
                column = value.name
            if column is not None:
                if column in excluded:
                    raise ValueError("target, groups and baseline must use distinct columns")
                excluded.add(column)
            if _sample is not None:
                return gather(
                    value,
                    data,
                    name,
                    _sample.rows,
                    baseline_kind=baseline_kind if name == "baseline" else None,
                )
            if name == "target" and _plan is not None:
                # A row outside the supervised parts can still carry visible event history.
                if isinstance(value, pd.Series) and not value.index.equals(data.index):
                    raise ValueError("Check target index alignment")
                v = np.asarray(value)
                if v.shape != (len(data),):
                    raise ValueError("Invalid target shape")
                mask = np.zeros(len(data), bool)
                for ix in _plan:
                    mask[ix] = True
                if pd.isna(v[mask]).any():
                    raise ValueError("Missing mature target")
                return pd.Series(v).where(mask).to_numpy()
            return _vector(value, data, name)

        y = input_vector(target, "target")
        self.groups = None if groups is None else input_vector(groups, "groups")
        protected = excluded.copy()
        # Factorize once and sort only the small class dictionary.
        self.y, self.labels = pd.factorize(y, sort=True)
        self.k = len(self.labels)
        if not 2 <= self.k <= 128:
            raise ValueError("Expected a discrete classification target with 2..128 classes")
        if positive_label is not None:
            if self.k != 2 or positive_label not in self.labels:
                raise ValueError("positive_label must be a known label of a binary target")
            if self.labels[0] == positive_label:
                self.labels = self.labels[::-1]
                self.y = np.where(self.y < 0, -1, 1 - self.y)
        self.y = self.y.astype(np.int32, copy=False)
        if self.groups is not None:
            self.groups = pd.factorize(self.groups)[0]
        self.event_times = ()
        from .asof import encoding_view

        self.encoding_view = encoding_view(cv, _plan, self.n)
        self.cv, self.base_model, self.base_margin = cv, None, None
        if baseline_kind not in ("logit", "probability"):
            raise ValueError("baseline_kind must be logit or probability")
        if baseline is not None:
            if self.k != 2:
                raise ValueError("External baselines require binary classification")
            if hasattr(baseline, "predict"):
                self.base_model = baseline
            else:
                b = input_vector(baseline, "baseline").astype(float, copy=False)
                if not np.isfinite(b).all():
                    raise ValueError("Baseline must be finite")
                if baseline_kind == "probability":
                    if (b < 0).any() or (b > 1).any():
                        raise ValueError("Probabilities must be in [0,1]")
                    from scipy.special import logit

                    b = logit(b.clip(1e-12, 1 - 1e-12))
                self.base_margin = b
        self.metric_data, metric_columns = _metric_vectors(metric_data, data, _sample)
        self.greater_is_better = greater_is_better
        self.cat_objective = Objective(config.cat_metric, greater_is_better, parameter="cat_metric")
        self.given = _names(conditional)
        self.features = (
            _names(features)
            if features is not None
            else [
                c
                for c in data
                if c not in excluded and c not in self.given and c not in metric_columns
            ]
        )
        cols = self.features + self.given
        if not self.features or len(set(cols)) != len(cols) or (set(self.features) & excluded):
            raise ValueError(
                "Candidates must be nonempty, unique and disjoint from target, groups, baseline and conditional"
            )
        if not set(cols).issubset(data.columns) or set(self.given) & protected:
            raise ValueError("Unknown feature or forbidden conditional column")
        if self.base_model is not None and not self.given:
            raise ValueError("Pass the fitted model's input columns as conditional")
        self.cats = set(_names(categorical))
        if not self.cats.issubset(data.columns):
            raise ValueError("Unknown categorical feature")
        if _sample is not None:
            self.frame = self.subset_frame(_sample.rows, cols)
            self.n = len(_sample.rows)
        self.pending_types = []
        self.numeric_objects = set()
        self._warned_types = set()
        for col in cols:
            s = data[col]
            if s.dtype == object and col not in self.cats:
                # With a holdout, even the type of an object array is learned on discovery.
                self.pending_types.append(col)
            elif is_bool_dtype(s.dtype) or not is_numeric_dtype(s.dtype):
                self.cats.add(col)
        if not defer_object_types:
            self.resolve_types()
        self.temporal = self.cfg.temporal and bool(self.cats.intersection(cols))
        self._profile = {}
        self.bin_device = "cpu"
        self._code_budget = 0
        self._code_cache = {}
        self._quantile_sample = None

    def subset_frame(self, rows, columns):
        """Take only the requested cells, without copying unused history or audit rows."""
        return take_rows(self.frame, rows, columns)

    def resolve_types(self, screen=None):
        """Lock ambiguous column roles on discovery, before any tuning or audit."""
        for col in self.pending_types:
            values = self.frame[col]
            if screen is not None:
                values = values.iloc[screen]
            if pd.api.types.infer_dtype(values, skipna=True) in (
                "integer",
                "floating",
                "mixed-integer-float",
                "decimal",
            ):
                self.numeric_objects.add(col)
            else:
                self.cats.add(col)
        self.pending_types.clear()
        if set(self.cfg.cat_overrides) - self.cats:
            raise ValueError("cat_overrides keys must identify categorical inputs")
        if screen is not None and not self.temporal and self.cfg.temporal:
            if self.cats.intersection(self.features + self.given):
                raise ValueError(
                    "Temporal encoders require chronological=True or cat_order='random'"
                )

    @cached_property
    def folds(self):
        cv = self.cv
        if isinstance(cv, int):
            if isinstance(cv, bool) or cv < 2 or np.bincount(self.y).min() < cv:
                raise ValueError("cv must be at least 2 and no greater than the rarest class count")
            if self.temporal:
                cv = TimeSeriesSplit(n_splits=cv)
            else:
                splitter = StratifiedKFold if self.groups is None else StratifiedGroupKFold
                cv = splitter(n_splits=cv, shuffle=True, random_state=self.seed)
        if hasattr(cv, "split"):
            cv = cv.split(
                self.frame, self.y, None if isinstance(cv, TimeSeriesSplit) else self.groups
            )
        out = []
        seen = np.zeros(self.n, bool)
        for train, test in cv:
            tr, va = _indices(train, self.n), _indices(test, self.n)
            if self.temporal and (
                tr.max() >= va.min() or np.any(tr[1:] <= tr[:-1]) or np.any(va[1:] <= va[:-1])
            ):
                raise ValueError(
                    "Temporal encoding needs sorted folds with all training rows before validation"
                )
            if any(t[tr[-1]] >= t[va[0]] for t in self.event_times):
                raise ValueError("Keep simultaneous events in one fold using cv")
            seen.fill(False)
            seen[tr] = True
            if seen[va].any() or seen.sum() != len(tr):
                raise ValueError("Overlapping train/validation or duplicate training rows")
            seen[va] = True
            if seen.sum() != len(va) + len(tr):
                raise ValueError("Duplicate validation rows")
            if self.groups is not None:
                gs = np.zeros(self.groups.max() + 1, bool)
                gs[self.groups[tr]] = True
                if gs[self.groups[va]].any():
                    raise ValueError("Groups overlap between train and validation")
            if any(np.unique(self.y[idx]).size < self.k for idx in (tr, va)):
                raise ValueError("Every train and validation fold must contain every class")
            if self.n <= np.iinfo(np.int32).max:
                tr, va = tr.astype(np.int32, copy=False), va.astype(np.int32, copy=False)
            out.append((tr, va))
        if not out:
            raise ValueError("cv yielded no folds")
        return out

    def numeric_values(self, col, s):
        try:
            v = s.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        except (ValueError, TypeError):
            if col not in self.numeric_objects:
                raise
            if col not in self._warned_types:
                warnings.warn(
                    f"Column {col!r} was numeric on discovery. Treating later "
                    "non-numeric values as missing. Use categorical for nominal data.",
                    UserWarning,
                    stacklevel=3,
                )
                self._warned_types.add(col)
            v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        if np.isinf(v).any():
            v = v.copy()
            v[np.isinf(v)] = np.nan
        return v

    def numerical(self, col, rows=None):
        s = self.frame[col]
        if rows is not None:
            s = s.iloc[rows]
        return self.numeric_values(col, s)

    def ordered_numeric(self, col, rows=None):
        """Preserve distinct 64-bit integer ranks on paths that use only order."""
        s = self.frame[col]
        if rows is not None:
            s = s.iloc[rows]
        if s.dtype.kind in "iu" and getattr(s.dtype, "itemsize", 8) >= 8:
            lo, hi = s.min(), s.max()
            if not pd.isna(lo) and (int(lo) < -(2**53) or int(hi) > 2**53):
                # Dense ranks preserve ties, comparison to order statistics,
                # and the position of a median between two successive values.
                codes, _ = pd.factorize(s, sort=True)
                out = codes.astype(np.float64)
                out[codes < 0] = np.nan
                return out
        return self.numeric_values(col, s)

    def profile(self, col):
        if col not in self._profile:
            if col in self.cats:
                s = self.frame[col]
                missing = int(s.isna().sum())
                constant = missing == self.n or (not missing and s.eq(s.iloc[0]).all())
            elif self.frame[col].dtype.kind in "iu":
                s = self.frame[col]
                missing = int(s.isna().sum())
                constant = missing == self.n or (not missing and s.min() == s.max())
            else:
                a = self.numerical(col)
                missing = int(np.isnan(a).sum())
                constant = missing == self.n or (not missing and a.min() == a.max())
            self._profile[col] = dict(
                missing_rate=missing / self.n,
                constant=bool(constant),
                kind="categorical" if col in self.cats else "numeric",
            )
        return self._profile[col]

    def codes(self, col, fit=None, rows=None):
        """One byte per cell. 0 reserved for missing, 1 for other categories."""
        # Only unconditioned transforms on this exact frame may cross method boundaries.
        if fit is None and rows is not None:
            # A risk holdout is the population being discretized. Neither its
            # nuisance fit nor unused rows may set cut points or category levels.
            fit = rows
        if fit is not None or rows is not None or not self._code_budget and not self._code_cache:
            return self._codes(col, fit, rows)
        if col not in self._code_cache:
            values = self._codes(col, None, None)
            if values.nbytes > self._code_budget:
                return values
            self._code_cache[col] = values
            self._code_budget -= values.nbytes
        return self._code_cache[col]

    def _codes(self, col, fit, rows):
        if col in self.cats:
            s = self.frame[col]
            train = s if fit is None else s.iloc[fit]
            counts = train.value_counts(dropna=True)
            levels = counts[counts > 0].nlargest(self.cfg.max_categories - 1).index
            v = s if rows is None else s.iloc[rows]
            code = pd.Index(levels).get_indexer(v).astype(np.int32) + 2
            code[v.isna().to_numpy()] = 0
            return code.astype(np.uint8)
        s = self.frame[col]
        if self.bin_device != "cpu" and s.dtype in (
            np.dtype("float32"),
            np.dtype("int8"),
            np.dtype("int16"),
            np.dtype("uint8"),
        ):
            return self.cut(s.to_numpy(dtype=np.float32, na_value=np.nan), fit, rows)
        return self.cut(self.ordered_numeric(col), fit, rows)

    def cut(self, a, fit=None, rows=None):
        n = len(a) if fit is None else len(fit)
        cap = self.cfg.bin_sample
        all_fit = fit
        if cap is not None and n > cap:
            # Only relative positions are reusable. Map through each fit's own
            # rows, so disjoint CV folds cannot exchange training data.
            key = n, cap, self.seed
            if self._quantile_sample is not None and self._quantile_sample[0] == key:
                sample = self._quantile_sample[1]
            else:
                sample = np.random.default_rng(self.seed).choice(n, cap, replace=False)
                if sample.nbytes <= 2 * 1024**2 and isinstance(self.seed, (int, np.integer)):
                    self._quantile_sample = key, sample
            fit = sample if fit is None else fit[sample]
        ref = a if fit is None else a[fit]
        ref = ref[np.isfinite(ref)]
        v = a if rows is None else a[rows]
        if cap is not None and n > cap and (not len(ref) or ref.min() == ref.max()):
            # A small quantile sample can miss all observed values or a rare flag.
            # Only inspect training rows, and give infinities the same code as NaN.
            full = a if all_fit is None else a[all_fit]
            full = full[np.isfinite(full)]
            if not len(ref):
                ref = full
            elif len(full):
                ref = np.array([full.min(), ref[0], full.max()], dtype=ref.dtype)
        if not len(ref):
            return np.isfinite(v).astype(np.uint8)
        q = np.arange(1, self.cfg.bins) / self.cfg.bins
        cuts = np.unique(np.quantile(ref, q, method="inverted_cdf"))
        # Preserve rare low-cardinality indicators even if every quantile coincides.
        if len(cuts) < len(q) or cuts[-1] == ref.max():
            vals = pd.unique(ref)
            if len(vals) <= self.cfg.bins:
                cuts = np.sort(vals)[:-1]
            else:
                cuts = cuts[cuts < ref.max()]
        return bucketize(v, cuts, self.cfg.row_batch_size, self.bin_device)
