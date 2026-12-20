"""Normalize user-defined validation criteria without changing model training."""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from functools import partial
from numbers import Real

import numpy as np

RANKING = ("roc_auc", "ap", "pr_auc", "precision_at_k", "recall_at_fpr")


class Objective:
    """One optimization direction and a stable report key per evaluation stage."""

    def __init__(self, metric: str | Callable, greater_is_better=True, *, parameter="metric"):
        if not isinstance(greater_is_better, (bool, np.bool_)):
            raise ValueError("greater_is_better must be boolean")
        self.parameter = parameter
        self.metadata = {}
        self.fn = None
        if callable(metric):
            self.key = "custom"
            self.fn = metric
            self.greater_is_better = bool(greater_is_better)
            func = metric.func if isinstance(metric, partial) else metric
            self.metadata = dict(
                metric_name=str(getattr(func, "__name__", type(func).__name__)),
                greater_is_better=self.greater_is_better,
            )
        else:
            if not isinstance(metric, str) or metric not in ("logloss", *RANKING):
                raise ValueError(f"Invalid {parameter}. Use a built-in metric or a callable")
            self.key = metric
            self.greater_is_better = metric != "logloss"

    def delta(self, before, after):
        """Keep gain positive for improvement, including cost functions."""
        return after - before if self.greater_is_better else before - after

    def score(self, d, rows, prob):
        """Evaluate a Python callback with the same row selection as its predictions."""
        scores = prob[:, 1] if d.k == 2 else prob
        # A callback must not change cached predictions, labels or metadata.
        # Advanced indexing already copies the selected labels and auxiliary data.
        scores = scores.view()
        scores.setflags(write=False)
        y = d.y[rows]
        kwargs = {name: values[rows] for name, values in d.metric_data.items()}
        label = f"{self.parameter} '{self.metadata['metric_name']}'"
        try:
            result = self.fn(y, scores, **kwargs)
        except Exception as exc:
            raise ValueError(
                f"Error calling {label}(y_true, y_score, **metric_data) on {len(y)} rows: {exc}"
            ) from exc
        if isinstance(result, np.ndarray) and result.ndim == 0:
            result = result.item()
        if not isinstance(result, (Real, Decimal)) or isinstance(result, (bool, np.bool_)):
            raise ValueError(f"{label} must return one finite real number")
        try:
            value = float(result)
        except (OverflowError, ValueError) as exc:
            raise ValueError(f"{label} must return one finite real number") from exc
        if not np.isfinite(value):
            raise ValueError(f"{label} must return one finite real number, got {value}")
        return value
