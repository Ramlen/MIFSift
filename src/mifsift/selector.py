"""Fold-local feature selection for scikit-learn pipelines."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from inspect import signature

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.utils.validation import check_array, check_is_fitted, column_or_1d

from .api import select
from .data import _names
from .input_checks import CheckedInputs, capture
from .quick import quick_select
from .recommend import recommend

# The public check_array keyword was renamed in scikit-learn 1.6.
_FINITE = (
    "ensure_all_finite"
    if "ensure_all_finite" in signature(check_array).parameters
    else "force_all_finite"
)


def _input(X):
    if not isinstance(X, pd.DataFrame):
        return check_array(X, dtype=None, **{_FINITE: False})
    # Avoid a dense copy of mixed pandas data. Preserve nullable and category dtypes.
    if not X.columns.is_unique:
        raise ValueError("X must have unique column names")
    if any(pd.api.types.is_complex_dtype(t) for t in X.dtypes):
        raise ValueError("Complex data not supported")
    return X


class MIFSiftSelector(SelectorMixin, CheckedInputs, BaseEstimator):
    """Select original columns within each training fold of an sklearn Pipeline.

    mode="select" uses method="mi" when method is None. A method sequence
    uses the combined rank of supported features. mode="recommend" and
    mode="quick" retain the recommendation's features_to_add. Quick has its
    own methods and configuration, so method and config must both be None.

    top_k caps new features. Explicit conditional inputs are also returned
    when keep_conditional=True. All output columns retain their input order.
    Use original labels for pandas and zero-based positions for arrays.
    options supplies additional backend settings, for example {"cv": 2}.
    Pass row-aligned groups and baseline to fit, not the constructor.

    After fitting, selected_features_ contains only the new features in rank
    order. report_ holds the full screening table. recommendation_ holds the
    corresponding Recommendation in quick/recommend modes and None otherwise.
    """

    def __init__(
        self,
        method=None,
        *,
        top_k=5,
        mode="select",
        features=None,
        conditional=None,
        keep_conditional=True,
        categorical=None,
        positive_label=None,
        device="auto",
        random_state=42,
        config=None,
        options=None,
    ):
        self.method = method
        self.top_k = top_k
        self.mode = mode
        self.features = features
        self.conditional = conditional
        self.keep_conditional = keep_conditional
        self.categorical = categorical
        self.positive_label = positive_label
        self.device = device
        self.random_state = random_state
        self.config = config
        self.options = options

    def _options(self):
        if self.mode not in ("select", "quick", "recommend"):
            raise ValueError("mode must be 'select', 'quick' or 'recommend'")
        if self.mode == "quick" and (self.method is not None or self.config is not None):
            raise ValueError("mode='quick' requires method=None and config=None")
        if not isinstance(self.keep_conditional, (bool, np.bool_)):
            raise ValueError("keep_conditional must be boolean")
        if self.options is not None and not isinstance(self.options, Mapping):
            raise ValueError("options must be a mapping or None")
        opts = dict(self.options or {})
        reserved = set(self.get_params(deep=False)) | {
            "data",
            "target",
            "groups",
            "baseline",
            "columns",
            "selected_only",
            "return_report",
            "discovery",
            "context",
        }
        conflicts = reserved.intersection(opts)
        if conflicts:
            raise ValueError(f"Reserved parameters in options: {sorted(conflicts)}")
        return opts

    def fit(self, X, y, *, groups=None, baseline=None):
        """Learn a mask from X and y only. Optional row metadata must match this fold."""
        for attr in (
            "support_",
            "n_features_in_",
            "feature_names_in_",
            "selected_features_",
            "report_",
            "recommendation_",
            "required_features_",
            "_input_profile_",
            "_columns_",
        ):
            vars(self).pop(attr, None)
        opts = self._options()
        X = _input(X)
        if X.shape[0] < 2:
            raise ValueError(
                f"Classification requires at least two rows, got {X.shape[0]} sample(s)"
            )
        if y is None:
            raise ValueError(
                "This MIFSiftSelector estimator requires y to be passed, but the target y is None"
            )
        if isinstance(y, pd.DataFrame) and y.shape[1] == 1:
            y = y.iloc[:, 0]
        frame = isinstance(X, pd.DataFrame)
        if not frame or not isinstance(y, pd.Series):
            y = column_or_1d(y, warn=True)
        if not frame:
            # Array rows have no index, even when CV passes sliced pandas metadata.
            if isinstance(groups, pd.Series):
                groups = groups.to_numpy()
            if isinstance(baseline, pd.Series):
                baseline = baseline.to_numpy()
        given = _names(self.conditional)
        opts.update(
            features=self.features,
            conditional=given,
            categorical=self.categorical,
            positive_label=self.positive_label,
            device=self.device,
            random_state=self.random_state,
            top_k=self.top_k,
            groups=groups,
            baseline=baseline,
        )
        try:
            report, recommendation, chosen = self._choose(X, y, opts)
        except TypeError as exc:
            if "unhashable type" not in str(exc):
                raise
            raise TypeError(
                "Each feature argument must be a string, number or other hashable scalar"
            ) from exc

        columns = X.columns if frame else pd.RangeIndex(X.shape[1])
        retained = chosen + given if self.keep_conditional else chosen
        self.support_ = columns.isin(retained)
        self.n_features_in_ = X.shape[1]
        self._columns_ = columns.copy(deep=True) if frame else None
        if frame and all(isinstance(c, str) for c in columns):
            self.feature_names_in_ = columns.to_numpy(dtype=object, copy=True)
        self.selected_features_ = chosen
        self.required_features_ = columns[self.support_].tolist()
        self._input_profile_ = capture(
            X if frame else pd.DataFrame(X, copy=False),
            self.required_features_,
            None if recommendation is None else recommendation._screen,
            categorical=_names(self.categorical),
        )
        self.report_ = report
        self.recommendation_ = recommendation
        return self

    def _choose(self, X, y, opts):
        if self.mode == "select":
            method = "mi" if self.method is None else self.method
            report = select(X, y, method=method, config=self.config, **opts)
            accepted = report.loc[report.selected]
            if "combined_rank" in accepted:
                accepted = accepted.sort_values("combined_rank", kind="stable")
            chosen = accepted.feature.drop_duplicates().tolist()[: self.top_k]
            return report, None, chosen
        if self.mode == "quick":
            recommendation = quick_select(X, y, return_report=True, **opts)
        else:
            recommendation = recommend(X, y, method=self.method, config=self.config, **opts)
        return recommendation.report, recommendation, recommendation.features_to_add

    def _get_support_mask(self):
        check_is_fitted(self, "support_")
        return self.support_.copy()

    def _checked_table(self, X):
        X = _input(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but MIFSiftSelector is expecting "
                f"{self.n_features_in_} features as input."
            )
        frame = isinstance(X, pd.DataFrame)
        if frame != (self._columns_ is not None):
            raise ValueError("Use the same input type (DataFrame or array) as in fit")
        if frame and not self._columns_.equals(X.columns):
            raise ValueError("The feature names and their order must match those passed during fit")
        return X

    def _validation_frame(self, X):
        x = self._checked_table(X)
        return x if isinstance(x, pd.DataFrame) else pd.DataFrame(x, copy=False)

    def transform(self, X):
        """Apply the fitted mask without evaluating or refitting any selector."""
        mask = self.get_support()
        X = self._checked_table(X)
        if not mask.any():
            warnings.warn(
                "No features were selected. Returning zero columns.", UserWarning, stacklevel=2
            )
        return X.iloc[:, mask] if isinstance(X, pd.DataFrame) else X[:, mask]

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.required = True
        tags.input_tags.allow_nan = True
        return tags

    def _more_tags(self):
        # scikit-learn 1.4 and 1.5 use this protocol instead of __sklearn_tags__.
        return {"requires_y": True, "allow_nan": True}
