"""Numerical stability and train-only preprocessing of lightweight model probes."""

import numpy as np
import pandas as pd
import pytest

from mifsift import Config, select
from mifsift.models import _numeric_input, _varies


@pytest.mark.parametrize("method", ["tree", "boost"])
def test_split_survives_float32_offset_and_tiny_scale(method):
    y = np.tile([0, 1], 300)
    frame = pd.DataFrame({"raw": y, "offset": 1e12 + y, "small": 1e-10 * y})
    report = select(frame, y, method=method, device="cpu", config=Config(iterations=5))
    assert report.score.min() > 0.1
    np.testing.assert_allclose(report.score, report.score.iloc[0], atol=1e-12)


def test_numeric_design_depends_only_on_training_rows():
    tr = np.arange(3)
    x = np.array([1e12, 1e12 + 1, 1e12 + 2, 1e12 + 3, 1e12 + 4])
    expected = _numeric_input(x, tr, True)
    x[3:] = [np.nan, 1e200]
    actual = _numeric_input(x, tr, True)
    assert np.isfinite(actual).all() and actual.shape == (5, 1)
    np.testing.assert_array_equal(actual[:3], expected[:3])
    assert actual[3, 0] == actual[1, 0]
    x[:3] = np.nan
    missing = _numeric_input(x, tr, True)
    np.testing.assert_array_equal(missing[:3], [[0, 1]] * 3)
    assert missing[-1, 1] == 0


@pytest.mark.parametrize("margin", [45.0, -800.0])
def test_saturated_logit_does_not_hide_occupied_newton_bins(margin):
    y = np.tile([0, 1], 300)
    report = select(y[:, None], y, baseline=np.full(len(y), margin), method="ap", device="cpu")
    assert report.iloc[0].score == pytest.approx(0.5)


class Float32Classifier:
    classes_ = np.array([1, 0])

    def predict(self, frame):
        return frame["p"].to_numpy() > 0.5

    def predict_proba(self, frame):
        p = frame["p"].to_numpy(dtype=np.float32)
        return np.column_stack((p, 1 - p))


def test_external_probabilities_match_frozen_scores_at_endpoints():
    y = np.tile([0, 1, 1, 0], 150)
    frame = pd.DataFrame({"p": np.tile([0.0, 1.0], 300), "x": y})
    kwargs = dict(conditional=["p"], method=["tree", "newton"], device="cpu")
    fitted = select(frame, y, baseline=Float32Classifier(), **kwargs)
    frozen = select(frame, y, baseline="p", baseline_kind="probability", **kwargs)
    np.testing.assert_allclose(fitted.score, frozen.score)
    frame.loc[0, "p"] = 1.1
    with pytest.raises(ValueError, match="probabilities"):
        select(frame, y, baseline=Float32Classifier(), **kwargs)


@pytest.mark.parametrize("value", [np.nan, 1.0])
def test_varies_handles_late_changes_and_unseen_rows(value):
    frame = pd.DataFrame({"v": np.full(120, value)})
    frame.loc[104, "v"] = 2.0
    assert not _varies(frame, np.arange(104))
    assert _varies(frame, np.arange(105))
