"""Regression checks for exact prediction reuse and whole-block AP deletion."""

import numpy as np
import pandas as pd
import pytest

from mifsift.auto_search import _delete_scores, _metric, _paired_error, _periods, _Probe


def reference(y, predictions, time, weights=None):
    """Literal omission and full reranking, as in 0.10.8."""
    scores = []
    for group in _periods(len(y), time, 8):
        keep = np.ones(len(y), dtype=bool)
        keep[group] = False
        if keep.any():
            scores.append(
                _metric(y[keep], predictions[keep], None if weights is None else weights[keep])
            )
    return np.asarray(scores)


@pytest.mark.parametrize("classes,weighted", [(2, False), (2, True), (4, False)])
def test_whole_block_ap_matches_literal_refits(classes, weighted):
    rng = np.random.default_rng(42)
    for n in (12, 121, 1024):
        labels = rng.integers(classes, size=n)
        time = np.cumsum(rng.integers(3, size=n))
        weights = rng.uniform(0.1, 3, n) if weighted else None
        pred = rng.integers(1, 4, size=(n, classes))
        pred = pred / pred.sum(axis=1, keepdims=True)
        for stamps in (None, time, np.zeros_like(time)):
            left = reference(labels, pred, stamps, weights)
            right = reference(labels, pred[::-1], stamps, weights)
            actual = _delete_scores(labels, pred, stamps, weights)
            np.testing.assert_array_equal(actual, left)
            se = _paired_error(labels, pred, pred[::-1], stamps, weights)
            expected = np.std(left - right) * np.sqrt(len(left) - 1) if len(left) > 1 else np.nan
            np.testing.assert_equal(se, expected)


def test_tie_group_and_only_positive_can_vanish_together():
    y = np.array([1, 0, 0, 0, 0, 0])
    time = np.array([0, 0, 1, 2, 2, 2])
    p = np.array([1, 1, 0.75, 0.5, 0.5, 0.1])
    pred = np.column_stack((1 - p, p))
    np.testing.assert_equal(_delete_scores(y, pred, time), [np.nan, 0.5, 0.5])
    assert np.isnan(_paired_error(y, pred, pred, time))


def make_probe(classes=2, budget=64 << 20):
    rng = np.random.default_rng(42)
    data = pd.DataFrame(rng.normal(size=(500, 9))).add_prefix("f")
    y = rng.integers(classes, size=len(data))
    return _Probe(data, y, 300, 500, budget)


@pytest.mark.parametrize("classes", [2, 3])
def test_revisit_after_several_challengers_without_refit(classes):
    probe = make_probe(classes)
    first = probe.predict(["f0", "f1"])
    for i in range(9):
        probe.evaluate([f"f{i}"])
    assert probe.fits == 10
    np.testing.assert_array_equal(probe.predict(["f0", "f1"]), first)
    assert probe.fits == 10
    probe.predict(["f1", "f0"])
    assert probe.fits == 11
    probe.predict(["f0", "f1"], residual=np.arange(500))
    assert probe.fits == 12
    np.testing.assert_array_equal(probe.predict(["f0", "f1"]), first)
    assert probe.fits == 12
    assert probe.recent_bytes == sum(p.nbytes for p in probe.recent.values())


def test_compression_only_when_lossless_and_bounded():
    probe = make_probe(budget=1 << 18)
    probe.incumbent = ("f0",)
    p = np.full((200, 2), 0.5)
    probe._remember(probe.incumbent, p)
    saved = probe.recent[probe.incumbent]
    assert saved.ndim == 1 and not np.shares_memory(saved, p)
    changed = p.copy()
    changed[7, 0] = np.nextafter(0.5, 1.0)
    probe._remember(("f1",), changed)
    np.testing.assert_array_equal(probe.predict(["f1"]), changed)
    assert probe.recent[("f1",)].ndim == 2
    for i in range(2, 80):
        probe._remember((str(i),), p)
        assert probe.recent_bytes == sum(a.nbytes for a in probe.recent.values())
        assert probe.recent_bytes <= probe.prediction_bytes == (1 << 18) // 32
    assert probe.incumbent in probe.recent
    tiny = make_probe(budget=128)
    tiny._remember(("f0",), p)
    assert not tiny.recent

    room = make_probe()
    for i in range(100):
        room._remember((str(i),), p)
    assert len(room.recent) == 64
