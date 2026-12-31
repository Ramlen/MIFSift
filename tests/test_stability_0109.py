"""Candidate switches use tuning data only and remain auditable."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mifsift.auto_families import _stability_choice, _support, compete
from mifsift.auto_search import Tournament


def test_stability_replays_are_paired_and_use_the_measured_source():
    root = Path(__file__).parents[1] / "benchmarks"
    record = json.loads((root / "stability_0109.json").read_text())
    paired = json.loads((root / "regression_0109.json").read_text())
    assert record["source_sha256"] == paired["source_sha256"]
    assert len(set(record["seeds"])) == 12
    for version in paired["source_sha256"]:
        results = record["runs"][version]
        assert set(results) == {"digits", "raw", "joint", "noise"}
        for rows in results.values():
            assert [r["seed"] for r in rows] == record["seeds"]
            for row in rows:
                assert 0 <= row["ap"] <= 1
                assert row["width"] == len(row["features"])
                assert row["guard"] in (None, "dominated", "fragile_expansion")


def test_support_counts_each_class_in_each_ordered_block():
    p = SimpleNamespace(
        y=np.array([9, 0, 1, 0, 1, 0, 1, 0, 1]),
        start=1,
        keys=[0, 1],
        groups=[np.arange(4), np.arange(4, 8)],
        eval_weight=None,
    )
    assert _support(p) == 2
    p.eval_weight = np.array([3, 1, 1, 1, 1, 1, 1, 1], float)
    assert _support(p) == pytest.approx(16 / 10)
    p.eval_weight *= 1000
    assert _support(p) == pytest.approx(16 / 10)
    p.y[1:5] = 0
    assert _support(p) == 0


def test_strict_dominance_and_tied_periods():
    live = dict(score=0.6, tune_ap=0.61, block_ap=(0.7, 0.6, 0.5))
    cheaper = dict(score=0.59, tune_ap=0.6, block_ap=(0.68, 0.56, 0.47))
    margins = np.array([-0.02, -0.04, -0.01])
    assert _stability_choice(live, cheaper, margins, False) == "dominated"
    for results in ([0, -0.02, -0.01], [np.nan, -0.02, -0.01], [-0.02], []):
        assert _stability_choice(live, cheaper, np.array(results), False) is None
    for changes in (dict(block_ap=(0.7, 0.56, 0.47)), dict(score=0.6), dict(tune_ap=0.61)):
        assert _stability_choice(live, {**cheaper, **changes}, margins, False) is None
    better = dict(score=0.62, tune_ap=0.63, block_ap=(0.72, 0.62, 0.51))
    assert _stability_choice(live, better, -margins, True) is None
    for out in ([0.02, 0, 0.01], [0.02, -0.03, 0.01]):
        assert _stability_choice(live, better, np.array(out), True) == "fragile_expansion"
        assert _stability_choice(live, better, np.array(out), False) is None


@pytest.mark.parametrize(
    "effort,mode", [("heavy", "auto"), ("heavy", "report"), ("medium", "auto")]
)
def test_family_guard_and_cached_deletions(monkeypatch, effort, mode):
    y = np.arange(102) % 2
    s = Tournament({c: pd.Series(y) for c in "abc"}, y, 90, 102, 2**24)
    p = s.probe
    exact = {("b", "c"): 0.80, ("b",): 0.79}
    computed = []

    def ev(names, *, include_blocks=False):
        ap = exact.get(tuple(names), 0.5)
        return (ap, ap, np.full(3, ap)) if include_blocks else (ap, ap)

    def vals(y, key, time, weights):
        computed.append(key)
        mod = 0.008 if key == ("b", "c") else 0
        return np.full(8, exact.get(key, 0.5)) + np.linspace(-mod, mod, 8)

    monkeypatch.setattr(p, "evaluate", ev)
    monkeypatch.setattr(p, "predict", tuple)
    monkeypatch.setattr("mifsift.auto_families._delete_scores", vals)
    monkeypatch.setattr("mifsift.auto_families._wins", lambda *a: (3, 7))
    chosen, report = compete(
        s,
        ["b", "c"],
        dict.fromkeys("abc", "input"),
        {},
        {"b": ("embeddings", 0, 5), "c": ("temporal", 1, 10)},
        set(),
        effort,
        mode,
        2**24,
    )
    assert len(set(computed)) == len(computed) == 3
    assert report.winner.sum() == report.selected.sum() == 1
    assert report.loc[report.selected, "features"].item() == tuple(chosen)
    assert report.loc[report.candidate == "incumbent", "worst_delete_gain"].item() == pytest.approx(
        0.292
    )
    if effort == "heavy":
        assert report.attrs["guard"] == "dominated"
        assert report.attrs["min_class_support"] == 2
        assert report.loc[report.winner, "reason"].item() == "stable_incumbent"
        assert chosen == ["b", "c"]
    else:
        assert "guard" not in report.attrs
        assert chosen == ["b"]
