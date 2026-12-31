"""Validate the crossed selection/calibration design and frozen audit prices."""

import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[1] / "benchmarks"


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    import decisions_01010

    return decisions_01010


@pytest.mark.parametrize("selection", ("ap", "recall", "cost"))
def test_calibration_and_audit_are_disjoint(bench, monkeypatch, selection):
    y = np.array([0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1])
    frame = pd.DataFrame(
        dict(s=[0, 1, 0, 0, 0.9, 0.8, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1, 0.97, 0.8, 0.75, 0.2])
    )
    loss = np.ones(len(y))
    loss[[4, 13, 15]] = [100, 20, 5]
    limits = dict(max_fpr=1 / 6, min_recall=0.05)
    prices = dict(fp_cost=4, review_cost=1)

    def select(data, target, *, effort, policy=None):
        assert effort == "light" and data.index.equals(frame.index[:4])
        np.testing.assert_array_equal(target, y[:4])
        if selection == "ap":
            assert policy is None and bench.LOSS not in data
        else:
            assert policy.objective == selection and policy.fn_cost == bench.LOSS
            np.testing.assert_array_equal(data[bench.LOSS], loss[:4])
        return SimpleNamespace(
            transform=lambda x: x, audit_=pd.DataFrame(dict(decision=["confirmed"]))
        )

    def predict(train, future, labels, model):
        assert train.equals(frame.iloc[:4]) and future.equals(frame.iloc[4:])
        np.testing.assert_array_equal(labels, y[:4])
        return future.s.to_numpy()

    monkeypatch.setattr(bench.ms, "auto_select", select)
    monkeypatch.setattr(bench, "predict", predict)
    recall, cost = bench.trial(frame, y, loss, 4, 12, selection, {}, limits, prices)
    assert (recall["threshold"], cost["threshold"]) == (0.7, 0.9)
    assert (recall["total_cost"], cost["total_cost"]) == (16, 30)
    assert recall["monetary_recall"] == 0.8 and cost["monetary_recall"] == 0
    assert recall["over_fpr"] and cost["below_recall"]


def test_synthetic_competing_loss_segments(bench):
    x, y, loss = bench.synthetic(n=12000, seed=911)
    assert bench.LOSS not in x and 0 < y.mean() < 0.05
    premium = x.premium.to_numpy() == 1
    assert 0 < y[premium].sum() < y[~premium].sum()
    assert y[premium] @ loss[premium] > y[~premium] @ loss[~premium]


def test_crossed_replay_and_accounting():
    results = json.loads((ROOT / "decisions_01010.json").read_text())
    reference = json.loads((ROOT / "regression_01010.json").read_text())
    assert results["source_sha256"] == reference["source_sha256"]["0.10.10"]
    assert set(results["scenarios"]) == {"creditcard", "handbook", "electricity", "segments"}
    for name, info in results["scenarios"].items():
        if name != "segments":
            case = next(t for t in reference["trials"] if t["dataset"] == name)
            assert info["csv_sha256"] == case["csv_sha256"]
            assert info["train"]["rows"] + info["calibration"]["rows"] == case["train"]
            assert info["audit"] == dict(rows=case["test"], positives=case["positives"])
        rows = [r for r in results["rows"] if r["dataset"] == name]
        assert len(rows) == 8 and len({r["cost_if_silent"] for r in rows}) == 1
        assert {(r["selection"], r["cutoff_objective"]) for r in rows} == set(
            product(("ap", "recall", "cost", "unguarded"), ("recall", "cost"))
        )
        for first, second in zip(rows[::2], rows[1::2], strict=True):
            for key in ("selection", "width", "features", "ap", "seconds"):
                assert first[key] == second[key]
        for r in rows:
            assert r["seconds"] > 0 and r["width"] == len(r["features"])
            assert "missed_loss" not in r["features"]
            assert r["rows"] == info["audit"]["rows"]
            assert r["tp"] + r["fn"] == info["audit"]["positives"]
            assert r["calibration_fpr"] <= info["max_fpr"]
            assert r["over_fpr"] == (r["fpr"] > info["max_fpr"])
            assert r["below_recall"] == (r["recall"] < info["min_recall"])
            missed = (1 - r["monetary_recall"]) * r["cost_if_silent"]
            alerts = r["tp"] + r["fp"]
            total = missed + alerts * info["review_cost"] + r["fp"] * info["fp_cost"]
            assert r["mean_cost"] == pytest.approx(total / r["rows"])
            assert r["savings"] == pytest.approx(r["cost_if_silent"] - total)


def test_frozen_tradeoff_experiment():
    import hashlib
    import statistics

    reference = json.loads((ROOT / "tradeoff_01010.json").read_text())
    assert (
        reference["script_sha256"]
        == hashlib.sha256((ROOT / "tradeoff_01010.py").read_bytes()).hexdigest()
    )
    rows = reference["runs"]
    assert len(rows) == reference["design"]["repeats"] == 24
    for arm, metrics in reference["summary"]["means"].items():
        for key, value in metrics.items():
            assert value == pytest.approx(statistics.mean(float(r[arm][key]) for r in rows))
        assert all(set(r[arm]["features"]) <= {"frequent", "expensive"} for r in rows)
    costs = [r["cost"]["mean_cost"] - r["ap"]["mean_cost"] for r in rows]
    assert statistics.mean(costs) == pytest.approx(reference["summary"]["paired_cost_minus_ap"])
    assert sum(value < 0 for value in costs) == reference["summary"]["cheaper"]
