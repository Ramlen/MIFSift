"""Audit provenance and recompute paired summaries from the checked-in records."""

import json
from pathlib import Path
from statistics import mean, median

import numpy as np
import pytest

ROOT = Path(__file__).parents[1] / "benchmarks"


def records(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def test_replayed_splits_and_averages():
    old = records("auto_0106")["trials"][:5]
    new = records("regression_0107")
    exposure = records("exposure_0107")
    assert exposure["source_sha256"] == new["source_sha256"]["0.10.7"]
    assert exposure["first_pass_source_sha256"] != exposure["source_sha256"]
    assert len(new["trials"]) == len(old)
    for a, b in zip(old, new["trials"]):
        assert all(
            a[k] == b[k] for k in ("csv_sha256", "train", "test", "dataset", "seed", "positives")
        )
        for comparison in b["methods"].values():
            assert set(comparison) == {"0.10.6", "0.10.7"}
            ref, cur = comparison.values()
            assert len(ref) == len(cur) == 2
            assert all(
                row["features"] == ref[0]["features"] and row["ap"] == pytest.approx(ref[0]["ap"])
                for row in ref + cur
            )
    for method, summary in new["summary"].items():
        assert summary["ties"] == 5
        for version in ("0.10.6", "0.10.7"):
            rows = [r["methods"][method][version] for r in new["trials"]]
            assert summary[version]["ap"] == pytest.approx(mean(g[0]["ap"] for g in rows))
            for key in ("seconds", "peak_mib"):
                expected = median(mean(s[key] for s in g) for g in rows)
                assert summary[version][key] == pytest.approx(expected)


def test_recorded_controls():
    r = records("validation_0107")
    count = records("exposure_0107")["simulations"]
    for key in ("null", "xor", "weak", "wrong", "sparse", "nonlinear"):
        case = r["certificate"][key]
        assert case["coverage"]["n"] == count
        assert case["coverage"]["low"] <= case["coverage"]["rate"] <= case["coverage"]["high"]
    assert r["certificate"]["xor"]["detected"]["count"] == count
    assert r["certificate"]["wrong"]["detected"]["count"] == 0
    assert r["sphere"]["signal"]["models"]["pair"]["ap"] == pytest.approx(1)
    assert r["bike"]["frozen"]["fpr"] > r["bike"]["block"]["limit"]
    assert r["bike"]["drop_to_hour"]["brier_lower"] is None
    for group in ("personal", "other"):
        assert r["transfer"][group]["defined"] <= r["transfer"]["queries"]
    for key in ("digits", "bike"):
        first = next(iter(r[key]["models"].values()))
        for model in r[key]["models"].values():
            np.testing.assert_allclose(model["delta"], model["ap"] - first["ap"])
    for method in ("mi", "pearson"):
        assert r["prior"]["direct"][method] == pytest.approx(r["prior"]["corrected"][method])
