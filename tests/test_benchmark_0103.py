"""Check that the reported comparisons use matched inputs, seeds and model settings."""

import json
from pathlib import Path
from statistics import mean

import pytest

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))


def test_paired_automatic_comparison():
    old, paired = load("auto_0102"), load("auto_0103")
    assert old["model"] == paired["model"]
    reference = {(x["dataset"], x["seed"]): x for x in old["trials"]}
    assert len(reference) == len(paired["trials"]) == 17
    for case in paired["trials"]:
        original = reference[case["dataset"], case["seed"]]
        for field in ("train", "test", "positives"):
            assert original[field] == case[field]
        assert set(case["methods"]) == {"light", "medium", "heavy"}
        for effort, versions in case["methods"].items():
            baseline = original["methods"][effort]
            for results in versions.values():
                assert len(results) == paired["repeats"] == 2
                for run in results:
                    assert 0 <= run["ap"] <= 1 and min(run["seconds"], run["peak_mib"]) > 0
                    assert run["features"] == results[0]["features"]
            for row in versions["0.10.2"]:
                assert row["ap"] == pytest.approx(baseline["ap"], abs=1e-12)
                assert row["features"] == baseline["features"]
            for row in versions["0.10.3"]:
                assert len(row["features"]) + row["dropped"] == len(baseline["features"])
                assert set(row["features"]) <= set(baseline["features"])
    for effort, scores in paired["summary"].items():
        for version in ("0.10.2", "0.10.3"):
            values = [
                r["ap"] for case in paired["trials"] for r in case["methods"][effort][version]
            ]
            assert scores[version]["ap"] == pytest.approx(mean(values))


def test_synthetic_runs_separate_unseen_seeds():
    earlier, fresh = load("redundancy_0103"), load("redundancy_0103_independent")
    assert set(earlier["seeds"]).isdisjoint(fresh["seeds"])
    for data in (earlier, fresh):
        assert len(data["trials"]) == 27
        assert data["model"] == load("auto_0103")["model"]
        for row in data["trials"]:
            old, new = (row["results"][version] for version in ("0.10.2", "0.10.3"))
            assert old["positives"] == new["positives"]
            assert set(new["selected"]).isdisjoint(new["dropped"])
            assert set(new["selected"] + new["dropped"]) == set(old["selected"])
            if row["case"] == "crossing":
                assert len(new["selected"]) > len(row["results"]["0.10.2+pearson"]["selected"])
