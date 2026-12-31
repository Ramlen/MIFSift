"""Cross-check published numbers against the recorded CPU runs and audits."""

import json
from pathlib import Path
from statistics import mean

import pytest

ROOT = Path(__file__).parents[1] / "benchmarks"


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def test_complete_regression_pairs():
    before = read("regression_0107")
    after = read("regression_0108")
    assert before["source_sha256"]["0.10.7"] == after["source_sha256"]["0.10.7"]
    assert after["source_sha256"]["0.10.8"] == read("holdout_0108")["source_sha256"]
    assert len(before["trials"]) == len(after["trials"]) == 5
    deltas = []
    for old, new in zip(before["trials"], after["trials"], strict=True):
        assert all(
            old[k] == new[k] for k in ("csv_sha256", "dataset", "train", "test", "positives")
        )
        assert set(new["methods"]) == {"light", "medium", "heavy"}
        for effort, v in new["methods"].items():
            assert set(v) == {"0.10.7", "0.10.8"}
            for rows in v.values():
                assert len(rows) == 2 and rows[0]["features"] == rows[1]["features"]
                assert rows[0]["ap"] == pytest.approx(rows[1]["ap"])
                assert all(row["seconds"] > 0 and row["peak_mib"] > 0 for row in rows)
            a, b = v["0.10.7"][0], v["0.10.8"][0]
            assert a["ap"] == pytest.approx(old["methods"][effort]["0.10.7"][0]["ap"])
            deltas.append(b["ap"] - a["ap"])
    assert mean(deltas) == pytest.approx(after["paired_changes"]["ap"]["mean"])


def test_all_audits_use_the_frozen_threshold():
    rows = read("fpr_0108")
    for case in ("bike", "electricity", "creditcard"):
        item = rows[case]
        assert item["guarded"]["violation_bound"] <= 1 - rows["confidence"]
        assert len(item["blocks"]) == 4
        for row in item["blocks"]:
            assert row["threshold"] == item["guarded"]["threshold"]
            assert row["over_limit"] == (row["fp"] / row["negatives"] > row["limit"])
            assert row["alarm"] is None
        for col in ("rows", "fp", "tp", "reference_fp", "reference_tp", "negatives", "positives"):
            assert sum(b[col] for b in item["blocks"]) == item["future"][col]
    series = rows["simulation"]["population"]
    assert series[0]["exact_risk"][1] <= 1 - rows["confidence"] < series[0]["exact_risk"][0]
    assert series[3]["exact_risk"][1] > 0.9


def test_holdout_provenance_and_controls():
    r = read("holdout_0108")
    assert r["cases"] == list(r["results"])
    for family in r["results"].values():
        assert [row["seed"] for row in family] == r["seeds"]
        assert all(0 <= row[m]["ap"] <= 1 for row in family for m in ("auto", "off"))
    items = read("families_0108")["trials"]
    assert len(items) == 8
    for row in items:
        a, b = row["runs"]["0.10.7"], row["runs"]["0.10.8"]
        assert not b["assisted"]
        assert row["change"]["delta"] == pytest.approx(b["ap"] - a["ap"])
        if a["assisted"]:
            assert a["peak_mib"] is a["seconds"] is None
    r = read("certificate_0108")
    for result in r["cases"].values():
        for family in ("log", "hoeffding"):
            for name in ("detected", "coverage", "simultaneous_coverage"):
                experiment = result[family][name]
                assert experiment["n"] == r["repeats"]
                assert experiment["ci95"][0] <= experiment["rate"] <= experiment["ci95"][1]
