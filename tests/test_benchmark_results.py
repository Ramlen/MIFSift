"""Check the public benchmark snapshot offline, without downloading data."""

import json
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parents[1] / "benchmarks"


def test_public_benchmark_snapshot():
    rows = json.loads((FOLDER / "results_060.json").read_text())
    matrix = {(r["dataset"], r["fold"], r["method"]): r for r in rows}
    assert len(rows) == len(matrix) == 192
    methods = {r["method"] for r in rows}
    assert len(methods) == 16
    for ds in ["bank", "creditcard", "electricity", "ozone"]:
        end = None
        for fold in [1, 2, 3]:
            block = [matrix[ds, fold, m] for m in methods]
            ((train, test, positives),) = {
                (r["train_n"], r["test_n"], r["positives"]) for r in block
            }
            assert end is None or end == train
            end = train + test
            assert matrix[ds, fold, "prior"]["ap"] == pytest.approx(positives / test)
            for r in block:
                assert len(set(r["features"])) == len(r["features"]) == r["k"]
                assert r["k"] <= 5 or r["method"] == "all"
                assert all(0 <= r[k] <= 1 for k in ("ap", "auc"))
                assert r["seconds"] >= 0
                if r["method"] in ("anova", "sklearn_mi", "extra_trees"):
                    assert r["library_seconds"] > 0
                if r["method"] == "tournament":
                    assert r["winner"] in (
                        "anova",
                        "mi",
                        "mrmr",
                        "jmi",
                        "sklearn_mi",
                        "extra_trees",
                    )
                if r.get("fallback"):
                    assert r["proposed"] == r["features"] and r["k"] > 0
                    assert r["version"] == "0.6.0"
    history = json.loads((FOLDER / "public_results.json").read_text())
    assert len(history) == 60
    for ref in history:
        name = ref["method"]
        if name in ("quick", "recommend", "mrmr"):
            name += "_050"
        current = matrix[ref["dataset"], ref["fold"], name]
        for field in ("train_n", "test_n", "positives", "k", "features"):
            assert current[field] == ref[field]
        for field in ("ap", "auc"):
            assert current[field] == pytest.approx(ref[field], rel=0, abs=1e-12)


def test_tournament_comparisons():
    from statistics import median

    rows = json.loads((FOLDER / "results_070.json").read_text())
    indexed = {(r["dataset"], r["fold"], r["method"]): r for r in rows}
    assert len(indexed) == len(rows) == 120
    history = {
        (r["dataset"], r["fold"], r["method"]): r
        for r in json.loads((FOLDER / "results_060.json").read_text())
    }
    for (ds, fold, method), row in indexed.items():
        assert row["seconds"] == median(row["runtimes"])
        assert len(row["runtimes"]) == 2 and min(row["runtimes"]) >= 0
        assert row["k"] == len(set(row["features"]))
        if method == "quick_070":
            assert row["n_subsets"] <= 6 and row["k"] <= 5
        elif method == "elimination_070":
            assert row["n_eliminated"] <= 4 and row["k"] <= 5
            if row["windows"] == 1:
                assert row["n_eliminated"] == 0
        else:
            ref = history[ds, fold, method.split("_0")[0]]
            for field in ("train_n", "test_n", "positives", "features", "ap", "auc"):
                assert row[field] == ref[field]
        pri = indexed[ds, fold, "prior"]
        assert (pri["train_n"], pri["test_n"], pri["positives"]) == (
            row["train_n"],
            row["test_n"],
            row["positives"],
        )


def test_conditional_and_neural_comparisons():
    cond = json.loads((FOLDER / "conditional_results_070.json").read_text())
    matrix = {(r["dataset"], r["fold"], r["scenario"], r["method"]): r for r in cond}
    assert len(cond) == len(matrix) == 96
    for (ds, fold, scenario, _), row in matrix.items():
        base = matrix[ds, fold, scenario, "base"]
        assert row["delta_ap"] == pytest.approx(row["ap"] - base["ap"])
        assert row["anchor"] not in row["features"] and row["k"] <= 3
        assert row["selection_n"] + row["frozen_fit_n"] == row["history_n"]
        if row.get("decision") in {"rejected", "empty"}:
            assert row["k"] == 0 and row["delta_ap"] == 0
    neural = json.loads((FOLDER / "neural_credit_results_070.json").read_text())["rows"]
    assert len({(r["seed"], r["method"], r["fold"]) for r in neural}) == len(neural) == 90
    for row in neural:
        assert row["inner_train_n"] + row["inner_validation_n"] == row["train_n"]
        assert row["k"] == len(row["features"]) <= 5
        if row["project_gates"]:
            assert row["outside"] == 0


def test_matched_budgets_are_historical_and_identical():
    main = {
        (r["dataset"], r["fold"], r["method"]): r
        for r in json.loads((FOLDER / "results_070.json").read_text())
    }
    rows = json.loads((FOLDER / "matched_results_070.json").read_text())
    methods = ("anova", "sklearn_mi", "extra_trees", "quick_060", "quick_070")
    keys = {(r["dataset"], r["fold"], r["method"]) for r in rows}
    assert keys == {key for key in main if key[2] in methods}
    assert len(keys) == len(rows) == 60
    for row in rows:
        ds, fold, method = row["dataset"], row["fold"], row["method"]
        old = main[ds, fold, "quick_060"]
        assert row["limit"] == old["k"] == row["k"] == len(set(row["features"]))
        if method != "quick_070":
            assert row["features"] == main[ds, fold, method]["features"][: old["k"]]
        if method == "quick_060":
            assert (row["ap"], row["auc"]) == (old["ap"], old["auc"])
        assert 0 <= row["ap"] <= 1 and 0 <= row["auc"] <= 1
