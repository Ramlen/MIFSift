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
