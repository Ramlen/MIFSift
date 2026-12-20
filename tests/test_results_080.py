"""Offline guards for the published comparison data and its historical baselines."""

import json
from pathlib import Path
from statistics import mean, median

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "benchmarks"


def read(name):
    return json.loads((FOLDER / name).read_text(encoding="utf-8"))


def test_comparison_has_matching_external_folds_and_reproduces_070():
    items = read("results_080.json")
    rows = {(r["dataset"], r["fold"], r["method"]): r for r in items}
    temporal = {"bank", "electricity", "ozone", "creditcard"}
    iid = {"wdbc", "spam", "ionosphere", "magic", "htru2", "qsar"}
    old = {"all", "anova", "sklearn_mi", "extra_trees", "quick_070"}
    methods = old | {"ks", "quick_080", "recommend", "tuned"}
    assert len(rows) == len(items) == 42 * len(methods)
    for name in temporal | iid:
        end = None
        for fold in range(1, 4 if name in temporal else 6):
            group = [rows[name, fold, m] for m in methods]
            ((train, test, positives),) = {
                (r["train_n"], r["test_n"], r["positives"]) for r in group
            }
            assert 0 < positives < test and train > 0
            if name in temporal:
                assert end in (None, train)
                end = train + test
            for r in group:
                assert r["version"] == ("0.7.0" if r["method"] in old else "0.8.0")
                assert len(set(r["features"])) == len(r["features"]) == r["k"]
                assert r["method"] == "all" or r["k"] <= 5
                assert len(r["runtimes"]) == 2 and r["seconds"] == median(r["runtimes"]) >= 0
                assert 0 <= r["ap"] <= 1 and 0 <= r["auc"] <= 1
                if "fallback" in r:
                    assert r["fallback"] == (r["decision"] == "provisional")
                    assert 0 < r["screen_n"] < train
    checked = 0
    for row in read("results_070.json"):
        if row["method"] not in old:
            continue
        new = rows[row["dataset"], row["fold"], row["method"]]
        for key in ["train_n", "test_n", "positives", "ap", "auc", "features"]:
            assert new[key] == row[key]
        checked += 1
    assert checked == 60


def test_pair_and_null_controls_are_recoverable_from_raw_trials():
    pairs = read("pairs_results_080.json")
    assert len(pairs["trials"]) == 25
    signal = noise = 0
    for trial in pairs["trials"]:
        pair = trial["methods"]["pair_mi"]
        assert 0 <= pair["p_value"] <= pair["q_value"] <= 1
        assert pair["passes_q"] == (pair["q_value"] <= 0.05)
        if trial["truth"]:
            signal += 1
            for r in trial["methods"].values():
                assert r["recovered"] == (set(r["features"]) == set(trial["truth"]))
        else:
            noise += 1
    assert (signal, noise) == (20, 5)


def test_permutation_means_match_independent_runs():
    result = read("permutation_results_080.json")
    assert len(result["rows"]) == 30 and len(result["summary"]) == 6
    for s in result["summary"]:
        rows = [
            r
            for r in result["rows"]
            if (r["scenario"], r["method"]) == (s["scenario"], s["method"])
        ]
        assert len({r["seed"] for r in rows}) == 5
        assert sum(bool(r["selected"]) for r in rows) == s["nonempty"]
        assert sum(r["both_top_two"] for r in rows) == s["both_top_two"]
        assert mean(r["selected_ap"] for r in rows) == pytest.approx(s["mean_selected_ap"])
