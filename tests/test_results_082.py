"""Audit the archived comparisons without a dataset download or optional imports."""

import json
from pathlib import Path
from statistics import mean, median

import pytest

FOLDER = Path(__file__).resolve().parents[1] / "benchmarks"


def read(name):
    return json.loads((FOLDER / (name + "_082.json")).read_text(encoding="utf-8"))


def test_replay_and_weighting_of_external_folds():
    saved = read("information_results")
    public = {"bank": 3, "creditcard": 3, "electricity": 3, "htru2": 5, "wdbc": 5}
    trials = saved["trials"]
    assert len(trials) == 69 and saved["replay"]["matching_selections_and_rankings"] == 345
    assert saved["replay"]["max_abs_score_error"] == saved["replay"]["max_abs_ap_error"] == 0
    assert {k: sum(r["dataset"] == k for r in trials) for k in public} == public
    for method, s in saved["summary"].items():
        ap = []
        seconds = []
        for dataset in public:
            group = [r["methods"][method] for r in trials if r["dataset"] == dataset]
            ap.append(mean(m["ap"] for m in group))
            if method != "all":
                seconds.extend(m["seconds"] for m in group)
                assert all(len(m["features"]) <= 3 for m in group)
        assert s["public"]["ap"] == pytest.approx(mean(ap))
        if seconds:
            assert s["public"]["median_seconds"] == pytest.approx(median(seconds))
    for trial in trials:
        t = trial["methods"]
        s = t["shapley_mi"]
        assert sum(s["scores"]) == pytest.approx(s["joint_score"], abs=1e-10)
        assert sum(s["raw"]) == pytest.approx(s["joint_mi"], abs=1e-10)
        assert t["mi"]["rank"] == t["mi_none"]["rank"]


def test_noise_and_recovery_with_q_filter_and_at_scale():
    controls = read("conditional_tests")
    for method, nonempty in [("unique_mi", 0), ("shapley_mi", 1)]:
        assert sum(bool(t[method]["selected"]) for t in controls["null"]) == nonempty
        for trials in controls.values():
            assert len(trials) == 10
            for t in trials:
                assert all(t[method]["q"][f] <= 0.05 for f in t[method]["selected"])
                assert t["sampled_unfiltered"]["efficiency_error"] < 1e-10
        for name in ("xor3", "rare_xor3"):
            assert all(t[method]["covered"] == 3 for t in controls[name])
        large = read("large_vector")
        assert large["rows"] == 10_000_000 and large["positives"] == 99_849
        assert set(large["results"][method]["selected"]) == {"a", "b", "c"}
        assert large["results"][method]["states"] == 128
