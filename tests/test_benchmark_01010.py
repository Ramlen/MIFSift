"""Check the recorded default-AP replay against the 0.10.9 benchmark."""

import json
from pathlib import Path
from statistics import mean, median

import pytest

BASE, NEW = VERSIONS = ("0.10.9", "0.10.10")
EFFORTS = {"light", "medium", "heavy"}


def test_paired_default_ap_replay():
    root = Path(__file__).parents[1] / "benchmarks"
    before = json.loads((root / "regression_0109.json").read_text())
    after = json.loads((root / "regression_01010.json").read_text())
    assert after["source_sha256"][BASE] == before["source_sha256"][BASE]
    assert after["source_sha256"][NEW] != after["source_sha256"][BASE]
    assert after["model"] == before["model"]
    assert after["repeats"] == 2 and after["jobs"] == 1
    assert len(after["trials"]) == 5
    assert after["paired_changes"]["unit"] == "dataset"
    sets = orders = 0
    for old, new in zip(before["trials"], after["trials"], strict=True):
        assert {k: v for k, v in old.items() if k != "methods"} == {
            k: v for k, v in new.items() if k != "methods"
        }
        assert set(new["methods"]) == EFFORTS
        for effort, pair in new["methods"].items():
            assert set(pair) == set(VERSIONS)
            for key in ("ap", "features", "decision", "provisional", "used_rows"):
                assert pair[BASE][0][key] == old["methods"][effort][BASE][0][key]
                for runs in pair.values():
                    assert len(runs) == 2 and runs[0][key] == runs[1][key]
            a, b = [pair[v][0]["features"] for v in VERSIONS]
            sets += set(a) == set(b)
            orders += a == b
    assert (sets, orders) == (after["matching_sets"], after["matching_orders"])

    for metric in ("ap", "features", "seconds", "peak_mib"):
        relative = metric in {"seconds", "peak_mib"}
        changes = []
        for effort in EFFORTS:
            by_version = []
            for version in VERSIONS:
                scores = []
                for trial in after["trials"]:
                    runs = trial["methods"][effort][version]
                    values = [r[metric] if metric != "features" else len(r[metric]) for r in runs]
                    if relative:
                        assert min(values) > 0
                    scores.append(mean(values))
                by_version.append(scores)
                summary = median(scores) if relative else mean(scores)
                assert after["summary"][effort][version][metric] == pytest.approx(summary)
            for a, b in zip(*by_version, strict=True):
                changes.append(100 * (b / a - 1) if relative else b - a)
        assert after["paired_changes"][metric]["mean"] == pytest.approx(mean(changes))
