"""Verify that the published measurements are paired replays of 0.10.8."""

import json
from pathlib import Path
from statistics import mean

import pytest

BASE, NEW = VERSIONS = ("0.10.8", "0.10.9")


def recorded(name):
    return json.loads((Path(__file__).parents[1] / "benchmarks" / f"{name}.json").read_text())


def test_paired_five_task_replay():
    before = recorded("regression_0108")
    after = recorded("regression_0109")
    assert before["source_sha256"][BASE] == after["source_sha256"][BASE]
    assert before["model"] == after["model"]
    assert after["repeats"] == 2 and after["jobs"] == 1
    assert len(after["trials"]) == 5
    changes = {key: [] for key in ("ap", "features", "seconds", "peak_mib")}
    for old, new in zip(before["trials"], after["trials"], strict=True):
        for key in ("dataset", "seed", "train", "test", "columns", "positives", "csv_sha256"):
            assert old[key] == new[key]
        assert set(new["methods"]) == {"light", "medium", "heavy"}
        for effort, pair in new["methods"].items():
            assert set(pair) == set(VERSIONS)
            for key in ("ap", "features", "decision", "provisional"):
                assert pair[BASE][0][key] == old["methods"][effort][BASE][0][key]
                for rows in pair.values():
                    assert len(rows) == 2 and rows[0][key] == rows[1][key]
            changes["ap"].append(pair[NEW][0]["ap"] - pair[BASE][0]["ap"])
            changes["features"].append(
                len(pair[NEW][0]["features"]) - len(pair[BASE][0]["features"])
            )
            for key in ("seconds", "peak_mib"):
                a, b = [mean(row[key] for row in pair[v]) for v in VERSIONS]
                assert a > 0 and b > 0
                changes[key].append(100 * (b / a - 1))
    for key, values in changes.items():
        assert after["paired_changes"][key]["mean"] == pytest.approx(mean(values))


def test_builder_replay_uses_the_same_code_and_tasks():
    before = recorded("families_0108")
    after = recorded("families_0109")
    assert after["source_sha256"] == recorded("regression_0109")["source_sha256"]
    assert after["input_sha256"]["bike"] == before["bike_sha256"]
    assert set(after["input_sha256"]) == {"bike", "digits", "sphere", "null"}
    assert after["seed"] == before["seed"]
    assert len(after["trials"]) == 8
    for old, new in zip(before["trials"], after["trials"], strict=True):
        assert (new["dataset"], new["effort"]) == (old["dataset"], old["effort"])
        a, b = [new["runs"][v] for v in VERSIONS]
        for key in ("ap", "features", "sizes", "confirmed", "depth"):
            assert old["runs"][BASE][key] == a[key]
        assert a["sizes"] == b["sizes"]
        assert new["change"]["block"] == old["change"]["block"]
        assert new["change"]["delta"] == pytest.approx(b["ap"] - a["ap"])
        for run in (a, b):
            assert not run["assisted"]
            assert len(run["measurements"]) == after["repeats"] == 2
            for key in ("seconds", "peak_mib"):
                assert run[key] == pytest.approx(mean(m[key] for m in run["measurements"]))
                assert run[key] > 0
