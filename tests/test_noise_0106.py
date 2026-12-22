"""Validate controlled source attribution against the published 0.10.5 runs."""

import json
from pathlib import Path
from statistics import mean, median

import pytest

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
OLD, NEW = "0.10.5", "0.10.6"
INPUTS = {f"x{i}" for i in range(8)}


def test_noise_0106_replays_the_same_data_and_decisions():
    previous = json.loads((ROOT / "noise_0105.json").read_text())
    current = json.loads((ROOT / "noise_0106.json").read_text())
    assert current["source_sha256"][OLD] == previous["source_sha256"][OLD]
    assert current["model"] == previous["model"]
    assert (current["train"], current["test"]) == (4000, 2000)
    assert len({r["data_sha256"] for r in current["trials"]}) == len(current["trials"]) == 60
    reference = {(r["dataset"], r["seed"]): r for r in previous["trials"]}
    for row in current["trials"]:
        base = reference[(row["dataset"], row["seed"])]
        for field in ("series", "data_sha256", "positives", "signal"):
            assert row[field] == base[field]
        assert row["prior"] == row["signal"]
        assert row["transition"] is None
        assert set(row["methods"]) == {"light", "medium", "heavy"}
        for effort, pair in row["methods"].items():
            old = base["methods"][effort][OLD]
            assert pair[OLD]["ap"] == pytest.approx(old["ap"], abs=1e-12)
            for key in ("sources", "decision", "generated", "families", "skipped"):
                assert pair[OLD][key] == old[key]


@pytest.mark.parametrize("series", ["pilot", "fresh"])
def test_noise_0106_counts_unique_inputs_and_mixed_formulas(series):
    current = json.loads((ROOT / "noise_0106.json").read_text())
    for case in ("null", "single", "xor", "product", "ratio"):
        rows = [r for r in current["trials"] if r["dataset"] == case and r["series"] == series]
        assert len(rows) == 6
        for version in (OLD, NEW):
            obs = [pair[version] for r in rows for pair in r["methods"].values()]
            expected = current["summary"][series][case][version]
            assert len(obs) == expected["runs"] == 18
            for key in ("width", "ap", "noise_inputs", "noise_outputs", "seconds", "peak_mib"):
                how = median if key in ("seconds", "peak_mib") else mean
                assert expected[key] == pytest.approx(how(r[key] for r in obs))
            assert expected["has_noise"] == sum(r["noise_inputs"] > 0 for r in obs)
            assert expected["confirmed"] == sum(r["decision"] == "confirmed" for r in obs)
            signal = set(rows[0]["signal"])
            for item in obs:
                source = {f: set(cols) for f, cols in item["sources"].items()}
                parents = set().union(*source.values())
                assert all(cols and cols <= INPUTS for cols in source.values())
                assert 0 <= item["ap"] <= 1 and min(item["seconds"], item["peak_mib"]) > 0
                assert item["decision"] in {"confirmed", "provisional", "empty"}
                assert (item["decision"] == "empty") == (not source)
                assert item["width"] == len(source)
                assert set(item["generated"]) == set(source) - INPUTS
                assert item["noise_inputs"] == len(parents - signal)
                assert item["noise_outputs"] == sum(not (cols & signal) for cols in source.values())
                assert item["raw_noise"] == len((set(source) & INPUTS) - signal)
                assert item["pure_noise"] == item["noise_outputs"] - item["raw_noise"]
                assert item["mixed"] == sum(
                    bool(cols & signal) and bool(cols - signal) for cols in source.values()
                )
                assert item["all_signal_inputs"] == (signal <= parents if signal else None)
                assert item["stale_inputs"] == 0 and item["new_signal_inputs"] is None
                if version == NEW:
                    assert 0 <= item["loco_accepted"] <= item["loco_checks"]
                    shadow = item["shadow"]
                    if shadow is not None:
                        assert (
                            0 <= shadow["noise"] <= shadow["discoveries"] <= shadow["tested"] <= 8
                        )
                        assert 0 <= shadow["expected_false"] <= 0.1 * shadow["discoveries"] + 1e-12
