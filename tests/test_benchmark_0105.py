"""Integrity checks for the 0.10.5 paired comparison and generation counts."""

import json
from pathlib import Path
from statistics import mean, median

import pytest

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
OLD, NEW = "0.10.4", "0.10.5"
EFFORTS = ("light", "medium", "heavy")
SERIES = (
    "auto_0105",
    "redundancy_0105",
    "redundancy_0105_independent",
    "redundancy_0105_new",
    "generation_0105",
)


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))


def check_run(run, version):
    assert 0 <= run["ap"] <= 1
    assert run["decision"] in {"confirmed", "provisional", "empty"}
    assert run["provisional"] == (run["decision"] == "provisional")
    assert bool(run["features"]) == (run["decision"] != "empty")
    assert min(run["seconds"], run["peak_mib"]) > 0
    assert len(run["features"]) == len(set(run["features"]))
    assert 0 <= run["generated"] <= len(run["features"])
    assert run["generators"] == len(run["families"])
    if not run["generators"]:
        assert not run["generated"]
    if version == NEW:
        assert 0 <= run["skipped"] <= run["scheduled"]
        assert sum(run["skip_reasons"].values()) == run["skipped"] == len(run["skipped_families"])
        assert all(reason and n > 0 for reason, n in run["skip_reasons"].items())


def check_summary(summary, rows):
    for effort in EFFORTS:
        stats = summary[effort]
        pairs = [row["methods"][effort] for row in rows]
        for version in (OLD, NEW):
            groups = [pair[version] for pair in pairs]
            assert stats[version]["ap"] == pytest.approx(mean(g[0]["ap"] for g in groups))
            assert stats[version]["features"] == pytest.approx(
                mean(len(g[0]["features"]) for g in groups)
            )
            for k in ("seconds", "peak_mib"):
                assert stats[version][k] == pytest.approx(
                    median(median(r[k] for r in g) for g in groups)
                )
        delta = [pair[NEW][0]["ap"] - pair[OLD][0]["ap"] for pair in pairs]
        assert stats["wins"] == sum(d > 1e-12 for d in delta)
        assert stats["ties"] == sum(abs(d) <= 1e-12 for d in delta)
        assert stats["losses"] == sum(d < -1e-12 for d in delta)


@pytest.mark.parametrize("series", SERIES)
def test_same_data_splits_model_and_baseline(series):
    data = load(series)
    older = load(series.replace("0105", "0104"))
    assert data["model"] == older["model"]
    assert data["source_sha256"][OLD] == older["source_sha256"][OLD]
    assert data["source_sha256"] == load("auto_0105")["source_sha256"]
    assert data["repeats"] == older["repeats"] == (2 if series == "auto_0105" else 1)
    reference = {(row["dataset"], row["seed"]): row for row in older["trials"]}
    assert len({row["csv_sha256"] for row in data["trials"]}) == len(reference)
    for row in data["trials"]:
        past = reference.pop((row["dataset"], row["seed"]))
        for key in ("train", "test", "columns", "positives", "csv_sha256"):
            assert row[key] == past[key]
        assert set(row["methods"]) == set(EFFORTS)
        for effort, pairs in row["methods"].items():
            baseline = past["methods"][effort][OLD][0]
            assert set(pairs) == {OLD, NEW}
            assert pairs[OLD][0]["features"] == baseline["features"]
            assert pairs[OLD][0]["ap"] == pytest.approx(baseline["ap"], abs=1e-12)
            for version, runs in pairs.items():
                assert len(runs) == data["repeats"]
                for run in runs:
                    check_run(run, version)
                    if series.startswith("redundancy_"):
                        assert list(run["sources"]) == run["features"]
                        assert all(cols for cols in run["sources"].values())
                        assert (
                            sum(cols != [name] for name, cols in run["sources"].items())
                            == run["generated"]
                        )
                    for key in run.keys() - {"seconds", "peak_mib"}:
                        assert run[key] == runs[0][key]
    assert not reference
    if series == "generation_0105":
        assert set(data["summary"]) == {"product", "parity", "univariate"}
        for case, stats in data["summary"].items():
            check_summary(stats, [r for r in data["trials"] if r["dataset"] == case])
    else:
        check_summary(data["summary"], data["trials"])


def test_sensitivity_rescores_all_material_differences():
    data = load("redundancy_0105_sensitivity")
    assert data["source_sha256"] == load("auto_0105")["source_sha256"]
    assert data["random_seed"] == list(range(42, 52))
    expected = {}
    for series in SERIES:
        for t in load(series)["trials"]:
            for mode, pair in t["methods"].items():
                aps = {version: pair[version][0]["ap"] for version in (OLD, NEW)}
                if abs(aps[NEW] - aps[OLD]) >= 0.004:
                    expected[t["dataset"], t["seed"], mode] = aps
    for result in data["trials"]:
        for mode in result["efforts"]:
            base = expected.pop((result["dataset"], result["seed"], mode))
            for version in (OLD, NEW):
                assert len(result[version]) == 10
                assert all(0 <= score <= 1 for score in result[version])
                assert result[version][0] == pytest.approx(base[version], abs=1e-12)
    assert not expected
