"""Verify published paired observations before interpreting changes in model quality."""

import json
from pathlib import Path
from statistics import mean, median

import pytest

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
OLD, NEW = "0.10.3", "0.10.4"
EFFORTS = ("light", "medium", "heavy")


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))


def reference(older, standard):
    if standard:
        return {
            (row["dataset"], row["seed"], effort): (
                row["train"],
                row["test"],
                row["positives"],
                pair[OLD][0]["ap"],
                pair[OLD][0]["features"],
            )
            for row in older["trials"]
            for effort, pair in row["methods"].items()
        }
    return {
        (row["case"], row["seed"], row["effort"]): (
            older["train"],
            older["test"],
            row["results"][OLD]["positives"],
            row["results"][OLD]["ap"],
            row["results"][OLD]["selected"],
        )
        for row in older["trials"]
    }


@pytest.mark.parametrize("series", ["auto_0104", "redundancy_0104", "redundancy_0104_independent"])
def test_same_splits_model_and_baseline(series):
    data = load(series)
    older = load(series.replace("0104", "0103"))
    standard = series == "auto_0104"
    assert data["model"] == older["model"]
    assert data["source_sha256"] == load("auto_0104")["source_sha256"]
    assert data["repeats"] == (2 if standard else 1)
    expected = reference(older, standard)
    trials = data["trials"]
    assert len({row["csv_sha256"] for row in trials}) == len(trials) == (17 if standard else 9)
    for row in trials:
        assert set(row["methods"]) == set(EFFORTS)
        for effort, pairs in row["methods"].items():
            train, test, positives, ap, features = expected.pop(
                (row["dataset"], row["seed"], effort)
            )
            assert (row["train"], row["test"], row["positives"]) == (train, test, positives)
            assert set(pairs) == {OLD, NEW}
            assert pairs[OLD][0]["features"] == features
            assert pairs[OLD][0]["ap"] == pytest.approx(ap, abs=1e-12)
            for results in pairs.values():
                assert len(results) == data["repeats"]
                for run in results:
                    assert 0 <= run["ap"] <= 1 and min(run["seconds"], run["peak_mib"]) > 0
                    assert run["features"] == results[0]["features"]
                    assert len(run["features"]) == len(set(run["features"]))
                    assert run["decision"] == results[0]["decision"]
                    assert run["ap"] == pytest.approx(results[0]["ap"], abs=1e-12)
    assert not expected
    for effort in EFFORTS:
        summary = data["summary"][effort]
        for version in (OLD, NEW):
            obs = [t["methods"][effort][version] for t in trials]
            assert summary[version]["ap"] == pytest.approx(mean(g[0]["ap"] for g in obs))
            assert summary[version]["features"] == pytest.approx(
                mean(len(g[0]["features"]) for g in obs)
            )
            for k in ("seconds", "peak_mib"):
                assert summary[version][k] == pytest.approx(
                    median(median(r[k] for r in g) for g in obs)
                )
        delta = [
            t["methods"][effort][NEW][0]["ap"] - t["methods"][effort][OLD][0]["ap"] for t in trials
        ]
        assert summary["wins"] == sum(d > 1e-12 for d in delta)
        assert summary["ties"] == sum(abs(d) <= 1e-12 for d in delta)
        assert summary["losses"] == sum(d < -1e-12 for d in delta)


def test_generation_controls_keep_separate_populations():
    data = load("generation_0104")
    main = load("auto_0104")
    assert data["model"] == main["model"]
    assert data["source_sha256"] == main["source_sha256"]
    assert len({row["csv_sha256"] for row in data["trials"]}) == 9
    for case in ("product", "parity", "univariate"):
        cases = [row for row in data["trials"] if row["dataset"] == case]
        assert sorted(row["seed"] for row in cases) == [107, 227, 347]
        for effort, summary in data["summary"][case].items():
            for version in (OLD, NEW):
                results = [t["methods"][effort][version][0] for t in cases]
                assert summary[version]["ap"] == pytest.approx(mean(r["ap"] for r in results))
                assert summary[version]["features"] == pytest.approx(
                    mean(len(r["features"]) for r in results)
                )
                for field in ("seconds", "peak_mib"):
                    assert summary[version][field] == median(r[field] for r in results)


def test_scale_separates_external_ap_audit_and_replay():
    rows = load("scale_0104")
    assert len({(r["dataset"], r["mode"], r["phase"]) for r in rows}) == len(rows) == 31
    fits = [r for r in rows if r["phase"] in ("fit", "duplicate")]
    assert len(fits) == 21
    assert sum(r["metric"] in ("ap", "ap_recent") for r in fits) == 11
    assert sum(r["metric"] == "audit_ap" for r in fits) == 4
    for row in rows:
        for version in ("0103", "0104"):
            assert row[f"count_{version}"] == len(set(row[f"selected_{version}"]))
            assert min(row[f"seconds_{version}"], row[f"rss_mib_{version}"]) > 0
            score = row[f"score_{version}"]
            if row["metric"]:
                assert 0 <= score <= 1
            else:
                assert score is None
                if row["phase"] == "fit":
                    assert not row[f"confirmed_{version}"]


def test_additional_replications_are_disjoint_and_complete():
    fresh = load("redundancy_0104_new")
    main = load("auto_0104")
    previous = load("redundancy_0104")["trials"] + load("redundancy_0104_independent")["trials"]
    assert fresh["source_sha256"] == main["source_sha256"]
    assert fresh["model"] == main["model"]
    previous_seeds = {t["seed"] for t in previous}
    other_seeds = {79, 89, 99}
    assert previous_seeds.isdisjoint(other_seeds)
    expected = {(t["dataset"], seed) for t in previous for seed in other_seeds}
    trials = fresh["trials"]
    assert len(trials) == len(expected) == 9
    assert {(t["dataset"], t["seed"]) for t in trials} == expected
    assert len({t["csv_sha256"] for t in previous + trials}) == len(previous + trials)
    for t in trials:
        assert (t["train"], t["test"]) == (9000, 3000)
        assert set(t["methods"]) == set(EFFORTS)
        for pair in t["methods"].values():
            assert set(pair) == {OLD, NEW}
            for runs in pair.values():
                (r,) = runs
                assert min(r["peak_mib"], r["seconds"]) > 0 and 0 <= r["ap"] <= 1
    for effort in EFFORTS:
        summary = fresh["summary"][effort]
        for version in (OLD, NEW):
            obs = [t["methods"][effort][version][0] for t in trials]
            assert summary[version]["ap"] == pytest.approx(mean(g["ap"] for g in obs))
            assert summary[version]["features"] == pytest.approx(
                mean(len(g["features"]) for g in obs)
            )


def test_sensitivity_checks_all_larger_ap_changes_for_the_same_model_inputs():
    data = load("redundancy_0104_sensitivity")
    assert data["source_sha256"] == load("auto_0104")["source_sha256"]
    assert data["random_seed"] == list(range(42, 52))
    expected = {}
    for series in ("auto_0104", "redundancy_0104", "redundancy_0104_independent"):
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
