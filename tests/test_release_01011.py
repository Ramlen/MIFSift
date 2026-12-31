"""Cross-check release artifacts without relying on third-party datasets or fit timings."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import pytest
from scipy.stats import hypergeom

ROOT = Path(__file__).parents[1] / "benchmarks"
BASE = "0.10.10"
NEW = "0.10.11"
EFFORTS = {"light", "medium", "heavy"}


def read(name):
    return json.loads((ROOT / f"{name}_01011.json").read_text(encoding="utf-8"))


def digest(name):
    return hashlib.sha256((ROOT / f"{name}_01011.json").read_bytes()).hexdigest()


def test_snapshots_and_exposure_agree():
    versions = read("regression")["source_sha256"]
    assert set(versions) == {BASE, NEW}
    for key in ["synthetic", "public", "reduction", "drift", "performance"]:
        result = read(key)
        assert result["source_sha256"] == versions
        if key in {"synthetic", "public", "reduction"}:
            assert result["manifest"] == digest(
                "protocol_reduction" if key == "reduction" else "protocol"
            )
            assert result["jobs"] == 1
            assert not any(row["fallback"] for row in result["results"])
    assert read("drift")["protocol_sha256"] == digest("protocol")
    confirmation = read("confirmation")
    assert confirmation["source_sha256"] == versions[NEW]
    assert confirmation["protocol_sha256"] == digest("protocol_confirmation")


def test_public_tasks_repeat_the_same_external_evaluation():
    report = read("public")
    assert len(report["results"]) == 118
    trials = defaultdict(list)
    sizes = dict(
        aps=(48000, 12000, 16000, 375),
        occupancy=(10280, 4112, 6168, 1097),
        shoppers=(6175, 1430, 4725, 976),
        seismic=(1550, 517, 517, 26),
    )
    for row in report["results"]:
        name = row["dataset"]
        assert tuple(row[k] for k in ("fit", "calibration", "audit", "positives")) == sizes[name]
        n, m = row["audit"], row["positives"]
        assert m == row["tp"] + row["fn"]
        assert n - m == row["fp"] + row["tn"]
        assert row["fpr"] == pytest.approx(row["fp"] / (n - m))
        assert row["recall"] == pytest.approx(row["tp"] / m)
        assert row["alert_rate"] == pytest.approx((row["tp"] + row["fp"]) / n)
        assert row["fields"] == len(set(row["names"]))
        if name == "aps":
            assert row["aps_cost"] == 10 * row["aps_fp"] + 500 * row["aps_fn"]
        trials[name, row["version"], row["method"]].append(row)
    for pair in trials.values():
        assert sorted(r["repeat"] for r in pair) == [1, 2]
        for k in ("names", "ap", "threshold", "decision", "tp", "fp"):
            assert pair[0][k] == pair[1][k]
    for name in sizes:
        for effort in EFFORTS:
            a, b = [trials[name, version, effort][0] for version in (BASE, NEW)]
            assert a["ap"] == b["ap"]
            assert a["names"] == b["names"]
    assert report["bootstrap_draws"] == 1999
    for interval in report["intervals"]:
        values = [
            trials[(interval["dataset"], *interval[k])][0]["ap"] for k in ["candidate", "reference"]
        ]
        assert interval["delta"] == pytest.approx(values[0] - values[1])
        assert interval["low"] <= interval["high"] and interval["valid"] > 1900


def test_reduction_paths_use_their_own_audit():
    document = read("reduction")
    assert len(document["results"]) == 124
    paths = [r for r in document["results"] if r["method"] == "reduction_path"]
    assert len(paths) == 28
    for row in paths:
        path = row["path"]
        assert path[0]["width"] == row["original"] and path[0]["source"] == "full"
        assert sum(row["split"]) == row["fit"] and row["audit"] > 0
        assert len(row["names"]) == row["fields"]
        assert [p["width"] for p in path if p["selected"]] == [row["fields"]]
        assert all(p["eligible"] and p["competitive"] for p in path if p["selected"])
        assert row["n_fits"] == len(path) + (1 if row["fields"] == row["original"] else 2)
        assert (row["decision"] == "reference") == (row["fields"] == row["original"])
    assert {r["dataset"] for r in document["intervals"]} == {"miniboone", "musk", "phishing"}
    for row in document["intervals"]:
        assert 1900 < row["draws"] <= 1999 and row["lower"] <= row["upper"]


def test_synthetic_mechanisms_and_label_controls():
    spec = read("protocol")["synthetic_protocol"]
    rows = read("synthetic")["results"]
    pairs = defaultdict(list)
    assert len(rows) == 288
    for row in rows:
        assert row["seed"] in spec["seeds"] and row["method"] in EFFORTS
        assert 0 <= row["recovered"] <= row["n_signal"]
        assert row["noise"] + row["weak"] + row["recovered"] == row["inputs"]
        pairs[row["dataset"], row["seed"], row["method"]].append(row)
    assert len(pairs) == 144
    for (name, _, _), pair in pairs.items():
        assert sorted(r["version"] for r in pair) == [BASE, NEW]
        assert pair[0]["positives"] == pair[1]["positives"]
        if name == "null":
            assert all(r["noise"] == r["inputs"] for r in pair)


def test_drift_caps_and_comparison_grid():
    report = read("drift")
    plan = read("protocol")["drift_protocol"]
    assert report["protocol"] == plan
    assert len(report["selections"]) == len(plan["seeds"]) * 4
    for selection in report["selections"]:
        assert selection["calibration_fpr"] <= plan["max_fpr"]
        assert selection["calibration_alert_rate"] <= plan["max_alert_rate"]
        if selection["branch"] in ("priced", "periods"):
            assert selection["feature_cost"] <= 0.12
        assert "loss" not in selection["fields"]
    lookup = {(r["scenario"], r["branch"], r["block"], r["strategy"]): r for r in report["summary"]}
    assert len(lookup) == 128
    for (name, branch, block, strategy), row in lookup.items():
        if strategy == "capped":
            fixed = lookup[name, branch, block, "fixed"]
            assert row["alert_rate"] <= plan["max_alert_rate"] + 1e-12
            assert row["overflow"] == 0 and row["ap"] == fixed["ap"]
            for key in ("recall", "monetary_recall", "fpr"):
                assert row[key] <= fixed[key] + 1e-12
    for pair in report["paired"]:

        def get(which, pair=pair):
            branch, strategy = pair[which]
            return lookup[pair["scenario"], branch, pair["block"], strategy]

        for key, delta in pair["delta"].items():
            assert delta == pytest.approx(get("candidate")[key] - get("reference")[key], abs=1e-9)
            assert pair["low"][key] <= pair["high"][key]


def test_exchangeable_audit_recomputed_from_the_fixed_queue():
    trials = read("confirmation")
    spec = read("protocol_confirmation")
    assert len(trials["results"]) == spec["replicates"] * len(spec["signals"])
    for name in spec["signals"]:
        cases = [r for r in trials["results"] if r["scenario"] == name]
        assert len({r["seed"] for r in cases}) == spec["replicates"]
        for flag in ["internal", "accepted"]:
            summary = trials["summary"][name][flag]
            assert summary["hits"] == sum(r[flag] for r in cases)
            assert summary["lo"] <= summary["rate"] <= summary["hi"]
        for r in cases:
            assert r["alerts"] == r["rows"] // 20 == 80
            expected = hypergeom.sf(r["hits"] - 1, r["rows"], r["positive"], r["alerts"])
            assert r["p"] == pytest.approx(expected, abs=1e-14)
            assert r["accepted"] == (
                r["internal"] and r["ap"] > r["positive"] / r["rows"] and expected <= 0.05
            )


def test_performance_is_paired_and_the_stream_does_not_skip_rows():
    report = read("performance")
    assert len(report["runs"]) == 42
    for case in report["summary"]:
        rows = [
            r
            for r in report["runs"]
            if r["key"] == case["case"] and r["version"] == case["version"]
        ]
        assert len(rows) == case["repeats"] == 3
        assert [row["repeat"] for row in rows] == [1, 2, 3]
        for metric in ("seconds", "peak_mib"):
            assert case[metric] == pytest.approx(median(r[metric] for r in rows))
        assert case["max_abs_error"] == 0
        if case["case"].startswith("stream"):
            for row in rows:
                assert row["rows_read"] == 100_000_000 and row["width"] == 128
                assert row["positives"] == 500_613


def test_conditional_queue_bound_in_independent_data_and_negative_control():
    report = read("queue")
    assert report["source_sha256"] == read("regression")["source_sha256"][NEW]
    assert report["protocol_sha256"] == digest("protocol_queue")
    plan = read("protocol_queue")
    assert report["rows"] == len(plan["seeds"]) * 4 * 5 * 3
    assert len(report["summary"]) == 4 * 5 * 3
    assert not set(plan["seeds"]).intersection(read("drift")["protocol"]["seeds"])
    index = {(r["scenario"], r["block"], r["mode"]): r for r in report["summary"]}
    for name in plan["rules"]["scenarios"]:
        for block in range(1, 5):
            fixed, queue, guard = (index[name, block, m] for m in plan["rules"]["policies"])
            assert fixed["ap"] == queue["ap"] == guard["ap"]
            assert guard["alert_rate"] <= 0.009 + 1e-14
            for key in ["fpr", "recall", "monetary_recall", "alert_rate"]:
                assert guard[key] <= queue[key] + 1e-12
                assert queue[key] <= fixed[key] + 1e-12
            if name == "beyond_ceiling":
                assert guard["ceiling_holds"] == 0 and guard["fpr_breach"] > 0
            else:
                assert guard["ceiling_holds"] == 1 and guard["fpr_breach"] == 0


def test_online_latency_includes_both_paths_and_large_pending_pool():
    report = read("online")
    assert report["source_sha256"] == read("regression")["source_sha256"][NEW]
    assert report["requests"] == 256
    assert len(report["summary"]) == 12
    for row in report["summary"]:
        assert 0 < row["p50"] <= row["p95"] <= row["p99"]
        assert row["entities"] + row["pending"] == report["history"]
        assert row["size"] in (1, 128)
        assert row["branch"] in ("one_pass", "two_calls")
    longer = read("backlog")
    assert longer["source_sha256"] == report["source_sha256"]
    assert longer["online_sha256"] == report["runner_sha256"]
    assert longer["requests"] == 8192 and longer["burst"] == 65536
    arms = {(r["scenario"], r["branch"]) for r in longer["summary"]}
    assert arms == {
        (scenario, branch)
        for scenario in ("immediate", "mixed", "waiting", "burst")
        for branch in ("one_pass", "two_calls")
    }
    for row in longer["summary"]:
        assert 0 < row["p50"] <= row["p95"] <= row["p99"] <= row["p999"] <= row["maximum"]
        if row["scenario"] == "burst":
            assert row["most_released"] == longer["burst"] + 1
            assert 0 < row["burst_ms"] <= row["maximum"]
        else:
            assert row["burst_ms"] is None


def test_serving_replay_delayed_labels_and_published_history():
    report, plan = read("serving"), read("protocol_serving")
    assert report["source_sha256"] == read("regression")["source_sha256"][NEW]
    assert report["protocol_sha256"] == digest("protocol_serving")
    assert len(report["results"]) == len(plan["arms"]) * len(plan["cohorts"])
    assert [r["cohort"] for r in report["restarts"]] == plan["cohorts"]
    for restart in report["restarts"]:
        assert restart["rows"] > restart["split"] > restart["rows"] - restart["projection_rows"]
        assert restart["pending"] > 0 and restart["entities"] > 0 and restart["bytes"] > 0
        rows = [r for r in report["results"] if r["cohort"] == restart["cohort"]]
        assert [r["arm"] for r in rows] == plan["arms"]
        assert len({(r["fit"], r["mature"], r["audit"], r["positive"]) for r in rows}) == 1
        for r in rows:
            assert r["training"] + r["calibration"] + r["audit"] == restart["rows"]
            assert r["calibration"] + r["audit"] == restart["projection_rows"]
            assert r["training"] > r["fit"] > 0 and r["calibration"] > r["mature"] > 0
            assert r["exact_replay"] and r["queue_over_days"] == 0
            assert r["queue_alerts"] <= min(r["fixed_alerts"], 0.02 * r["audit"])
            assert r["fields"] == len(set(r["names"]))
            if r["arm"].startswith("light"):
                assert len(r["eligible"]) == 3 and sum(r["eligible"]) < r["fit"]
            else:
                assert r["fields"] == (18 if r["arm"].endswith("history") else 3)
            for metric in ("recall", "monetary_recall", "fpr", "alert_rate"):
                assert 0 <= r["queue_" + metric] <= r["fixed_" + metric] <= 1
        for interval in restart["intervals"].values():
            assert interval["draws"] == 1999 and interval["lower"] <= interval["upper"]


def test_live_delivery_uses_original_decisions_and_no_extra_labels():
    report, original = read("delivery"), read("serving")
    assert report["source_sha256"] == original["source_sha256"]
    assert report["protocol_sha256"] == original["protocol_sha256"]
    assert report["serving_sha256"] == original["runner_sha256"]
    for row, replay in zip(report["results"], original["restarts"], strict=True):
        assert row["cohort"] == replay["cohort"]
        assert row["exact"] and row["columns"] == 15
        assert row["decisions"] == replay["rows"]
        assert row["messages"] == row["decisions"] + row["late_messages"]
        assert 0 < row["absent_at_restart"] < row["late_messages"]
        assert 0 <= row["not_delivered"] < row["decisions"]


def test_delayed_comparison_matches_actual_frozen_decisions():
    report = read("shadow")
    assert report["source_sha256"] == read("regression")["source_sha256"][NEW]
    assert report["protocol_sha256"] == digest("protocol")
    assert report["scale"]["rows"] == 1_000_000
    tasks = {
        (r["dataset"], r["method"]): r
        for r in read("public")["results"]
        if r["repeat"] == 1 and r["version"] == NEW and r["method"] in {"all", "light"}
    }
    series = defaultdict(list)
    for r in report["results"]:
        series[r["dataset"], r["metric"]].append(r)
    assert len(series) == 16
    for (name, metric), rows in series.items():
        a = tasks[name, "all"]
        b = tasks[name, "light"]
        tp, fp = b["tp"] - a["tp"], b["fp"] - a["fp"]
        charges = 10 * fp - 500 * tp if name == "aps" else fp - 50 * tp + 0.5 * (fp + tp)
        expected = {
            "total_cost": charges,
            "fpr": fp / (a["audit"] - a["positives"]),
            "recall": tp / a["positives"],
            "monetary_recall": tp / a["positives"],
        }[metric]
        assert [r["day"] for r in rows] == [2, 5, 10, 15, 22, 30]
        assert rows[-1]["pending"] == 0
        assert rows[-1]["delta_lower"] == rows[-1]["delta_upper"]
        for r in rows:
            assert r["known"] + r["pending"] == a["audit"]
            assert r["changed_pending"] <= r["pending"]
            assert r["baseline_alerts"] == a["tp"] + a["fp"]
            assert r["candidate_alerts"] == b["tp"] + b["fp"]
            assert r["complete"] == pytest.approx(expected)
            assert r["delta_lower"] - 1e-10 <= expected <= r["delta_upper"] + 1e-10
            assert r["delta_upper"] - r["delta_lower"] <= r["separate_width"] + 1e-10
        for earlier, later in zip(rows, rows[1:]):
            assert earlier["pending"] >= later["pending"]
            assert earlier["delta_lower"] <= later["delta_lower"] + 1e-10
            assert earlier["delta_upper"] + 1e-10 >= later["delta_upper"]
