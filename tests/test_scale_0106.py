"""Cross-check scale comparisons without requiring the large disk fixture."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"


def _measurements(version):
    records = json.loads((ROOT / f"scale_{version}.json").read_text(encoding="utf-8"))
    index = {(row["dataset"], row["mode"], row["phase"]): row for row in records}
    assert len(records) == len(index) == 31
    return index


def test_scale_baseline_reproduces_0105_fields_and_scores():
    previous = _measurements("0105")
    current = _measurements("0106")
    assert current.keys() == previous.keys()
    for key, row in current.items():
        earlier = previous[key]
        for field in ("metric", "selected_0105", "count_0105", "confirmed_0105"):
            assert row[field] == earlier[field]
        if earlier["metric"]:
            assert row["score_0105"] == pytest.approx(earlier["score_0105"], abs=1e-12)


def test_scale_distinguishes_external_ap_audit_and_replay():
    rows = list(_measurements("0106").values())
    fits = [row for row in rows if row["phase"] in ("fit", "duplicate")]
    assert len(fits) == 21
    assert sum(row["metric"] in ("ap", "ap_recent") for row in fits) == 11
    assert sum(row["metric"] == "audit_ap" for row in fits) == 4
    for row in rows:
        for version in ("0105", "0106"):
            columns = row[f"selected_{version}"]
            assert len(columns) == row[f"count_{version}"] == len(set(columns))
            assert min(row[f"seconds_{version}"], row[f"rss_mib_{version}"]) > 0
            score = row[f"score_{version}"]
            if row["metric"]:
                assert 0 <= score <= 1
            else:
                assert score is None
                if row["phase"] == "fit":
                    assert not row[f"confirmed_{version}"]


def test_scale_noise_traces_known_sources_once_per_fit():
    rows = list(_measurements("0106").values())
    fits = [r for r in rows if r["phase"] in ("fit", "duplicate")]
    external = [r for r in fits if r["metric"] in ("ap", "ap_recent")]
    journal = [r for r in fits if r["metric"] == "audit_ap"]
    independent = [r for r in fits if not r["metric"]]
    assert sum(r["signal_hits_0105"] for r in external) == 14
    assert sum(r["noise_inputs_0105"] for r in external) == 3
    assert sum(r["noise_inputs_0105"] for r in journal) == 12
    assert sum(r["noise_inputs_0105"] for r in independent) == 54
    for v in ("0105", "0106"):
        assert sum(r["signal_total_" + v] for r in external) == 14
        assert sum(r["signal_total_" + v] for r in journal) == 4
        for r in independent:
            assert r["signal_total_" + v] == r["signal_hits_" + v] == 0
            assert r["count_" + v] == r["noise_raw_" + v] + r["noise_generated_" + v]
        for r in rows:
            assert 0 <= r["signal_hits_" + v] <= r["signal_total_" + v]
            assert len(set(r["noise_names_" + v])) == r["noise_inputs_" + v]
            pure, mixed = r["noise_generated_" + v], r["noise_mixed_" + v]
            assert 0 <= pure + mixed <= r["generated_" + v]
            assert 0 <= r["noise_raw_" + v] <= r["count_" + v] - r["generated_" + v]
            if not r["noise_inputs_" + v]:
                assert pure + mixed + r["noise_raw_" + v] == 0
