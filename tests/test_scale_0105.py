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


def test_scale_baseline_reproduces_0104_fields_and_scores():
    previous = _measurements("0104")
    current = _measurements("0105")
    assert current.keys() == previous.keys()
    for key, row in current.items():
        earlier = previous[key]
        for field in ("metric", "selected_0104", "count_0104", "confirmed_0104"):
            assert row[field] == earlier[field]
        if earlier["metric"]:
            assert row["score_0104"] == pytest.approx(earlier["score_0104"], abs=1e-12)


def test_scale_distinguishes_external_ap_audit_and_replay():
    rows = list(_measurements("0105").values())
    fits = [row for row in rows if row["phase"] in ("fit", "duplicate")]
    assert len(fits) == 21
    assert sum(row["metric"] in ("ap", "ap_recent") for row in fits) == 11
    assert sum(row["metric"] == "audit_ap" for row in fits) == 4
    for row in rows:
        for version in ("0104", "0105"):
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
