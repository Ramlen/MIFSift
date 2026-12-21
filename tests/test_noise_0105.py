"""Audit denominators and known-source classification in the held-out noise study."""

import json
from pathlib import Path
from statistics import mean

import pytest


@pytest.mark.parametrize(
    "series,seeds",
    [
        ("pilot", [1307, 1601, 2003, 2503, 3011, 3503]),
        ("fresh", [4001, 4507, 5003, 5501, 6007, 6503]),
    ],
)
def test_noise_0105_reports_generated_and_raw_columns_separately(series, seeds):
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    report = json.loads((root / "noise_0105.json").read_text())
    reference = json.loads((root / "auto_0104.json").read_text())
    assert report["source_sha256"]["0.10.4"] == reference["source_sha256"]["0.10.4"]
    assert report["model"] == reference["model"]
    assert (report["train"], report["test"]) == (4000, 2000)
    assert len({r["data_sha256"] for r in report["trials"]}) == len(report["trials"]) == 60
    inputs = {f"x{i}" for i in range(8)}
    cases = {"null", "single", "xor", "product", "ratio"}
    assert set(report["summary"][series]) == cases
    for case in cases:
        signal = set() if case == "null" else {"x0"} if case == "single" else {"x0", "x1"}
        rows = [r for r in report["trials"] if r["dataset"] == case and r["series"] == series]
        assert sorted(r["seed"] for r in rows) == seeds
        assert all(set(r["signal"]) == signal and 0 < r["positives"] < report["test"] for r in rows)
        for effort in ("light", "medium", "heavy"):
            for version in ("0.10.4", "0.10.5"):
                stats = report["summary"][series][case][effort][version]
                observations = [r["methods"][effort][version] for r in rows]
                assert stats["ap"] == pytest.approx(mean(r["ap"] for r in observations))
                assert stats["confirmed"] == sum(r["decision"] == "confirmed" for r in observations)
                assert stats["no_generation"] == sum(not r["families"] for r in observations)
                assert stats["width"] == pytest.approx(
                    mean(len(r["sources"]) for r in observations)
                )
                noisy, generated, mixed, raw, parents = [], [], [], [], []
                for item in observations:
                    support = {k: set(v) for k, v in item["sources"].items()}
                    assert 0 <= item["ap"] <= 1
                    assert all(cols and cols <= inputs for cols in support.values())
                    assert set(item["generated"]) == set(support) - inputs
                    assert all(support[name] == {name} for name in set(support) & inputs)
                    generated.append(len(item["generated"]))
                    raw.append(len((set(support) & inputs) - signal))
                    noisy.append(sum(not (support[k] & signal) for k in item["generated"]))
                    mixed.append(
                        sum(
                            bool(support[k] & signal) and bool(support[k] - signal)
                            for k in item["generated"]
                        )
                    )
                    parents.append(set().union(*support.values()))
                assert stats["generated"] == pytest.approx(mean(generated))
                assert stats["pure_noise"] == pytest.approx(mean(noisy))
                assert stats["mixed"] == pytest.approx(mean(mixed))
                assert stats["raw_noise"] == pytest.approx(mean(raw))
                assert stats["noise_inputs"] == pytest.approx(
                    mean(len(p - signal) for p in parents)
                )
                assert stats["has_noise"] == sum(bool(p - signal) for p in parents)
                if signal:
                    assert stats["all_signal_inputs"] == sum(signal <= p for p in parents)
