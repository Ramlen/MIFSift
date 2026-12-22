"""Check the temporal holdout, pre-change sources and future sources separately."""

import json
from pathlib import Path
from statistics import mean, median

import pytest

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
OLD, NEW = "0.10.5", "0.10.6"
RULES = {
    "weak": (["x0"], ["x0"], None),
    "emerging": ([], ["x0"], 2000),
    "late": ([], ["x0"], 3000),
    "vanishing": (["x0"], [], 2000),
    "reversal": (["x0"], ["x0"], 2000),
    "switch": (["x0"], ["x1"], 2000),
    "gradual": (["x0"], ["x1"], [1000, 3000]),
    "future_only": (["x0"], ["x1"], 4000),
}


@pytest.mark.parametrize(
    "section,seeds",
    [
        ("previous", [7103, 7807, 8147, 9043, 9829, 9901]),
        ("new", [10139, 11057, 12703, 13421, 14327, 15901]),
    ],
)
def test_drift_0106_tracks_active_obsolete_and_never_used_inputs(section, seeds):
    report = json.loads((ROOT / "drift_0106.json").read_text())
    noise = json.loads((ROOT / "noise_0106.json").read_text())
    assert (report["train"], report["test"]) == (4000, 2000)
    assert report["source_sha256"] == noise["source_sha256"]
    assert report["model"] == noise["model"]
    assert len({r["data_sha256"] for r in report["trials"]}) == len(report["trials"]) == 96
    assert set(report["summary"][section]) == set(RULES)
    for case, (prior, future, transition) in RULES.items():
        rows = [r for r in report["trials"] if r["dataset"] == case and r["series"] == section]
        assert sorted(r["seed"] for r in rows) == seeds
        for row in rows:
            assert (row["prior"], row["signal"], row["transition"]) == (prior, future, transition)
            assert 0 < row["positives"] < 2000
            assert ("constant_regime_sha256" in row) == (case == "future_only")
            assert set(row["methods"]) == {"light", "medium", "heavy"}
            for pair in row["methods"].values():
                assert set(pair) == {OLD, NEW}
                assert set(pair[NEW]["status"]) <= {f"x{i}" for i in range(8)}
                for obs in pair.values():
                    assert 0 <= obs["ap"] <= 1 and 0 <= obs["recent_ap"] <= 1
                    assert min(obs["seconds"], obs["peak_mib"]) > 0
                    assert ("constant_regime_ap" in obs) == (case == "future_only")
                    if case == "future_only":
                        assert 0 <= obs["constant_regime_ap"] <= 1
                    parents = set().union(*obs["sources"].values())
                    active = set(future)
                    new = active - set(prior)
                    assert obs["width"] == len(obs["sources"])
                    assert obs["noise_inputs"] == len(parents - active - set(prior))
                    assert obs["stale_inputs"] == len((parents & set(prior)) - active)
                    assert obs["unsupported_outputs"] == sum(
                        active.isdisjoint(v) for v in obs["sources"].values()
                    )
                    assert obs["all_signal_inputs"] == (active <= parents if active else None)
                    assert obs["new_signal_inputs"] == (new <= parents if new else None)
        for version in (OLD, NEW):
            observations = [p[version] for row in rows for p in row["methods"].values()]
            delta = report["summary"][section][case][version]
            assert len(observations) == delta["runs"] == 18
            for key in ("ap", "width", "noise_inputs", "noise_outputs", "seconds", "peak_mib"):
                how = median if key in ("seconds", "peak_mib") else mean
                assert delta[key] == pytest.approx(how(row[key] for row in observations))
            assert delta["confirmed"] == sum(r["decision"] == "confirmed" for r in observations)
            if future:
                assert delta["all_signal_inputs"] == sum(
                    r["all_signal_inputs"] for r in observations
                )
