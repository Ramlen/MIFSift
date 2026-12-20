"""Small offline checks for the 0.10.0 benchmark inputs and recorded protocol."""

import json
from pathlib import Path
from statistics import mean, median

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1] / "benchmarks"


@pytest.fixture
def inputs(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    import discovery_data

    return discovery_data


def test_small_handbook_simulation_is_local_and_repeatable(inputs):
    args = dict(n_customers=90, n_terminals=1500, days=12)
    sample = inputs.simulate(**args)
    for a, b in zip(sample, inputs.simulate(**args), strict=True):
        np.testing.assert_array_equal(a, b)
    t, client, machine, cost, y, additions = sample
    assert np.all(np.diff(t) >= 0)
    assert t.min() >= 0 and t.max() < args["days"] * 86400
    assert client.min() >= 0 and client.max() < args["n_customers"]
    assert machine.min() >= 0 and machine.max() < args["n_terminals"]
    assert (cost >= 0).all() and (y[cost > 220] == 1).all()
    assert 0 < sum(additions) == y.sum() < len(t)


def test_controlled_streams_use_only_the_specified_lags(inputs):
    abc = inputs.temporal(19, "ordered")
    shifted = inputs.temporal(19, "shifted")
    control = inputs.temporal(19, "null_stream")
    assert control.signal is None
    assert abc.inputs.equals(shifted.inputs) and abc.inputs.equals(control.inputs)
    assert abc.inputs.groupby("at").size().eq(240).all()
    for i in [abc.early, abc.end]:
        assert abc.inputs["at"][i - 1] < abc.inputs["at"][i]
    for client in (0, 3, 125, 239):
        series = abc.inputs[abc.inputs.entity == client]
        text = "".join(series.event)
        values = series.value.to_numpy()
        for i, index in enumerate(series.index):
            assert abc.signal[index] == ("ABC" in text[max(i - 10, 0) : i])
            assert shifted.signal[index] == (i >= 10 and values[i - 10 : i - 5].mean() > 0.65)


def test_tabular_null_keeps_design_and_removes_signal(inputs):
    main, null = inputs.tabular(29), inputs.tabular(29, True)
    assert main.inputs.equals(null.inputs)
    np.testing.assert_array_equal(main.base, null.base)
    np.testing.assert_array_equal(main.signal, main.inputs[["a", "b", "c"]].sum(axis=1) == 3)
    assert null.signal is None
    assert not np.array_equal(main.y, null.y)


def test_discovery_snapshot_matches_protocol():
    data = json.loads((HERE / "discovery_0100.json").read_text())
    sim = data["simulator"]
    assert (sim["rows"], sim["positives"]) == (1_754_155, 14_681)
    assert sim["additional_by_scenario"] == [978, 9099, 4604]
    assert data["k"] == 4 and data["repeats"] == 2
    assert len(data["trials"]) == 13
    assert sum(len(t["methods"]) for t in data["trials"]) == 72
    for dataset, summary in data["summary"].items():
        group = [t for t in data["trials"] if t["dataset"] == dataset]
        if dataset in ("creditcard", "handbook", "electricity"):
            assert [r["seed"] for r in group] == [0]
        else:
            assert sorted(r["seed"] for r in group) == [19, 29]
        for method, measured in summary["methods"].items():
            rows = []
            for trial in group:
                row = trial["methods"][method]
                old = method in ("mi", "quick", "sequence_mi")
                assert row["version"] == ("0.9.1" if old else "0.10.0")
                assert row["delta_ap"] == pytest.approx(row["ap"] - trial["base_ap"])
                assert 0 <= row["ap"] <= 1
                assert len(row["features"]) <= min(row["candidates"], data["k"])
                if not row["features"]:
                    assert row["delta_ap"] == 0
                assert len(row["fit_transform_timings"]) == data["repeats"]
                assert row["seconds"] == median(
                    sum(times) for times in row["fit_transform_timings"]
                )
                assert len(row["prediction_sha256"]) == 64
                rows.append(row)
            assert measured["ap"] == mean(r["ap"] for r in rows)
            assert measured["seconds"] == median(r["seconds"] for r in rows)
