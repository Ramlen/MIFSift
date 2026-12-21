"""Reference-fold geometry against direct distances, including rare-class folds."""

import pickle

import numpy as np
import pandas as pd
import pytest

from mifsift.geometry import Geometry, geometry_specs


def test_binary_multiclass_and_effort_contract():
    columns = ["x", "z"]
    labels = [0, 1]
    medium = geometry_specs(columns, labels, "medium")
    heavy = geometry_specs(columns, labels, "heavy")
    assert geometry_specs(columns, labels, "light") == []
    assert geometry_specs([], labels, "heavy") == []
    assert heavy[: len(medium)] == medium
    assert len(medium) == 5 and len(heavy) == 10
    assert all(r["formula"] and r["description"] for r in heavy)
    assert {s["label_index"] for s in heavy if s["op"] in ("log_margin", "neighbor_share")} == {1}
    multi = geometry_specs(columns, ["a", "b", "c"], "heavy")
    assert len(multi) == len({(s["op"], s["label_index"]) for s in multi}) == 18


def test_geometry_matches_independent_distance_calculations():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(144, 3))
    raw[::7, 0] = np.nan
    y = np.arange(len(raw)) % 3
    frame = pd.DataFrame(raw, columns=["a", "b", "c"])
    query = pd.DataFrame(rng.normal(size=(15, 3)), columns=frame.columns)
    query.iloc[1, 2] = np.inf
    specs = geometry_specs(frame.columns, ["a", "b", "c"], "heavy")
    model = Geometry(frame.columns, 3, batch_size=4).fit(frame, y)
    actual = model.compute(query, specs)
    q25, median, q75 = np.nanquantile(raw, [0.25, 0.5, 0.75], axis=0)

    def scale(x):
        return (np.where(np.isfinite(x), x, median) - median) / (q75 - q25)

    train = scale(raw)
    for i, point in enumerate(scale(query.to_numpy())):
        dist = np.linalg.norm(train - point, axis=1)
        neighbors = [np.flatnonzero(y == k)[np.argsort(dist[y == k])] for k in range(3)]
        means = [dist[pos[:3]].mean() for pos in neighbors]
        for j, spec in enumerate(specs):
            c = spec["label_index"]
            pos = neighbors[c]
            expected = {
                "nearest": dist[pos[0]],
                "mean_distance": means[c],
                "log_margin": np.log1p(np.delete(means, c).min()) - np.log1p(means[c]),
                "log_distance": np.log1p(dist[pos[:10]].mean()),
                "local_center": np.linalg.norm(train[pos[:32]].mean(axis=0) - point),
                "neighbor_share": np.mean(y[dist.argsort()[:16]] == c),
            }
            assert actual[i, j] == pytest.approx(expected[spec["op"]])
    for j in [0, 4, 7, 10, 14, 17]:
        np.testing.assert_allclose(model.compute(query, [specs[j]])[:, 0], actual[:, j], atol=1e-14)
    # A query cannot change how the other rows in its block are normalized.
    standalone = pickle.loads(pickle.dumps(model)).compute(query.iloc[:1], specs)
    np.testing.assert_allclose(standalone, actual[:1], atol=1e-14)


def test_missing_class_never_fabricates_neighbors():
    frame = pd.DataFrame({"a": [1, 2, 4]})
    specs = geometry_specs(frame.columns, [0, 1, 2], "heavy")
    model = Geometry(frame.columns, 3).fit(frame, [1, 1, 1])
    out = model.compute(frame.iloc[:1], specs)
    for j, spec in enumerate(specs):
        if spec["label_index"] != 1 or spec["op"] == "log_margin":
            assert np.isnan(out[0, j])
        else:
            assert np.isfinite(out[0, j])
    model.fit(frame.iloc[:0], [])
    assert np.isnan(model.compute(frame, specs)).all()
    assert model.compute(frame, []).shape == (3, 0)
    assert model.compute(frame.iloc[:0], specs).shape == (0, len(specs))


def test_ties_missing_and_fallback_scaling():
    # 8 nearest class-0 observations, then 16 ties split 4:12 between classes.
    # Of those tied rows, 8 can be counted. On average 6 contribute to class 1.
    frame = pd.DataFrame(
        {
            "x": [0] * 8 + [1] * 16,
            "missing": pd.array([None] * 24, dtype="Int64"),
            "flag": [0] * 23 + [1],
        }
    )
    y = np.repeat([0, 1], 12)
    model = Geometry(["x", "missing"], 2).fit(frame, y)
    specs = geometry_specs(model.columns, [0, 1], "heavy")
    actual = model.compute(frame.iloc[:1], specs)
    assert np.isfinite(actual).all()
    assert actual[0, -1] == pytest.approx(6 / 16)
    model = Geometry(["flag"], 2).fit(frame, y)
    assert np.max(np.abs(model.references_)) > 0


def test_deterministic_sample_and_memory_budget(monkeypatch):
    x = pd.DataFrame({"x": np.arange(100000, dtype=float)})
    y = np.zeros(len(x), dtype=int)
    y[-3:] = 1
    specs = geometry_specs(x.columns, [0, 1], "heavy")
    model = Geometry(x.columns, 2, max_per_class=40, memory_mb=1).fit(x, y)
    same = Geometry(x.columns, 2, max_per_class=40, batch_size=7).fit(x, y)
    assert model.references_.shape == (43, 1)
    np.testing.assert_array_equal(model.references_, same.references_)
    query = x.iloc[:2100]
    np.testing.assert_allclose(model.compute(query, specs), same.compute(query, specs), atol=1e-14)
    monkeypatch.setattr("mifsift.geometry.memory_budget", lambda: 1)
    with pytest.raises(MemoryError, match="workspace"):
        model.compute(query, specs)


def test_extreme_values_and_invalid_labels():
    values = np.array([1e308, 1e308, -1.7e308, 0, np.inf, np.nan])
    frame = pd.DataFrame({"x": values})
    old = frame.copy()
    specs = geometry_specs(frame.columns, [0, 1], "heavy")
    with np.errstate(over="raise", invalid="raise"):
        model = Geometry(frame.columns, 2).fit(frame, [0, 0, 1, 1, 0, 1])
        assert np.isfinite(model.compute(frame, specs)).all()
    pd.testing.assert_frame_equal(frame, old)
    with pytest.raises(ValueError, match="class code"):
        model.fit(frame, [0, 0, 2, 1, 1, 1])
    with pytest.raises(ValueError, match="class code"):
        model.fit(frame, [0, 0])
    with pytest.raises(ValueError, match="positive"):
        Geometry(frame.columns, 2, batch_size=0)


def test_rows_exclude_unavailable_outcomes_from_sampling_and_scale():
    n = 68000
    vals = np.arange(n, dtype=float).astype(object)
    vals[2] = pd.NA
    vals[::4] = 1e26
    frame = pd.DataFrame({"a": vals}, index=np.arange(n) // 2)
    y = np.arange(n) % 3
    y[::4] = -1
    positions = np.flatnonzero(y >= 0)
    subset = frame.iloc[positions]
    query = pd.DataFrame({"a": pd.Series([pd.NA, 1.0, 12.0, 670.0], dtype=object)})
    specs = geometry_specs(frame.columns, [0, 1, 2], "heavy")
    model = Geometry(["a"], 3, max_per_class=31).fit(frame, y, rows=positions)
    smaller = Geometry(["a"], 3, max_per_class=31).fit(subset, y[positions])
    assert len(model.references_) == 93
    assert model.scaling_ == smaller.scaling_
    np.testing.assert_array_equal(model.references_, smaller.references_)
    np.testing.assert_array_equal(model.compute(query, specs), smaller.compute(query, specs))
    early = Geometry(["a"], 3).fit(frame, y, rows=[1, 2, 3, 5, 6])
    assert np.isfinite(early.compute(query, specs)).all()
    assert np.isnan(early.fit(frame, y, rows=[]).compute(query, specs)).all()
    for bad in ([2, 2], [1, 1.5], [-1], [n], [[2]]):
        with pytest.raises(ValueError, match="reference rows"):
            Geometry(["a"], 3).fit(frame, y, rows=bad)
