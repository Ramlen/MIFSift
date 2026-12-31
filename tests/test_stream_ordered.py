"""One-pass ordered summaries must match literal scores on the same codes."""

import numpy as np
import pandas as pd
import pytest

import mifsift as ms
from mifsift.kolmogorov import grouped_statistics
from mifsift.stream_data import _cuts

BINNED = [m for m in ms.STREAM_METHODS if m.startswith("binned_")]
REFERENCE = ["raw_roc_auc", "raw_ap", "raw_pr_auc", "ks", "cvm", "xi"]


def _compare(actual, expected):
    for left, right in zip(BINNED, REFERENCE, strict=True):
        a = actual[actual.method == left].set_index("feature")
        e = expected[expected.method == right].set_index("feature")
        assert list(a.index) == list(e.index)
        for key in ["score", "selected", "n_scored"]:
            np.testing.assert_allclose(a[key], e[key], atol=1e-14)
        if right.startswith("raw"):
            assert a.direction.tolist() == e.direction.tolist()
            assert a.conditioning.eq("marginal").all()
            for key in ("score_up", "score_down", "null_score"):
                np.testing.assert_allclose(a[key], e[key], atol=1e-14)


@pytest.mark.parametrize("given", [[], ["z"]])
@pytest.mark.parametrize("positive", [0, 1])
@pytest.mark.parametrize("batched", [True, False])
def test_one_pass_exact_discrete_and_reversed_labels(given, positive, batched):
    rng = np.random.default_rng(42)
    n = 12103
    z = rng.integers(0, 4, size=n, dtype=np.uint8)
    x = rng.integers(0, 256, size=n, dtype=np.uint8)
    y = ((z > 0) & (rng.random(n) < 0.004 + (x < 5) * 0.25)).astype(np.uint8)
    frame = pd.DataFrame(
        dict(
            x=x,
            z=z,
            forward=np.uint8(255) - x // 20,
            ties=x % 2,
            noise=rng.integers(0, 8, n, dtype=np.uint8),
        )
    )
    opts = dict(
        features=["x", "forward", "ties", "noise"],
        positive_label=positive,
        conditional=given,
        device="cpu",
    )
    visits = []

    def stream():
        visits.append(1)
        for i in range(0, n, 613):
            yield frame.iloc[i : i + 613]

    r = ms.select_stream(
        stream if batched else frame,
        y,
        method=BINNED + ["mi", "iv"],
        discrete=True,
        batch_size=110,
        **opts,
    )
    expected = ms.select(frame, y, method=REFERENCE, **opts)
    _compare(r, expected)
    assert len(visits) == int(batched)
    assert r.attrs["mifsift"]["passes"] == 1
    assert r.representation.dropna().eq("ordered_codes").all()


def test_numeric_prefix_bins_and_missing_first_are_not_raw_ranks():
    rng = np.random.default_rng(88)
    x = rng.normal(size=4377)
    x[::29] = np.nan
    x[::137] = np.inf
    y = (rng.random(len(x)) < np.where(np.isfinite(x), (x > 0) * 0.45, 0.8)).astype(int)
    frame = pd.DataFrame(dict(x=x, tag=np.where(y, "hit", "clean")))
    reference = x[:101]
    cuts = _cuts(reference[np.isfinite(reference)], 6)
    codes = np.where(np.isfinite(x), np.searchsorted(cuts, x) + 1, 0).astype(np.uint8)
    expected = ms.select(pd.DataFrame(dict(x=codes)), y, method=REFERENCE)
    r = ms.select_stream(
        frame, y, method=BINNED, config=ms.Config(bins=6), fit_rows=101, batch_size=43
    )
    assert r.representation.eq("prefix_bins").all()
    assert r[r.feature == "tag"].reason.eq("unordered_category").all()
    assert not r[r.feature == "tag"].selected.any()
    _compare(r[r.feature == "x"], expected)


def test_pure_strata_and_no_direction_for_nominal_levels():
    f = pd.DataFrame({"x": np.arange(100, dtype=np.uint8), "z": np.arange(100, dtype=np.uint8) % 2})
    y = f.z.to_numpy()
    r = ms.select_stream(f, y, method=BINNED, conditional=["z"], discrete=True)
    assert r.loc[r.method == "binned_cvm", "reason"].item() == "no_mixed_strata"
    assert r.loc[r.method == "binned_ap", "n_scored"].item() == len(f)
    with pytest.raises(ValueError, match="binary"):
        ms.select_stream(f, np.arange(100) % 3, method="binned_ap")


def test_larger_than_int64_cross_products_need_no_expanded_labels():
    n = 10**10
    scores = grouped_statistics(
        np.array([0, n]), np.array([n - 1, 2 * n - 1]), np.array([n, n]), n, ("ks", "cvm", "xi")
    )
    assert scores["ks"] == 1
    assert scores["cvm"] == 0.5
    assert scores["xi"] == pytest.approx(1 - 1 / n, abs=1e-15)


@pytest.mark.parametrize("conditional", [None, ["segment"]])
@pytest.mark.parametrize("n_class", [2, 3])
def test_parallel_scan_equals_sequential_with_late_labels(monkeypatch, conditional, n_class):
    from mifsift import resources, stream_data

    rng = np.random.default_rng(625)
    n = 2 * 66000 + 3
    frame = pd.DataFrame(rng.integers(0, 32, (n, 36), dtype=np.uint8)).add_prefix("x")
    frame["segment"] = rng.integers(0, 4, n, dtype=np.uint8)
    target = rng.integers(n_class, size=n)
    target[:66000] = 0
    frame["target"] = target
    methods = ["mi", "binned_ks", "iv"] if n_class == 2 else ["mi", "entropy", "g_test"]
    visited = []
    original = stream_data.map_rows

    def track(plan, size, fn):
        visited.append(plan)
        return original(plan, size, fn)

    monkeypatch.setattr(stream_data, "map_rows", track)

    def run(cpu):
        monkeypatch.setattr(
            resources,
            "resource_info",
            lambda device: dict(cpu_count=cpu, memory_budget_bytes=512 << 20, device="cpu"),
        )
        return ms.select_stream(
            lambda: [frame],
            "target",
            conditional=conditional,
            method=methods,
            discrete=True,
            batch_size=66000,
            config=ms.Config(bias_correction=False),
        )

    expected = run(1)
    assert not visited
    got = run(4)
    assert len(visited) == 2 and all(len(p) > 1 for p in visited)
    pd.testing.assert_frame_equal(got, expected, check_exact=True)
