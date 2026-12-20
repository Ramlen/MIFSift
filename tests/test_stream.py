import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mutual_info_score

from mifsift import Config, select
from mifsift.stream import select_stream


def fixture_data():
    rng = np.random.default_rng(121)
    z = rng.integers(0, 3, 503)
    y = rng.random(len(z)) < (0.15 + z * 0.17)
    x = rng.normal(y * 1.8, 1)
    x[::23] = np.nan
    cat = np.where(y | (rng.random(len(z)) < 0.3), "A", "B").astype(object)
    cat[::31] = None
    return pd.DataFrame(dict(x=x, cat=cat, noise=rng.normal(size=len(x)), z=z, y=y))


def batches(d, size):
    for start in range(0, len(d), size):
        yield d.iloc[start : start + size]


@pytest.mark.parametrize("given", [[], ["z"]])
@pytest.mark.parametrize("variant", ["mid", "normalized"])
def test_mixed_replay_matches_select(given, variant):
    frame = fixture_data()
    config = Config(mrmr_variant=variant, bins=8, feature_batch_size=2, mi_report_all=True)
    args = dict(
        features=["x", "cat", "noise"],
        conditional=given,
        method=["mi", "entropy", "chi2", "g_test", "hellinger", "pearson", "anova", "mrmr"],
        top_k=2,
        config=config,
        device="cpu",
    )
    calls = []

    def data():
        calls.append(1)
        # Replays need not use the same chunk boundaries.
        return batches(frame, 36 + len(calls))

    result = select_stream(data, "y", batch_size=17, **args)
    expected = select(frame, "y", **args)
    assert len(calls) == result.attrs["mifsift"]["passes"] == 3 + len(given)
    for key in args["method"]:
        r = result[result.method == key]
        e = expected[expected.method == key]
        assert r.feature.tolist() == e.feature.tolist()
        assert r.selected.tolist() == e.selected.tolist()
        np.testing.assert_allclose(r.score, e.score, atol=2e-12)
    assert not result[result.method == "entropy"].selected.any()


def test_frozen_prefix_and_missing():
    frame = pd.DataFrame(
        dict(
            x=[1.0, 2.0, 3.0, 4.0, 1e4, 1e6, np.nan, np.inf],
            cat=["a", "b", "a", "b", "new", "unknown", None, None],
            y=[1, 1, 1, 1, 1, 0, 0, 1],
        )
    )
    cfg = Config(bins=2, mi_normalization="none", bias_correction=False, mi_report_all=True)
    rows = select_stream(
        lambda: batches(frame, 3),
        "y",
        fit_rows=4,
        batch_size=2,
        method=["mi", "pearson"],
        positive_label=0,
        config=cfg,
        device="cpu",
    )
    assert rows.attrs["mifsift"]["fit_rows"] == 4
    mi = rows[rows.method == "mi"].set_index("feature")
    for name, codes in (("x", [1, 1, 2, 2, 2, 2, 0, 0]), ("cat", [2, 3, 2, 3, 1, 1, 0, 0])):
        assert mi.loc[name, "score"] == pytest.approx(mutual_info_score(codes, frame.y))
        assert mi.loc[name, "missing_rate"] == 0.25
        assert mi.loc[name, "score_none"] == mi.loc[name, "score"]
    x = [1.0, 2.0, 3.0, 4.0, 1e4, 1e6, 2.5, 2.5]
    r = rows[(rows.method == "pearson") & (rows.feature == "x")].iloc[0]
    assert r.pearson == pytest.approx(np.corrcoef(x, 1 - frame.y)[0, 1])
    assert r.prevalence == pytest.approx(0.25)


def test_conditional_xor_late_strata_and_late_classes():
    x = np.array(
        [[x, z, x ^ z] for z in range(2) for x in range(2) for _ in range(25)], dtype=np.uint8
    )
    rows = select_stream(
        x,
        2,
        conditional=[1],
        method=["mi", "conditional_mi"],
        batch_size=8,
        discrete=True,
        config=Config(bias_correction=False),
        device="cpu",
    )
    np.testing.assert_allclose(rows.score, 1.0)
    assert rows.feature.tolist() == [0, 0]
    assert rows.strata.tolist() == [2, 2]
    assert rows.selected.all()
    with pytest.raises(ValueError, match="strata"):
        select_stream(x, 2, conditional=1, discrete=True, config=Config(max_strata=1), device="cpu")


@pytest.mark.parametrize("rate", [0.002, 0.98, 0.48])
def test_readonly_uint8_strided_view(tmp_path, monkeypatch, rate):
    from mifsift import stream_codes

    rng = np.random.default_rng(14)
    path = tmp_path / "codes.dat"
    raw = rng.integers(0, 256, size=(46791, 6), dtype=np.uint8)
    raw[:, 3] = 255
    path.write_bytes(b"prefix" + raw.tobytes(order="F"))
    mmap = np.memmap(path, mode="r", dtype=np.uint8, offset=6, shape=raw.shape, order="F")
    frame = pd.DataFrame(mmap, copy=False).iloc[24:-501]
    y = (rng.random(len(frame)) < rate).astype(np.uint64)
    observed = []
    orig = stream_codes.Column.read

    def read(self, start, end):
        x = orig(self, start, end)
        if self.values.dtype == np.uint8:
            observed.append(len(x))
        return x

    monkeypatch.setattr(stream_codes.Column, "read", read)
    args = dict(
        discrete=True,
        method=["mi", "anova", "pearson", "chi2", "entropy", "hellinger", "g_test"],
        categorical=[4],
        positive_label=0,
        device="cpu",
        batch_size=1057,
    )
    report = select_stream(frame, y, **args)
    assert sum(observed) == frame.size
    assert report.attrs["mifsift"]["fit_rows"] == 0
    assert not report[report.feature == 3].selected.any()
    assert report[report.feature == 3].constant.all()
    assert (report.missing_rate == 0).all()
    compare = select_stream(lambda: batches(frame, 4299), y, **args)
    np.testing.assert_allclose(report.score, compare.score, atol=1e-12)
    assert report.feature.tolist() == compare.feature.tolist()
    mi = report[report.method == "mi"].set_index("feature")
    for i in frame:
        assert mi.loc[i, "mi"] == pytest.approx(mutual_info_score(raw[24:-501, i], y), abs=1e-12)
    assert mmap[0, 0] == raw[0, 0]


def test_multiclass_and_extreme_values():
    y = np.repeat([0, 1, 2], 10)
    x = np.column_stack([y * 7e307, y * 1e-307, np.zeros_like(y)])
    report = select_stream(x, y, method="anova", device="cpu", batch_size=3, fit_rows=4)
    np.testing.assert_allclose(report.score, [1, 1, 0])
    assert report.selected.tolist() == [True, True, False]
    with pytest.raises(ValueError, match="binary"):
        select_stream(x, y, method="pearson", device="cpu")


def test_replay_guard_and_selected_only():
    frame = fixture_data()
    calls = []

    def source():
        calls.append(1)
        return [frame if len(calls) == 1 else frame.iloc[::-1]]

    with pytest.raises(ValueError, match="repeatable"):
        select_stream(source, "y", method="mrmr", top_k=2, device="cpu")
    rows = select_stream(
        frame, "y", method=["mi", "entropy"], top_k=1, selected_only=True, device="cpu"
    )
    assert rows.selected.tolist() == [True] and rows.method.tolist() == ["mi"]
    assert rows.attrs["mifsift"]["passes"] == 1


@pytest.mark.parametrize(
    "options, message",
    [
        (dict(method="mrmr"), "max_passes"),
        (dict(method="mrmr", top_k=3, max_passes=3), "max_passes"),
        (dict(method="conditional_mi"), "requires conditional"),
        (dict(method="boost"), "methods"),
        (dict(method=["mi", "mi"]), "methods"),
        (dict(features=["cat", "y"]), "disjoint"),
        (dict(conditional=["x"], features=["x"]), "disjoint"),
        (dict(config=Config(conditioning="risk")), "risk"),
        (dict(batch_size=False), "batch_size"),
        (dict(fit_rows=0), "fit_rows"),
        (dict(top_k=-1), "top_k"),
        (dict(min_score=np.nan), "min_score"),
        (dict(positive_label="positive"), "positive_label"),
        (dict(discrete=True), "uint8"),
    ],
)
def test_invalid(options, message):
    with pytest.raises(ValueError, match=message):
        select_stream(fixture_data(), "y", device="cpu", **options)


def test_stream_guards(monkeypatch):
    from mifsift import resources

    frame = fixture_data()
    with pytest.raises(ValueError, match="index"):
        select_stream(lambda: [frame], frame.y[::-1], device="cpu")
    with pytest.raises(ValueError, match="missing required"):
        select_stream(lambda: [frame, frame.drop(columns="cat")], "y", fit_rows=4, device="cpu")
    with pytest.raises(ValueError, match="Missing target"):
        select_stream(frame, frame.y.astype(float).mask(frame.y), device="cpu")
    with pytest.raises(ValueError, match="Empty"):
        select_stream(lambda: [], "y", device="cpu")
    monkeypatch.setattr(
        resources,
        "resource_info",
        lambda device: dict(device="cpu", memory_budget_bytes=16, cpu_count=1),
    )
    with pytest.raises(MemoryError, match="memory budget"):
        select_stream(frame, "y", device="cpu")


def test_duplicate_of_continuous_conditioning_column():
    frame = fixture_data()
    frame["copy"] = frame.x
    frame["almost"] = frame.x
    frame.loc[500, "almost"] = -100.0
    r = select_stream(
        lambda: batches(frame, 50),
        "y",
        features=["copy", "almost"],
        conditional=["x"],
        method="pearson",
        device="cpu",
    ).set_index("feature")
    assert r.loc["copy", "reason"] == "redundant"
    assert not r.loc["almost", "duplicate_of_conditional"]


def test_budget_and_codes_under_label_drift(monkeypatch):
    from mifsift import resources

    monkeypatch.setattr(
        resources,
        "resource_info",
        lambda device: dict(device="cpu", cpu_count=2, memory_budget_bytes=1 << 17),
    )
    x = np.zeros((4201, 3), dtype=np.uint8, order="F")
    x[2075:, 0] = 255
    y = np.arange(len(x)) % 2 == 0
    # Force many reads of a column at a smaller cap than the input.
    tiny = select_stream(x, y, discrete=True, fit_rows=1, device="cpu")
    assert tiny.attrs["mifsift"]["fit_rows"] == 0
    assert tiny.set_index("feature").loc[0, "mi"] == pytest.approx(mutual_info_score(x[:, 0], y))
    with pytest.raises(MemoryError, match="budget"):
        select_stream(np.asfortranarray(np.tile(x, (1, 8))), y, discrete=True, device="cpu")
    labels = np.arange(len(x)) % 3
    report = select_stream(x, labels, discrete=True, batch_size=32, device="cpu")
    assert report.set_index("feature").loc[0, "mi"] == pytest.approx(
        mutual_info_score(x[:, 0], labels)
    )


def test_no_spurious_correlation_when_constant_in_each_stratum():
    z = np.arange(1531) % 3
    frame = pd.DataFrame(dict(z=z, x=np.array([0.1, 0.2, 0.7])[z], y=np.arange(len(z)) % 47 == 0))
    r = select_stream(
        frame, "y", conditional="z", method=["anova", "pearson"], device="cpu", batch_size=217
    )
    assert (r.score == 0.0).all()
    assert not r.selected.any()


def test_nullable_and_mixed_multiclass_replay():
    frame = fixture_data()
    frame["x"] = frame.x.astype("Float64")
    frame["cat"] = frame.cat.astype("category")
    frame["y"] = np.arange(len(frame)) % 3
    opts = dict(conditional="z", method=["mi", "chi2", "anova"], device="cpu", batch_size=73)
    expected = select_stream(frame, "y", **opts)

    def generate():
        for chunk in batches(frame, 19):
            yield chunk.assign(cat=chunk.cat.cat.remove_unused_categories())

    actual = select_stream(generate, "y", **opts)
    np.testing.assert_allclose(actual.score, expected.score, atol=1e-12)
    assert actual.feature.tolist() == expected.feature.tolist()


def test_cuda_distribution_without_cuda(monkeypatch):
    from mifsift import resources, stream_codes

    original = stream_codes.reduce_bins
    cards = []

    def reduce(block, width, size, device, **kwargs):
        cards.append(device)
        return original(block, width, size, "cpu", **kwargs)

    monkeypatch.setattr(stream_codes, "reduce_bins", reduce)
    monkeypatch.setattr(
        resources,
        "resource_info",
        lambda device: dict(
            cpu_count=4,
            memory_budget_bytes=1 << 20,
            device="cuda",
            device_ids="2,4",
            gpu_free_bytes=[1 << 20, 1 << 20],
        ),
    )
    x = np.asfortranarray(np.arange(400, dtype=np.uint8).reshape(100, 4))
    y = np.arange(100) % 2
    r = select_stream(x, y, discrete=True)
    assert sorted(cards) == ["cuda:2", "cuda:2", "cuda:4", "cuda:4"]
    assert (r.device_ids == "2,4").all()
    assert (r.gpu_count == 2).all()


def test_local_csv_replay(tmp_path):
    from mifsift import BatchSource

    frame = fixture_data()
    path = tmp_path / "source.csv"
    frame.to_csv(path, index=False)
    source = BatchSource(
        path,
        columns=["x", "cat", "noise", "z", "y"],
        batch_size=49,
        csv_options={"dtype": {"cat": "string"}},
    )
    rows = select_stream(
        source,
        "y",
        conditional=["z"],
        method=["conditional_mi", "mrmr"],
        top_k=2,
        batch_size=20,
        device="cpu",
    )
    assert rows.attrs["mifsift"]["n_rows"] == len(frame)
    assert rows.attrs["mifsift"]["passes"] == 4


def test_mixed_dtype_nullable_duplicates():
    x = pd.Series(["up", "down", pd.NA] * 20, dtype="string")
    frame = pd.DataFrame(
        dict(x=x, old=x.astype("category"), alt=x.astype(object), y=np.arange(len(x)) % 2)
    )
    report = select_stream(frame, "y", conditional="old", device="cpu")
    assert (report.reason == "redundant").all()
