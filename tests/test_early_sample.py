"""Exact row identity, complete validation and bounded row gathers."""

import sys

import numpy as np
import pandas as pd
import pytest

from mifsift import early_sample as early
from mifsift import quick_select, sampling
from mifsift.quick import _sample


def reference(y, limit, seed):
    n = len(y)
    parts = np.split(np.arange(n), [3 * n // 5, 4 * n // 5])
    budgets = np.diff([0, 3 * limit // 5, 4 * limit // 5, limit])
    rng = np.random.default_rng(seed)
    return [_sample(y, part, k, rng) for part, k in zip(parts, budgets)]


@pytest.mark.parametrize("limit", [10, 11, 12, 15, 28, 199, 301, 502])
@pytest.mark.parametrize("dtype", [bool, np.uint8, np.int32, np.float32, object, str])
def test_exact_through_block_boundaries(monkeypatch, limit, dtype):
    n = 503
    monkeypatch.setattr(early, "_BLOCK", 17)
    y = np.zeros(n, dtype=np.int32)
    y[[0, 17, 300, 341, 502]] = 1
    for seed in (3, 21):
        labels = y.astype(dtype)
        if dtype is object:
            labels = np.where(y, "fraud", "clean").astype(object)
        for label, encoded in ((None, y), (labels[1], 1 - y)):
            sample = early._choose(labels, label, limit, seed)
            for expected, ids in zip(reference(encoded, limit, seed), sample.parts):
                np.testing.assert_array_equal(sample.rows[ids], expected)


def data():
    rng = np.random.default_rng(76)
    n = 1703
    target = (rng.uniform(size=n) < 0.14).astype(np.int32)
    frame = pd.DataFrame(
        dict(
            num=target + rng.normal(0, 0.2, n),
            c=pd.Categorical(rng.choice(["a", "b", None], n)),
            z=rng.uniform(size=n),
            base=rng.uniform(size=n),
            amount=rng.uniform(1, 50, n),
            target=1 - target,
        ),
        index=pd.Index(np.arange(n) // 2, name="row"),
    )
    return frame


@pytest.mark.parametrize("named", [False, True])
def test_matches_explicit_split_metadata_and_metrics(monkeypatch, named):
    monkeypatch.setattr(early, "_BLOCK", 41)
    frame = data()
    n = len(frame)
    parts = np.split(np.arange(n), [3 * n // 5, 4 * n // 5])
    source = frame.amount * 2

    def value(y_true, y_score, *, amount, doubled):
        np.testing.assert_array_equal(doubled, amount * 2)
        return np.average((y_true - y_score) ** 2, weights=amount)

    options = dict(
        positive_label=0,
        metric=value,
        greater_is_better=False,
        metric_data={"amount": "amount", "doubled": source.to_numpy()},
        baseline="base" if named else frame.base,
        baseline_kind="probability",
        conditional=["z"],
        return_report=True,
        max_rows=621,
        budget=1,
        on_failure="reject",
        device="cpu",
    )
    target = "target" if named else frame.target
    fast = quick_select(frame, target, **options)
    old = quick_select(frame, target, split=parts, **options)
    assert fast.audit.early_sample.item() and not old.audit.early_sample.item()
    assert fast.audit.n_input.item() == n and fast.audit.n_used.item() == 621
    assert set(fast.ranking.feature) == {"num", "c"}
    assert fast.features_to_add == old.features_to_add
    np.testing.assert_array_equal(fast._screen, old._screen)
    for name in ("audit", "ranking", "report", "search"):
        a, b = getattr(fast, name), getattr(old, name)
        if name == "audit":
            a, b = (df.drop(columns="early_sample") for df in (a, b))
        pd.testing.assert_frame_equal(a, b)


def test_full_input_validation_and_fallback():
    frame = data()
    opts = dict(device="cpu", budget=1, max_rows=150, on_failure="reject", return_report=True)
    skip = next(
        iter(
            set(range(len(frame))) - set(early._choose(frame.target.to_numpy(), None, 150, 42).rows)
        )
    )
    invalid = frame.base.to_numpy().copy()
    invalid[skip] = np.inf
    with pytest.raises(ValueError, match="finite"):
        quick_select(frame, "target", baseline=invalid, **opts)
    invalid[skip] = 2
    with pytest.raises(ValueError, match="Probabilities"):
        quick_select(frame, "target", baseline=invalid, baseline_kind="probability", **opts)
    with pytest.raises(ValueError, match="index"):
        quick_select(frame, "target", metric_data={"v": frame.base[::-1]}, **opts)
    bad = frame.target.to_numpy(dtype=float, copy=True)
    bad[skip] = np.nan
    with pytest.raises(ValueError, match="missing"):
        quick_select(frame, bad, **opts)
    bad[skip] = 2
    with pytest.raises(ValueError, match="binary"):
        quick_select(frame, bad, **opts)
    bad[:1100] = 0
    with pytest.raises(ValueError, match="both classes"):
        quick_select(frame, bad, **opts)
    a = quick_select(frame, "target", features=["num"], chronological=False, **opts)
    assert not a.audit.early_sample.item()
    nullable = frame[["target", "num"]].astype({"target": "Int64"})
    b = quick_select(nullable, "target", **opts)
    assert not b.audit.early_sample.item()
    c = quick_select(frame, "target", features=["num"], groups=np.arange(len(frame)), **opts)
    assert not c.audit.early_sample.item()


@pytest.mark.parametrize("order", ["C", "F"])
def test_bounded_read_only_map(tmp_path, monkeypatch, order):
    n, width = 901, 9
    values = np.arange(n * width, dtype=np.uint16).reshape(n, width)
    path = tmp_path / "values"
    path.write_bytes(b"magic" + values.tobytes(order=order))
    x = np.memmap(path, dtype=values.dtype, offset=5, shape=(n, width), mode="r", order=order)
    frame = pd.DataFrame(x[1:, 1:], copy=False, index=pd.RangeIndex(1, 1801, 2, name="id"))
    monkeypatch.setattr(sampling, "_READ_BYTES", 512)
    expected = ("darwin", "linux")
    if sys.platform in expected:
        origin = sampling.readonly_map(frame[3].to_numpy())
        assert origin and origin[1] == 5 + x.strides[0] + 4 * x.strides[1]
    calls = []
    mapped = sampling._mapped_columns

    def record(*args):
        calls.append(len(args[2]))
        return mapped(*args)

    monkeypatch.setattr(sampling, "_mapped_columns", record)
    pos = np.array([0, 8, 8, 400, 899])
    cols = [6, 0, 4]
    out = sampling.take_rows(frame, pos, cols)
    pd.testing.assert_frame_equal(out, frame.iloc[pos, cols])
    if sys.platform in expected:
        assert calls == ([3] if order == "C" else [1, 1, 1])
    view = x[8::2, 1]
    np.testing.assert_array_equal(sampling.take_vector(view, pos[:4]), view[pos[:4]])
    private = np.memmap(path, dtype=values.dtype, offset=5, mode="c")
    private[0] = 9999
    assert sampling.readonly_map(private) is None
    assert sampling.take_vector(private, pos)[0] == 9999


def test_fancy_rows_preserve_pandas_types():
    frame = data()
    frame["nullable"] = pd.array(frame.target, dtype="Int64")
    frame["when"] = pd.to_datetime(np.arange(len(frame)), unit="s", utc=True)
    cols = ["nullable", "c", "when", "amount"]
    for pos in (np.arange(100, 400), np.array([88, 12, 42, 42]), np.array([], dtype=int)):
        pd.testing.assert_frame_equal(sampling.take_rows(frame, pos, cols), frame[cols].iloc[pos])


def test_strided_embedded_target(tmp_path, monkeypatch):
    n = 1801
    labels = np.arange(n) % 19 == 1
    frame = np.random.default_rng(7).integers(0, 24, size=(n, 8), dtype=np.uint8)
    frame[:, 2] = labels
    frame[:, 4] += labels * np.uint8(18)
    path = tmp_path / "table"
    frame.tofile(path)
    x = np.memmap(path, mode="r", dtype=np.uint8, shape=frame.shape)
    monkeypatch.setattr(sampling, "_READ_BYTES", 1024)
    monkeypatch.setattr(early, "_BLOCK", 113)
    opts = dict(on_failure="reject", device="cpu", return_report=True, budget=1, max_rows=301)
    fast = quick_select(x, 2, **opts)
    parts = np.split(np.arange(n), [3 * n // 5, 4 * n // 5])
    old = quick_select(frame, 2, split=parts, **opts)
    assert 2 not in fast.ranking.feature.to_list()
    np.testing.assert_array_equal(fast._screen, old._screen)
    pd.testing.assert_frame_equal(
        fast.audit.drop(columns="early_sample"), old.audit.drop(columns="early_sample")
    )


@pytest.mark.skipif(
    sys.platform == "win32", reason="Open mapped files cannot be renamed on Windows"
)
def test_replaced_path_does_not_override_mapped_input(tmp_path, monkeypatch):
    path = tmp_path / "values"
    x = np.arange(820, dtype=np.int32)
    x.tofile(path)
    original = np.memmap(path, dtype=x.dtype, mode="r")
    path.rename(tmp_path / "other")
    np.zeros_like(x).tofile(path)
    monkeypatch.setattr(sampling, "_READ_BYTES", 512)
    assert sampling.readonly_map(original) is None
    rows = np.array([1, 231, 480])
    np.testing.assert_array_equal(sampling.take_vector(original, rows), x[rows])
