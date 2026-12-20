"""Working budgets and bounded fixed-margin information."""

import numpy as np
import pandas as pd
import pytest

from mifsift import information, quick_select, recommend, resources, select
from mifsift.multivariate import _null
from mifsift.sampling import take_rows


@pytest.mark.parametrize("function", [select, recommend, quick_select])
def test_manual_memory_guard_precedes_target_access(monkeypatch, function):
    monkeypatch.setattr(resources, "memory_budget", lambda: 512)
    with pytest.raises(MemoryError, match=rf"{function.__name__} .*memory budget"):
        function(np.zeros((300, 3)), "not_a_target", device="cpu")


@pytest.mark.parametrize("method", ["masked_mine", "minerva"])
def test_joint_guard_counts_host_conversions(monkeypatch, method):
    monkeypatch.setattr(resources, "memory_budget", lambda: 40_000)
    rng = np.random.default_rng(12)
    x = rng.integers(0, 100, size=(1000, 12), dtype=np.uint8)
    y = np.arange(len(x)) % 2
    with pytest.raises(MemoryError, match=method):
        select(x, y, method=method, device="cpu")
    a = select(x, y, method="mi", device="cpu")
    monkeypatch.setattr(resources, "memory_budget", lambda: 2**40)
    b = select(x, y, method="mi", device="cpu")
    pd.testing.assert_frame_equal(a, b)


def test_early_path_cost_depends_on_sample_only(monkeypatch):
    monkeypatch.setattr(resources, "memory_budget", lambda: 18_000)
    n = 2500
    rng = np.random.default_rng(42)
    y = np.arange(n) % 5 == 1
    x = rng.normal(size=(n, 2))
    x[:, 1] += y * 2
    a = quick_select(
        x, y, budget=1, max_rows=400, device="cpu", on_failure="reject", return_report=True
    )
    assert a.audit.n_used.item() == 400
    with pytest.raises(MemoryError, match="quick_select"):
        quick_select(x, y, budget=1, max_rows=None, device="cpu")


def test_materialized_gather_checked_without_charging_unused_columns(monkeypatch):
    monkeypatch.setattr(resources, "memory_budget", lambda: 2_000_000)
    x = pd.DataFrame(np.broadcast_to(np.arange(2000, dtype=float), (1100, 2000)))
    pos = np.arange(0, len(x), 2)
    assert take_rows(x, pos, [5]).shape == (550, 1)
    with pytest.raises(MemoryError, match="row gather"):
        take_rows(x, pos, list(x))


def test_null_zero_margins_large_cells(monkeypatch):
    def fail(*args):
        raise AssertionError("large margins must not allocate sklearn's factorial table")

    monkeypatch.setattr(information, "expected_mutual_information", fail)
    tab = np.array([[1111, 633], [12093, 99103]], dtype=np.int64)
    n = int(tab.sum())
    padded = np.pad(tab, ((2, 0), (0, 1)))
    assert _null([padded], n) == pytest.approx(information._expected_table(tab, n))
    assert _null([np.zeros((2, 2), dtype=int), np.array([[0, 0], [12, 6]])], 18) == 0


def test_method_guard_uses_active_width_and_configured_cap(monkeypatch):
    from mifsift import Config

    monkeypatch.setattr(resources, "memory_budget", lambda: 40_000)
    rng = np.random.default_rng(7)
    x = rng.integers(0, 100, size=(1000, 56), dtype=np.uint8)
    y = np.arange(len(x)) % 2
    for method in ("extra_trees", "mrmr", "loco", "permutation"):
        with pytest.raises(MemoryError, match=method):
            select(x, y, method=method, device="cpu")
    out = select(x, y, method="extra_trees", config=Config(classic_max_rows=120), device="cpu")
    assert out.n_scored.eq(120).all()
    assert len(select(x, y, features=[0, 1], method="mrmr", device="cpu")) == 2
