from math import fsum

import numpy as np
import pytest
from sklearn.metrics.cluster import expected_mutual_information

from mifsift import information


@pytest.mark.parametrize(
    "entries",
    [
        [[1, 0], [0, 1]],
        [[200, 2, 0], [0, 13, 6], [10, 41, 0]],
        [[1, 4999], [4, 4996]],
        [[1500, 2200], [2601, 3600]],
        [[5, 45000], [3, 52000], [3, 3223]],
    ],
)
def test_fixed_margins_match_sklearn(entries):
    tab = np.asarray(entries, dtype=np.int64)
    n = int(tab.sum())
    value = (
        fsum(
            information._cell_expectation(n, int(a), int(b))
            for a in tab.sum(axis=1)
            for b in tab.sum(axis=0)
        )
        / n
    )
    assert value == pytest.approx(expected_mutual_information(tab, n), abs=3e-13)


def test_huge_counts_are_reduced_in_bounded_blocks(monkeypatch):
    def forbidden(*args):
        pytest.fail("A row-sized sklearn cache is not allowed for large margins")

    original = np.arange
    lengths = []

    def small(n, *args, **kwargs):
        assert n <= 32768
        lengths.append(n)
        return original(n, *args, **kwargs)

    monkeypatch.setattr(information, "expected_mutual_information", forbidden)
    monkeypatch.setattr(information.np, "arange", small)
    n = 300_000_000
    information._cell_expectation.cache_clear()
    table = np.array([[n // 4, n // 4], [n // 4, n // 4]], dtype=np.int64)
    expected = information.expected(table[None, None])[0]
    assert lengths
    assert expected == pytest.approx(0.5 / n, rel=1e-7, abs=1e-18)
    # One positive drawn uniformly. All tables induce the same MI for equal row totals.
    table = np.array([[n // 2, 0], [n // 2 - 1, 1]], dtype=np.int64)
    exact = (
        np.log(2.0) + (n // 2 - 1) * np.log1p(-1 / (n - 1)) + (n // 2) * np.log1p(1 / (n - 1))
    ) / n
    assert information.expected(table[None, None])[0] == pytest.approx(exact, rel=1e-7, abs=1e-18)
