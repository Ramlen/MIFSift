"""Search invariants independent of how atoms are packed and scores computed."""

from itertools import combinations

import numpy as np
import pytest

from mifsift.rule_search import search

STRATEGIES = ("beam", "rit", "mcts", "hybrid")


def run(strategy, groups, evaluate, draw=None, *, budget=49, depth=3, width=8, seed=7):
    return search(
        np.asarray(groups),
        evaluate,
        draw,
        strategy=strategy,
        budget=budget,
        max_depth=depth,
        beam_width=width,
        random_state=seed,
    )


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("budget", [1, 10, 123])
def test_shared_budget_distinct_fields_unique_calls_and_replay(strategy, budget):
    groups = np.repeat(np.arange(16) * 7 - 50, 3)

    def simulate():
        seen = {}

        def evaluate(key):
            assert 0 < len(key) <= 3 and tuple(sorted(key)) == key
            assert len({groups[i] for i in key}) == len(key)
            assert key not in seen and len(seen) < budget
            assert not any(
                seen.get(part) == -np.inf
                for length in range(1, len(key))
                for part in combinations(key, length)
            )
            seen[key] = -np.inf if any(i < 6 for i in key) else sum(key) - 70
            return seen[key]

        result = run(
            strategy,
            groups,
            evaluate,
            lambda rng: np.flatnonzero(rng.random(len(groups)) < 0.6),
            budget=budget,
        )
        assert len(result) == budget
        assert list(result.items()) == list(seen.items())
        return list(result.items())

    assert simulate() == simulate()


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_empty_domain_single_source_and_tiny_budget(strategy):
    def draw(rng):
        return np.arange(64)

    assert not run(strategy, [], len, draw)
    assert not run(strategy, range(64), len, draw, budget=0)
    assert all(len(key) == 1 for key in run(strategy, np.zeros(64), len, draw))
    # Even when one call is affordable, the first column has no fixed priority.
    starts = {next(iter(run(strategy, range(64), len, draw, budget=1, seed=i))) for i in range(8)}
    assert len(starts) > 1


@pytest.mark.parametrize("strategy", ("beam", "mcts", "hybrid"))
def test_small_domain_exhausted_and_negative_prefixes_can_win(strategy):
    groups = [2, 2, 4, 7]
    keys = {
        key
        for size in (1, 2, 3)
        for key in combinations(range(4), size)
        if len(set(groups[i] for i in key)) == size
    }

    def score(key):
        return 81 if key == (1, 2, 3) else -len(key)

    result = run(strategy, groups, score, lambda rng: np.arange(4), budget=1000)
    assert result.keys() == keys
    assert max(result, key=result.get) == (1, 2, 3)


def test_rit_intersects_positive_rows_before_scoring():
    rows = iter([np.array([0, 3, 5]), np.array([3, 4, 5])])
    result = run("rit", range(6), len, lambda rng: next(rows), budget=1)
    assert result == {(3, 5): 2}


def test_sparse_intersections_stop_and_hybrid_uses_unused_calls():
    calls = 0

    def draw(rng):
        nonlocal calls
        calls += 1
        assert calls < 500
        return np.array([], dtype=int)

    assert not run("rit", range(12), len, draw, budget=10000)
    assert len(run("hybrid", range(12), len, draw, budget=10)) == 10


def test_hybrid_reuses_rit_and_prioritizes_its_best_atoms():
    def draw(rng):
        return np.array([94, 97])

    result = run("hybrid", range(100), len, draw, depth=2, budget=10)
    assert set(list(result)[:3]) == {(94,), (97,), (94, 97)}
    assert len(result) == 10
    assert set(list(result)[3]) & {94, 97}


def test_hybrid_reserves_evaluations_for_tree_search():
    def draw(rng):
        return np.arange(50)

    initial = run("rit", range(100), len, draw, budget=4)
    result = run("hybrid", range(100), len, draw, budget=10)
    assert list(result)[:4] == list(initial)
    assert len(result) == 10 and any(max(k) >= 50 for k in result)


def test_uct_uses_rollouts_and_reacts_to_reward_independently_of_units():
    flat = run("mcts", range(128), lambda key: 0, depth=2, budget=200)
    first, completion = list(flat)[:2]
    assert len(first) == 1 and len(completion) == 2 and first[0] in completion

    def rewarded(scale):
        def score(key):
            return scale if first[0] in key and len(key) == 2 else -scale

        return run("mcts", range(128), score, depth=2, budget=200)

    small = rewarded(2**-10)
    assert list(small) == list(rewarded(2**15))
    assert sum(first[0] in k for k in small) > sum(first[0] in k for k in flat)


def test_invalid_strategy():
    with pytest.raises(ValueError, match="strategy"):
        run("missing", [0], len)
