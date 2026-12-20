"""Cost-constrained search and the independent recommendation audit."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from mifsift import Config, recommend
from mifsift.cost_search import CostModel, cost_search

STRATEGIES = ("stochastic", "pareto")


def test_shared_resources_paid_once_prepaid_and_decimal_budget():
    model = CostModel(
        ["x", "y"],
        conditional=["old"],
        costs={"x": 0.1, "y": 0, "old": 40},
        resources={"x": ["a", "b"], "y": ["b", "b"], "old": "a"},
        resource_costs={"a": 10, "b": 0.2},
        max_cost=0.3,
    )
    assert model.cost(()) == 0
    assert model.cost(["x"]) == model.cost(["x", "y"]) == 0.3
    assert model.cost(["y"]) == 0.2
    assert model.feasible(["y", "x"])
    result = cost_search(["y"], len, strategy="pareto", top_k=4, pricing=model)
    assert result.features == ("y",)
    assert result.best.cost == 0.2
    with pytest.raises(ValueError, match="pricing"):
        cost_search(["y"], len, strategy="pareto", top_k=4, pricing=model, max_cost=0.4)
    with pytest.raises(ValueError, match="Unknown"):
        model.cost(["old"])


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_budget_calls_reproducible_canonical_no_overdraft(strategy):
    names = [*range(13), "last"]
    model = CostModel(
        names,
        costs={c: 3 if c == 0 else 1 for c in names},
        resources={4: "a", 10: "a"},
        resource_costs={"a": 0.25},
        max_cost=2.5,
    )
    calls = []

    def score(subset):
        assert 0 not in subset and model.feasible(subset)
        assert list(subset) == sorted(subset, key=names.index)
        calls.append(subset)
        return len(subset) - 4

    kw = dict(strategy=strategy, pricing=model, top_k=2, search_budget=7, random_state=99)
    result = cost_search(names, score, **kw)
    assert calls[0] == () and len(calls) == len(set(calls)) == len(result.trials) == 8
    assert result == cost_search(names, lambda s: len(s) - 4, **kw)
    assert result.best.score == -2
    assert result.best.cost == 2
    assert result.best in result.frontier


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_free_options_empty_pool_and_no_signal(strategy):
    def run(candidates, score, **options):
        return cost_search(candidates, score, strategy=strategy, top_k=3, **options)

    assert run([], len).features == ()
    assert run(["costly"], len, max_cost=0).features == ()
    assert run(["free"], len, costs={"free": 0}, max_cost=0).features == ("free",)
    assert run(["a", "b"], lambda subset: -len(subset)).features == ()
    assert run(["a", "b"], lambda subset: 0).features == ()
    assert len(run(["a", "b"], len, search_budget=1).trials) == 2


def test_pareto_recovers_hidden_pair_and_exact_frontier_on_small_problem():
    candidates = (0, 1, 2, 3, 4)
    pricing = CostModel(candidates, costs={0: 3, 1: 2, 2: 1, 3: 1, 4: 1}, max_cost=3)

    def score(subset):
        return 1 * (0 in subset) + 2 * (1 in subset) + 6 * ({3, 4} <= set(subset))

    result = cost_search(candidates, score, strategy="pareto", pricing=pricing, top_k=3)
    assert result.features == (3, 4)
    expected = {s for k in range(4) for s in combinations(candidates, k) if pricing.feasible(s)}
    assert {t.features for t in result.trials} == expected
    assert [t.features for t in result.frontier] == [(), (3, 4)]
    assert any(t.action in ("crossover", "mutation") for t in result.trials)


def test_stochastic_path_uses_marginal_shared_cost():
    result = cost_search(
        ["x", "y", "z"],
        lambda s: sum({"x": 4, "y": 5, "z": 9}[v] for v in s),
        strategy="stochastic",
        top_k=2,
        costs={"x": 0, "y": 0, "z": 5},
        resources={"x": "shared", "y": "shared"},
        resource_costs={"shared": 2},
        max_cost=5,
    )
    assert result.features == ("x", "y") and result.best.cost == 2
    assert all("y" in t.features for t in result.trials if len(t.features) > 1)


@pytest.mark.parametrize(
    "bad",
    [
        dict(strategy="invalid"),
        dict(top_k=False),
        dict(search_budget=0),
        dict(search_budget=1.2),
        dict(candidates=["x", "x"]),
        dict(candidates={"x"}),
        dict(conditional=["x"]),
        dict(costs={"x": False}),
        dict(costs={"x": np.nan}),
        dict(costs={"x": -1}),
        dict(costs={}),
        dict(costs=[0]),
        dict(costs={"x": 1, "typo": 2}),
        dict(max_cost=np.inf),
        dict(max_cost=True),
        dict(max_cost=-1),
        dict(resources={"x": "missing"}),
        dict(resources={"typo": []}),
        dict(resources={"x": None}),
        dict(resource_costs={"extra": 10}),
        dict(resource_costs={"r": -1}, resources={"x": ["r"]}),
        dict(score=lambda s: np.nan),
        dict(score=lambda s: True),
        dict(score=lambda s: [0]),
    ],
)
def test_bad_parameters(bad):
    opts = dict(strategy="pareto", top_k=2, candidates=["x"], score=len)
    with pytest.raises(ValueError):
        cost_search(**{**opts, **bad})


def trial():
    rng = np.random.default_rng(111)
    a, b, c, d, e = rng.normal(size=(5, 900))
    y = rng.binomial(1, expit(1.2 * a + 2.1 * b - 0.5 * d - 1.6))
    return pd.DataFrame(dict(a=a, b=b, c=c, d=d, e=e, clone=b)), y


KW = dict(
    final_model="boost",
    device="cpu",
    cv=2,
    method=["mi", "raw_ap"],
    top_k=2,
    split=np.split(np.arange(900), [540, 720]),
    config=Config(iterations=8),
    on_failure="reject",
)
PRICES = dict(
    costs=dict(a=1, b=6, c=2, e=2, clone=1),
    resources={"a": "profile", "clone": "profile"},
    resource_costs={"profile": 3},
    max_cost=5,
    search_budget=9,
)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_audit_blind_to_last_period_cheap_copy_and_resource_reuse(strategy):
    x, y = trial()

    def run():
        return recommend(x, y, conditional=["d"], strategy=strategy, **KW, **PRICES)

    result = run()
    assert set(result.confirmed_features) == {"a", "clone"}
    row = result.audit.iloc[0]
    assert row.cost == row.max_cost == 5
    assert row.search_evaluations <= row.search_budget == 9
    assert row.n_subsets_evaluated >= row.search_evaluations + 1
    assert result.ranking.set_index("feature").loc["b", "decision"] == "over_budget"
    assert result.search.cost.le(5).all() and result.overview.cost.le(5).all()
    assert result.search.search_trial.sum() == row.search_evaluations + 1
    assert result.search.loc[result.search.pareto, "penalized_gain"].max() == pytest.approx(
        result.overview.iloc[0].penalized_gain
    )
    x.loc[720:, "clone"] = 0
    y[720:] = 1 - y[720:]
    changed = run()
    assert changed.selected_features == result.selected_features
    for table in ("report", "overview", "ranking", "search"):
        pd.testing.assert_frame_equal(getattr(result, table), getattr(changed, table))
    assert changed.audit.iloc[0].gain != row.gain


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_empty_budget_and_no_illegal_fallback(strategy):
    x, y = trial()
    options = {**KW, "on_failure": "warn"}
    r = recommend(x, y, strategy=strategy, max_cost=0, **options)
    assert not r.selected_features and not r.features_to_add
    assert r.audit.iloc[0].search_evaluations == 0 and r.audit.iloc[0].cost == 0
    assert r.ranking.decision.eq("over_budget").all()
    assert r.search.cost.eq(0).all() and not r.audit.iloc[0].fallback


def test_custom_minimization_frozen_logit_and_bootstrap(capsys):
    x, y = trial()

    def brier(y_true, y_score):
        return np.mean((y_true - y_score) ** 2)

    r = recommend(
        x,
        y,
        baseline=-1.6 - 0.5 * x.d.to_numpy(),
        conditional=["d"],
        strategy="pareto",
        final_metric=brier,
        greater_is_better=False,
        p_value=True,
        n_bootstrap=29,
        **KW,
        **PRICES,
    )
    assert "p-value" in capsys.readouterr().out
    row = r.audit.iloc[0]
    assert row.metric == "custom" and row.metric_name == "brier"
    assert 0 < row.p_value <= 1 and row.baseline - row.score == pytest.approx(row.gain)
    assert row.cost <= 5 and "clone" in r.selected_features
    assert r.search.metric_name.eq("brier").all()
    assert r.search.iloc[0].score - r.search.iloc[-1].score == pytest.approx(r.search.iloc[-1].gain)


def test_invalid_combinations_and_backward_threshold():
    x, y = trial()
    with pytest.raises(ValueError, match="strategy"):
        recommend(x, y, max_cost=3, **KW)
    with pytest.raises(ValueError, match="tournament"):
        recommend(x, y, strategy="pareto", elimination=True, **KW)
    with pytest.raises(ValueError, match="costs"):
        recommend(x, y, strategy="pareto", costs={"a": 2}, **KW)
    with pytest.raises(ValueError, match="search_budget"):
        recommend(x, y, strategy="stochastic", search_budget=True, **KW)
    r = recommend(x, y, strategy="pareto", min_gain=2, **KW)
    assert not r.selected_features and r.audit.iloc[0].cost == 0
    stable = recommend(x, y, strategy="stochastic", stability=1e3, **KW)
    assert not stable.selected_features and "unstable" in set(stable.ranking.decision)
