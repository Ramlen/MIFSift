"""Production dependencies must agree with the exact selected temporal recipes."""

import pickle
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

import mifsift as ms
from mifsift.auto_generators import inputs_for, proposals, retain_recipes
from mifsift.pricing import ProductionPrices


def _cases():
    n = 1750
    rng = np.random.default_rng(42)
    x = pd.DataFrame(
        dict(
            person=np.arange(n) % 5,
            at=pd.date_range("2020", periods=n, freq="min"),
            x=rng.normal(size=n),
            z=rng.normal(size=n),
            channel=rng.choice(["a", "b"], n),
            extra=rng.choice(["cat", "dog", "fox"], n),
            device=rng.integers(27, size=n),
            merchant=rng.integers(300, size=n),
        )
    )
    y = (
        x.x.shift(5).fillna(0) + 0.7 * (x.channel.shift(5) == "a") + rng.normal(size=n) > 0.9
    ).astype("int8")
    schema = dict(
        entity="person",
        time="at",
        events=["channel", "extra"],
        values=["x", "z"],
        sequences=[],
        symbols=[],
        links=["device", "merchant"],
    )
    return x, y, schema


@pytest.mark.parametrize(
    "stage,family",
    [
        ("light", "windows"),
        ("light", "degrees"),
        ("medium", "paths"),
        ("medium", "intervals_and_patterns"),
        ("heavy", "gapped"),
        ("heavy", "segments"),
        ("heavy", "states"),
    ],
)
def test_replay_needs_only_selected_fields_including_compound_recipes(stage, family):
    x, y, schema = _cases()
    gen = next(g for g in proposals(stage, schema, [], True) if g.family == family)
    rows = 1250
    train = x.iloc[:rows].loc[:, list(gen.columns)]
    later = x.iloc[rows:]
    gen.operator.fit(train, y.iloc[:rows])
    original = gen.run(later, train)
    assert len(original.columns) >= 1
    seen_segment = False
    for name in original:
        cloned = deepcopy(gen)
        field = family + "__" + name
        deps = inputs_for(field, cloned)
        assert set(deps) < set(gen.columns) and {"person", "at"} <= set(deps)
        if family == "segments" and ("__same_" in name or "__by_" in name):
            assert set(deps).intersection(("channel", "extra"))
            seen_segment = True
        policy = ms.OperatingPolicy(
            0.05, 0, feature_costs=dict.fromkeys(deps, 0.01), generation_cost=0.03
        )
        pricing = ProductionPrices(policy, x.columns, {field: family}, {family: cloned}, {})
        assert pricing.quote([field]) == pytest.approx(0.01 * len(set(deps)) + 0.03)
        required = list(retain_recipes(cloned, [field]))
        assert set(required) == set(deps)
        loaded = pickle.loads(pickle.dumps(cloned))
        assert loaded.operator.selected_features_ == [name]
        pd.testing.assert_frame_equal(
            loaded.run(later[required], train[required]),
            original[[name]],
            check_exact=False,
            atol=1e-12,
            rtol=1e-12,
        )
    if family == "segments":
        assert seen_segment


def test_auto_history_omits_unused_sources_even_at_a_tied_batch_boundary():
    x, y, schema = _cases()
    x["at"] = pd.date_range("2020", periods=len(x) // 2, freq="min").repeat(2)
    op = ms.auto_select(x.iloc[:1300], y.iloc[:1300], schema=schema, effort="light")
    assert set(op.required_features_) < set(x)
    assert "x" in op._history_fields_
    assert set(op._history_fields_) <= set(op.required_features_)
    later = x.iloc[1300:]
    expected = op.transform(later)
    replay = pd.concat(op.transform_batches(later[op.required_features_], batch_size=37))
    pd.testing.assert_frame_equal(expected, replay, check_exact=False)
