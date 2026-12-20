"""Custom utility, paired resampling and row-aligned metadata in predictive selectors."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from mifsift import Config, quick_select, recommend, select


def binary_data():
    rng = np.random.default_rng(42)
    n = 900
    y = rng.binomial(1, 0.18, n)
    x = pd.DataFrame(
        dict(
            signal=2.7 * y + rng.normal(0, 0.35, n),
            noise=rng.normal(size=n),
            amount=rng.uniform(3, 100, n),
            frozen=np.full(n, -1.5),
        ),
        index=3 * np.arange(n) + 10,
    )
    order = rng.permutation(n)
    return x, y, (order[:600], order[600:])


def weighted_cost(y_true, y_score, *, amount):
    assert y_true.ndim == y_score.ndim == amount.ndim == 1
    assert len(y_true) == len(y_score) == len(amount)
    return 1000 * np.average((y_true - y_score) ** 2, weights=amount)


def weighted_utility(y_true, y_score, *, amount):
    return -weighted_cost(y_true, y_score, amount=amount)


@pytest.mark.parametrize(
    "method", ["tree", "boost", "newton", "permutation", "catboost", "catboost_batch"]
)
def test_weighted_loss_direction_and_inference_across_models(method):
    if method.startswith("catboost"):
        pytest.importorskip("catboost")
    x, y, split = binary_data()
    labels = np.where(y, "fraud", "sale")
    opts = dict(
        positive_label="fraud",
        method=method,
        baseline="frozen",
        device="cpu",
        cv=[split],
        config=Config(iterations=12, repeats=3),
        p_value=True,
        n_bootstrap=39,
    )
    loss = select(
        x,
        labels,
        metric=weighted_cost,
        greater_is_better=False,
        metric_data={"amount": "amount"},
        **opts,
    )
    utility = select(
        x.drop(columns="amount"),
        labels,
        metric=weighted_utility,
        metric_data={"amount": x.amount.to_numpy()},
        **opts,
    )
    assert set(loss.feature) == {"signal", "noise"}
    assert loss.metric.eq("delta_custom").all() and loss.metric_name.eq("weighted_cost").all()
    assert not loss.greater_is_better.any() and utility.greater_is_better.all()
    assert loss.feature.tolist() == utility.feature.tolist() == ["signal", "noise"]
    assert loss.iloc[0].selected and loss.iloc[0].ci_low > 1
    assert loss.p_method.eq("paired_stratified_centered_bootstrap").all()
    assert loss.p_value.between(0, 1).all() and loss.q_value.between(0, 1).all()
    np.testing.assert_allclose(loss.score, loss.base_custom - loss.custom)
    np.testing.assert_allclose(loss.score, loss.delta_custom)
    np.testing.assert_allclose(loss.delta_logloss, loss.base_logloss - loss.logloss)
    np.testing.assert_allclose(loss.delta_ap, loss.ap - loss.base_ap)
    for key in ("score", "p_value", "q_value", "ci_low", "ci_high"):
        np.testing.assert_allclose(loss[key], utility[key])
    if method in ("catboost_batch", "permutation"):
        np.testing.assert_allclose(loss.batch_delta_custom, loss.original_custom - loss.custom)
        np.testing.assert_allclose(loss.batch_delta_ap, loss.ap - loss.original_ap)
        np.testing.assert_allclose(loss.batch_delta_logloss, loss.original_logloss - loss.logloss)
        assert loss.batch_delta_custom.gt(1).all()


@pytest.mark.parametrize("method", ["boost", "permutation"])
def test_custom_point_estimate_and_bootstrap_match_independent_sklearn(method):
    x, y, (tr, va) = binary_data()
    cfg = Config(iterations=12, repeats=3)
    amount = x.amount.to_numpy()[va]
    feature = x[["signal"]].to_numpy(dtype=np.float32)
    row = select(
        x,
        y,
        features=["signal"],
        method=method,
        device="cpu",
        cv=[(tr, va)],
        config=cfg,
        metric=weighted_cost,
        greater_is_better=False,
        metric_data={"amount": "amount"},
        p_value=True,
        n_bootstrap=59,
    ).iloc[0]
    clf = HistGradientBoostingClassifier(
        max_depth=3,
        max_iter=12,
        learning_rate=0.12,
        l2_regularization=5.0,
        min_samples_leaf=20,
        early_stopping=False,
        random_state=42,
        categorical_features=[False],
    )
    with threadpool_limits(limits=2):
        clf.fit(feature[tr], y[tr])
        scores = clf.predict_proba(feature[va])[:, 1]
        prior = np.full(len(va), y[tr].mean())
        before = [prior]
        if method == "permutation":
            rng = np.random.default_rng(42)
            before = [clf.predict_proba(feature[rng.permutation(va)])[:, 1] for _ in range(3)]

    def cost(p, idx):
        return weighted_cost(y[va][idx], p[idx], amount=amount[idx])

    def change(idx):
        # A nonlinear metric must be evaluated separately for each permutation.
        return np.mean([cost(p, idx) for p in before]) - cost(scores, idx)

    all_rows = np.arange(len(va))
    expected = change(all_rows)
    assert row.custom == pytest.approx(cost(scores, all_rows))
    assert row.score == pytest.approx(expected)
    if method == "permutation":
        assert row.original_custom == pytest.approx(cost(prior, all_rows))
        assert row.base_custom != pytest.approx(cost(np.mean(before, axis=0), all_rows))
    rng = np.random.default_rng(42 + int(va[0]))
    strata = [np.flatnonzero(y[va] == j) for j in (0, 1)]
    draws = np.array(
        [change(np.concatenate([rng.choice(ids, len(ids)) for ids in strata])) for _ in range(59)]
    )
    bounds = 2 * expected - np.quantile(draws, [0.975, 0.025])
    np.testing.assert_allclose([row.ci_low, row.ci_high], bounds)
    assert row.p_value == pytest.approx((1 + np.sum(draws - expected >= expected - 1e-12)) / 60)


def test_custom_and_builtin_metrics_share_newton_predictions_without_changing_directions():
    x, y, split = binary_data()
    opts = dict(
        features=["signal", "noise"],
        cv=[split],
        device="cpu",
        p_value=True,
        n_bootstrap=29,
        config=Config(extra_metrics=False),
    )
    both = select(
        x,
        y,
        method=["newton", "ap", "roc_auc"],
        metric=weighted_cost,
        greater_is_better=False,
        metric_data={"amount": "amount"},
        **opts,
    )
    fixed = select(x, y, method=["ap", "roc_auc"], **opts)
    for method in ("ap", "roc_auc"):
        mixed = both[both.method == method].set_index("feature")
        reference = fixed[fixed.method == method].set_index("feature")
        assert mixed.metric.eq("delta_" + method).all()
        fields = ["custom", "base_custom", "delta_custom", "metric_name", "greater_is_better"]
        assert mixed[fields].isna().all().all()
        for key in ("score", "p_value", "q_value", "ci_low", "ci_high"):
            np.testing.assert_allclose(mixed[key], reference[key])
    newton = both[both.method == "newton"]
    np.testing.assert_allclose(newton.score, newton.base_custom - newton.custom)


def test_fixed_newton_rankings_do_not_evaluate_the_boost_callback():
    x, y, split = binary_data()
    calls = []

    def squared_error(y_true, y_score):
        calls.append(len(y_true))
        return np.mean((y_true - y_score) ** 2)

    result = select(
        x,
        y,
        features=["signal"],
        method=["boost", "ap"],
        cv=[split],
        metric=squared_error,
        greater_is_better=False,
        device="cpu",
    ).set_index("method")
    assert calls == [len(split[1]), len(split[1])]
    assert result.loc["boost", "metric_name"] == "squared_error"
    assert np.isnan(result.loc["ap", "custom"])


@pytest.mark.parametrize("mode", ["quick", "recommend"])
def test_audit_uses_paired_custom_scores_in_original_units(mode):
    x, y, _ = binary_data()
    options = dict(
        features=["signal"],
        baseline="frozen",
        metric_data={"amount": "amount"},
        greater_is_better=False,
        device="cpu",
        p_value=True,
        n_bootstrap=29,
        top_k=1,
    )
    if mode == "quick":
        result = quick_select(
            x,
            y,
            metric=weighted_cost,
            strategy="tournament",
            budget=1,
            return_report=True,
            **options,
        )
    else:
        result = recommend(
            x,
            y,
            method="mi",
            final_metric=weighted_cost,
            final_model="boost",
            **options,
        )
    row = result.audit.iloc[0]
    assert row.metric_name == "weighted_cost" and not row.greater_is_better
    assert row.gain == pytest.approx(row.baseline - row.score)
    assert row.gain_vs_frozen == pytest.approx(row.frozen_score - row.score)
    assert row.ci_low > 1 and row.ci_high > row.ci_low
    assert row.p_method == "paired_stratified_centered_bootstrap"
    assert row.q_value == row.p_value


@pytest.mark.parametrize("method", ["tree", "boost", "permutation"])
def test_multiclass_group_draws_keep_metadata_and_skip_missing_labels(method):
    groups = np.repeat(np.arange(12), 30)
    y = groups % 3
    amount = (np.arange(len(y)) + 1) * 3 + y
    x = y[:, None] + np.random.default_rng(17).normal(0, 0.02, (len(y), 1))
    tr, va = np.flatnonzero(groups < 6), np.flatnonzero(groups >= 6)

    def reward(y_true, y_score, *, amount):
        assert y_score.shape == (len(y_true), 3)
        np.testing.assert_array_equal(np.unique(y_true), [0, 1, 2])
        np.testing.assert_array_equal(amount % 3, y_true)
        np.testing.assert_allclose(y_score.sum(axis=1), 1)
        return 1000 * np.average(y_score[np.arange(len(y_true)), y_true], weights=amount)

    row = select(
        x,
        y,
        groups=groups,
        cv=[(tr, va)],
        method=method,
        metric=reward,
        metric_data={"amount": amount},
        device="cpu",
        p_value=True,
        n_bootstrap=99,
        config=Config(iterations=8, repeats=2),
    ).iloc[0]
    draws = np.random.default_rng(42).integers(6, size=(99, 6))
    expected = sum(len(np.unique(ids % 3)) == 3 for ids in draws)
    assert row.resamples == expected < 99
    assert row.p_method == "paired_cluster_centered_bootstrap"
    assert row.ci_high >= row.ci_low > 1
    assert row.score == pytest.approx(row.custom - row.base_custom)


def test_repeated_validation_uses_synchronized_resampling():
    x, y, split = binary_data()
    opts = dict(
        features=["signal"],
        method="tree",
        metric=weighted_cost,
        greater_is_better=False,
        metric_data={"amount": "amount"},
        p_value=True,
        n_bootstrap=49,
        device="cpu",
    )
    repeated = select(x, y, cv=[split, split], **opts).iloc[0]
    single = select(x, y, groups=np.arange(len(y)), cv=[split], **opts).iloc[0]
    assert repeated.n_scored == 2 * single.n_scored
    assert repeated.p_method == single.p_method == "paired_cluster_centered_bootstrap"
    for key in ("score", "ci_low", "ci_high", "p_value", "q_value"):
        assert repeated[key] == pytest.approx(single[key])
