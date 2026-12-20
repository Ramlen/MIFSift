"""Objective direction and row alignment through tuning and locked validation."""

import numpy as np
import pandas as pd
import pytest

from mifsift import Config, quick_select, recommend


def sample():
    rng = np.random.default_rng(216)
    n = 2400
    y = rng.binomial(1, 0.2, n)
    return pd.DataFrame(
        dict(x=y + rng.normal(0, 0.18, n), label=y, cost=1 + np.arange(n)),
        index=3 * np.arange(n) + 10,
    )


def checked_metric(df, *, maximize):
    labels = df.label.to_numpy()
    calls = []

    def weighted_brier(y_true, y_score, *, amount):
        assert y_true.ndim == y_score.ndim == amount.ndim == 1
        np.testing.assert_array_equal(y_true, labels[amount - 1])
        assert ((y_score >= 0) & (y_score <= 1)).all()
        calls.append((amount - 1, y_score.copy()))
        loss = np.average((y_true - y_score) ** 2, weights=amount)
        return -loss if maximize else loss

    return weighted_brier, calls


@pytest.mark.parametrize("as_column", [True, False])
def test_quick_custom_context_after_sampling_and_block_deletion(as_column):
    df = sample()
    fn, calls = checked_metric(df, maximize=True)
    result = quick_select(
        df if as_column else df.drop(columns="cost"),
        "label",
        metric=fn,
        greater_is_better=True,
        metric_data={"amount": "cost" if as_column else df.cost.to_numpy()},
        max_rows=1200,
        baseline=np.full(len(df), -4.0),
        top_k=1,
        budget=1,
        device="cpu",
        return_report=True,
    )
    row = result.audit.iloc[0]
    assert result.confirmed_features == ["x"]
    assert result.ranking.feature.tolist() == ["x"]
    assert row.metric == "custom" and row.metric_name == "weighted_brier"
    assert row.gain == pytest.approx(row.score - row.baseline)
    assert row.gain_vs_frozen == pytest.approx(row.score - row.frozen_score)
    assert row.quick_blocks == 10 and row.n_used == 1200
    # Compare both paired uncertainties with a direct recalculation using
    # the complete audit predictions, independently of the block callbacks.
    audit_calls = [(ids, p) for ids, p in calls if len(ids) == row.n_scored and ids.min() >= 1920]
    assert len(audit_calls) == 3
    (ids, base), (_, actual), (_, frozen) = audit_calls
    y = df.label.to_numpy()[ids]
    for ref, se in ((base, row.gain_block_se), (frozen, row.gain_vs_frozen_block_se)):
        diff = (y - ref) ** 2 - (y - actual) ** 2
        changes = [
            np.average(np.delete(diff, b), weights=np.delete(ids + 1, b))
            for b in np.array_split(np.arange(len(y)), 10)
        ]
        assert se == pytest.approx(3 * np.std(changes))


@pytest.mark.parametrize("strategy", ["search", "tournament", "conditional_tournament"])
def test_minimize_custom_on_gapped_windows_and_frozen_baseline(strategy):
    df = sample()
    fn, calls = checked_metric(df, maximize=False)
    parts = np.arange(60, 1100), np.arange(1200, 1750), np.arange(1900, 2300)
    result = recommend(
        df,
        "label",
        strategy=strategy,
        method="mi",
        p_value=strategy == "search",
        n_bootstrap=49,
        final_metric=fn,
        greater_is_better=False,
        metric_data={"amount": df.cost.to_numpy()},
        features=["x"],
        split=parts,
        baseline=np.full(len(df), -4.0),
        top_k=1,
        final_model="boost",
        device="cpu",
    )
    assert result.confirmed_features == ["x"]
    assert all(np.isin(ids, np.concatenate(parts[1:])).all() for ids, _ in calls)
    assert result.overview.metric.eq("custom").all()
    for table in result.overview, result.audit:
        assert not table.greater_is_better.any()
        np.testing.assert_allclose(table.gain, table.baseline - table.score)
    audit = result.audit.iloc[0]
    assert audit.gain_vs_frozen == pytest.approx(audit.frozen_score - audit.score)
    if strategy == "search":
        assert audit.resamples == 49 and 0 <= audit.p_value <= 1
        assert audit.ci_low > 0 and audit.ci_low < audit.ci_high
    if strategy == "conditional_tournament":
        trace = result.search
        assert trace.window.nunique() > 1
        best = np.minimum(trace.refitted_baseline, trace.frozen_score)
        np.testing.assert_allclose(trace.baseline, best)
        np.testing.assert_allclose(trace.gain, best - trace.score)


def test_encoder_custom_context_stays_inside_training_sample():
    df = sample()
    df["merchant"] = np.where(df.x > 0.6, "high", "low")
    fn, calls = checked_metric(df, maximize=True)
    result = recommend(
        df,
        "label",
        features=["merchant"],
        metric_data={"amount": "cost"},
        method="mi",
        config=Config(cat_encoding="auto", cat_metric=fn),
        split=(np.arange(60, 1100), np.arange(1200, 1750), np.arange(1900, 2300)),
        top_k=1,
        final_model="boost",
        device="cpu",
    )
    assert result.confirmed_features == ["merchant"]
    assert calls and all(ids.max() < 1750 for ids, _ in calls)


@pytest.mark.parametrize(
    "metric", ["ap", "logloss", "roc_auc", "pr_auc", "precision_at_k", "recall_at_fpr"]
)
def test_quick_uses_requested_metric_in_each_stage(metric):
    result = quick_select(
        sample(), "label", ["x"], metric=metric, budget=1, device="cpu", return_report=True
    )
    assert result.confirmed_features == ["x"]
    for table in result.overview, result.audit:
        assert table.metric.eq(metric).all()
        sign = -1 if metric == "logloss" else 1
        np.testing.assert_allclose(table.gain, sign * (table.score - table.baseline))
    row = result.overview.iloc[0]
    assert np.dot(row.window_gains, row.window_weights) == pytest.approx(row.gain)


def test_quick_skips_invalid_complements_before_calling_custom_metric():
    df = sample()
    audit = np.arange(1920, len(df))
    df.iloc[audit, df.columns.get_loc("label")] = 0
    df.iloc[audit, df.columns.get_loc("x")] = 0.0
    df.iloc[1920, :2] = 1

    def accuracy(y_true, y_score):
        assert len(np.unique(y_true)) == 2
        return np.mean(y_true == (y_score > 0.5))

    result = quick_select(
        df,
        "label",
        ["x"],
        metric=accuracy,
        budget=1,
        device="cpu",
        return_report=True,
        on_failure="reject",
    )
    assert result.audit.quick_reason.item() == "insufficient_blocks"
    assert result.selected_features == ["x"] and result.features_to_add == []
