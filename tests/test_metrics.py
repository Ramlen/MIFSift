import numpy as np
import pandas as pd
import pytest
from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from mifsift import Config, select
from mifsift.metrics import ranking


@pytest.mark.parametrize("ties", [True, False])
def test_ranking_matches_sklearn(ties):
    rng = np.random.default_rng(945)
    y = rng.binomial(1, 0.025, 5000)
    x = rng.normal(size=len(y)) + 1.1 * y
    if ties:
        x = x.round(1)
    cfg = Config(alert_fraction=0.03, max_fpr=0.02)
    r = ranking(y, x, cfg)
    p, rc, _ = precision_recall_curve(y, x)
    fpr, tpr, _ = roc_curve(y, x, drop_intermediate=False)
    assert np.isclose(r["roc_auc"], roc_auc_score(y, x))
    assert np.isclose(r["ap"], average_precision_score(y, x))
    assert np.isclose(r["pr_auc"], auc(rc, p))
    assert np.isclose(r["recall_at_fpr"], tpr[fpr <= cfg.max_fpr].max())
    if not ties:
        assert np.isclose(r["precision_at_k"], y[np.argsort(-x)[:150]].mean())


def test_constant_score_ties():
    y = np.r_[np.ones(7), np.zeros(993)]
    cfg = Config()
    r = ranking(y, np.ones(1000), cfg)
    assert r["roc_auc"] == 0.5
    assert np.isclose(r["precision_at_k"], 0.007)
    assert np.isclose(r["ap"], 0.007)
    assert np.isclose(r["pr_auc"], 0.5035)
    assert r["recall_at_fpr"] == 0


def test_raw_direction_and_signed_correlations():
    rng = np.random.default_rng(35)
    x = rng.normal(size=200)
    y = (x < -0.65).astype(int)
    row = select(x[:, None], y, method="stats", device="cpu").iloc[0]
    assert np.isclose(row.pearson, pearsonr(x, y).statistic)
    assert np.isclose(row.spearman, spearmanr(x, y).statistic)
    assert np.isclose(row.kendall, kendalltau(x, y).statistic)
    assert row.raw_roc_auc == 0 and row.pearson < 0
    out = select(x[:, None], y, method="roc_auc", device="cpu")
    assert out.iloc[0].roc_auc > 0.94


def test_positive_label_and_ap_alias():
    x = np.arange(100)
    y = np.where(x < 9, "fraud", "normal")
    t = select(x[:, None], y, method="apr", positive_label="fraud", device="cpu")
    assert t.iloc[0].method == "ap" and np.isclose(t.iloc[0].prevalence, 0.09)
    assert np.isclose(t.iloc[0].score, t.iloc[0].ap - t.iloc[0].base_ap)


def test_train_only_bins_under_distribution_shift():
    # A new nominal level encountered only during validation cannot predict its own label.
    y = np.array([0, 1] * 100)
    df = pd.DataFrame({"c": ["a", "b"] * 50 + ["x", "y"] * 50})
    t = select(
        df,
        y,
        method=["newton", "ap", "tree"],
        cv=[(np.arange(100), np.arange(100, 200))],
        device="cpu",
    )
    assert abs(t[t.method == "ap"].iloc[0].score) < 1e-14
    assert not t.selected.any()


def test_metric_choice_and_fold_threshold():
    y = np.array([0, 1] * 150)
    t = select(
        y[:, None],
        y,
        method=["newton", "ap", "tree"],
        metric="ap",
        min_positive_folds=3,
        cv=2,
        device="cpu",
    )
    np.testing.assert_allclose(t.score, 0.5)
    assert t.reason.eq("unstable").all()


def test_damping_gives_nonpositive_training_change_even_for_rare_events():
    from scipy.special import expit

    from mifsift.models import _damped_step

    rng = np.random.default_rng(108)
    for shift in (-12.0, -8.0, 0.0, 5.0):
        margin = rng.normal(size=500) + shift
        y = rng.binomial(1, 0.03, len(margin))
        p = expit(margin)
        ridge = 0.2
        step = _damped_step((y - p).sum(), (p * (1 - p)).sum(), ridge)

        def loss(u, margin=margin, y=y, ridge=ridge):
            return (np.logaddexp(0.0, margin + u) - y * (margin + u)).sum() + 0.5 * ridge * u * u

        assert loss(step) <= loss(0.0) + 1e-10


def test_skip_sorting_in_logloss_only_mode():
    y = np.tile([0, 1], 100)
    a = select(y[:, None], y, method=["newton", "tree"], device="cpu")
    b = select(
        y[:, None], y, method=["newton", "tree"], config=Config(extra_metrics=False), device="cpu"
    )
    assert "ap" in a and "ap" not in b
    np.testing.assert_allclose(a.score, b.score)
