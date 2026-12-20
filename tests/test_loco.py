"""LOCO refits, paired inference and original-column semantics."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from mifsift import Config, select


def dataset():
    rng = np.random.default_rng(814)
    x = rng.normal(size=(1200, 4))
    y = (2 * x[:, 1] + x[:, 0] + x[:, 2] + rng.normal(size=len(x)) > 2.6).astype(int)
    return pd.DataFrame(x, columns=["old", "signal", "second", "noise"]), y


def predict(x, y, tr, va, cfg):
    """Independent sklearn fits, including the tree's shrinkage to the training prior."""
    with threadpool_limits(limits=2):
        prior = np.bincount(y[tr]) / len(tr)
        x = np.asarray(x, dtype=np.float32)
        if x.shape[1] == 0:
            return np.broadcast_to(prior, (len(va), len(prior)))
        if cfg.loco_model == "boost":
            clf = HistGradientBoostingClassifier(
                max_depth=cfg.depth,
                max_iter=cfg.iterations,
                learning_rate=cfg.learning_rate,
                l2_regularization=cfg.l2,
                min_samples_leaf=cfg.min_leaf,
                early_stopping=False,
                categorical_features=[False] * x.shape[1],
                random_state=42,
            ).fit(x[tr], y[tr])
            return clf.predict_proba(x[va])
        tree = DecisionTreeClassifier(
            criterion="log_loss",
            max_depth=cfg.depth,
            min_samples_leaf=cfg.min_leaf,
            random_state=42,
        ).fit(x[tr], y[tr])
        p = tree.predict_proba(x[va])
        counts = tree.tree_.n_node_samples[tree.apply(x[va])][:, None]
        return (p * counts + cfg.l2 * prior) / (counts + cfg.l2)


def losses(y, p):
    return -np.log(p[np.arange(len(y)), y].clip(1e-15, 1))


@pytest.mark.parametrize("kind", ["tree", "boost"])
def test_against_independent_refits_and_equal_fold_welch(kind):
    x, y = dataset()
    cv = [(np.arange(510), np.arange(550, 700)), (np.arange(720), np.arange(802, 1200))]
    cfg = Config(loco_model=kind, iterations=10)
    r = select(
        x, y, conditional=["old"], method="loco", config=cfg, cv=cv, device="cpu", p_value=True
    )
    assert r.loco_model.eq(kind).all() and r.conditioning.eq("fold_model").all()
    assert r.comparison.eq("leave_one_covariate_out").all()
    assert r.metric.eq("delta_logloss").all()
    assert r.p_method.iloc[0] == "paired_welch_folds"
    assert r.n_scored.eq(sum(len(v) for _, v in cv)).all()
    assert r.feature.iloc[0] == "signal"
    for row in r.itertuples():
        fold_values = []
        for tr, va in cv:
            full = predict(x, y, tr, va, cfg)
            reduced = predict(x.drop(columns=row.feature), y, tr, va, cfg)
            base = predict(x[["old"]], y, tr, va, cfg)
            original_loss = losses(y[va], base).mean()
            full_loss = losses(y[va], full)
            changes = losses(y[va], reduced) - full_loss
            ap = average_precision_score(y[va], full[:, 1]) - average_precision_score(
                y[va], reduced[:, 1]
            )
            fold_values.append(
                (changes.mean(), changes.var(ddof=1) / len(va), original_loss, full_loss.mean(), ap)
            )
        gains, variance, ref, full, ap = np.array(fold_values).T
        assert row.score == pytest.approx(gains.mean())
        assert row.fold_std == pytest.approx(gains.std(ddof=1))
        assert row.positive_folds == np.sum(gains > 1e-12)
        assert row.logloss == pytest.approx(full.mean())
        assert row.original_logloss == pytest.approx(ref.mean())
        assert row.batch_delta_logloss == pytest.approx(ref.mean() - full.mean())
        assert row.base_logloss == pytest.approx(gains.mean() + full.mean())
        assert row.delta_ap == pytest.approx(ap.mean())
        se = np.sqrt(variance.sum()) / len(cv)
        if se < 1e-14 and abs(row.score) < 1e-12:
            assert row.p_method == "no_difference"
            assert (row.p_value, row.ci_low, row.ci_high) == (1, 0, 0)
            continue
        degrees = variance.sum() ** 2 / sum(
            v**2 / (len(va) - 1) for v, (_, va) in zip(variance, cv)
        )
        assert row.std_error == pytest.approx(se)
        assert row.p_value == pytest.approx(stats.t.sf(gains.mean() / se, degrees))
        assert row.ci_low == pytest.approx(gains.mean() - stats.t.ppf(0.975, degrees) * se)


def test_onehot_and_missing_indicator_are_removed_as_whole_source_columns():
    x, y = dataset()
    tr, va = np.arange(800), np.arange(875, 1200)
    # A level confined to validation must not expand the training design.
    merchant = np.select([x.signal < -0.5, x.signal > 0.6], ["a", "b"], default="c")
    merchant[va[::7]] = "d"
    x["merchant"] = merchant
    x.loc[::11, "second"] = np.nan
    cfg = Config(loco_model="tree", cat_encoding="onehot")
    opts = dict(conditional=["old"], method="loco", cv=[(tr, va)], config=cfg, device="cpu")
    r = select(x, y, features=["noise", "merchant", "second"], **opts).set_index("feature")
    assert r.loc["merchant", "encoder"] == "onehot"
    assert r.loc["merchant", "encoded_columns"] == 3
    assert r.loc["second", "encoded_columns"] == 2
    for drop in ["merchant", "second"]:
        keep = [c for c in ("noise", "merchant", "second") if c != drop]
        refit = select(x, y, features=keep, **opts)
        np.testing.assert_allclose(r.loc[drop, "base_logloss"], refit.logloss)


@pytest.mark.parametrize("kind", ["tree", "boost"])
def test_single_candidate_uses_multiclass_training_prior(kind):
    rng = np.random.default_rng(23)
    y = rng.choice(3, size=900, p=[0.7, 0.1, 0.2])
    x = (y + rng.normal(0, 0.15, len(y)))[:, None]
    tr, va = np.arange(600), np.arange(700, 900)
    cfg = Config(loco_model=kind, iterations=9)
    row = select(x, y, method="loco", cv=[(tr, va)], config=cfg, device="cpu", p_value=True).iloc[0]
    prior = np.bincount(y[tr]) / len(tr)
    assert row.conditioning == "fold_prior"
    assert row.base_logloss == pytest.approx(-np.log(prior[y[va]]).mean())
    assert row.batch_delta_logloss == row.delta_logloss == row.score
    assert row.p_method == "paired_t" and row.score > 0
    assert "ap" not in row


def test_frozen_model_and_logit_are_equivalent_and_shared_with_permutation():
    x, y = dataset()
    model = LogisticRegression().fit(x[["old"]].iloc[:300], y[:300])
    logits = model.decision_function(x[["old"]])
    opts = dict(
        features=["signal", "second"],
        conditional=["old"],
        metric="ap",
        device="cpu",
        cv=[(np.arange(310, 850), np.arange(910, 1200))],
        config=Config(iterations=10),
    )
    ref = select(x, y, method="loco", baseline=model, **opts).set_index("feature")
    both = select(x, y, method=["loco", "permutation"], baseline=logits, **opts)
    result = both[both.method == "loco"].set_index("feature")
    assert result.conditioning.eq("external_calibrated").all()
    assert result.metric.eq("delta_ap").all()
    np.testing.assert_allclose(result.score, result.ap - result.base_ap)
    np.testing.assert_allclose(result.score, ref.score)
    for name in ("logloss", "original_logloss", "batch_delta_ap", "batch_delta_logloss"):
        np.testing.assert_allclose(both[name], ref[name].iloc[0])


def test_grouped_custom_utility_uses_paired_rows_and_preserves_family_direction():
    x, y = dataset()
    x["cost"] = np.arange(len(y)) + 1
    x.index = 3 * x.index + 5
    groups = np.arange(len(y)) // 5
    cv = [(np.arange(700), np.arange(750, 1000)), (np.arange(775), np.arange(850, 1200))]

    def cost(y_true, y_score, *, amount):
        np.testing.assert_array_equal(y_true, y[amount - 1])
        return np.average((y_true - y_score) ** 2, weights=amount)

    cfg = Config(loco_model="tree")
    result = select(
        x,
        y,
        method="loco",
        config=cfg,
        metric=cost,
        greater_is_better=False,
        metric_data={"amount": "cost"},
        cv=cv,
        groups=groups,
        p_value=True,
        n_bootstrap=49,
        device="cpu",
    )
    row = result.iloc[0]
    assert set(result.feature) == set(x.columns) - {"cost"}
    assert row.metric == "delta_custom" and row.metric_name == "cost"
    assert row.p_method == "paired_cluster_centered_bootstrap"
    assert row.score == pytest.approx(row.base_custom - row.custom)
    assert row.batch_delta_custom == pytest.approx(row.original_custom - row.custom)
    # The same global cluster multiplicities must be used for repeated rows across folds.
    units = np.unique(np.concatenate([groups[va] for _, va in cv]))
    rng = np.random.default_rng(42)
    freq = [
        np.bincount(rng.integers(len(units), size=len(units)), minlength=len(units))
        for _ in range(49)
    ]
    draws = []
    for tr, va in cv:
        full = predict(x.drop(columns="cost"), y, tr, va, cfg)[:, 1]
        reduced = predict(x.drop(columns=["cost", row.feature]), y, tr, va, cfg)[:, 1]
        gains = (y[va] - reduced) ** 2 - (y[va] - full) ** 2
        indexes = np.searchsorted(units, groups[va])
        draws.append([np.average(gains, weights=(va + 1) * f[indexes]) for f in freq])
    samples = np.mean(draws, axis=0)
    expected = 2 * row.score - np.quantile(samples, [0.975, 0.025])
    np.testing.assert_allclose([row.ci_low, row.ci_high], expected)
    assert row.p_value == pytest.approx((1 + np.sum(samples - row.score >= row.score - 1e-12)) / 50)


def test_bad_model_and_group_overlap_rejected():
    with pytest.raises(ValueError, match="loco_model"):
        Config(loco_model="invalid")
    x, y = dataset()
    with pytest.raises(ValueError, match="Groups overlap"):
        select(
            x,
            y,
            method="loco",
            cv=[(np.arange(501), np.arange(501, len(x)))],
            groups=np.arange(len(y)) // 5,
            device="cpu",
        )


def test_interchangeable_copies_have_no_individual_gain():
    x, y = dataset()
    frame = pd.DataFrame(dict(signal=x.signal, copy=x.signal))
    report = select(
        frame, y, method="loco", device="cpu", p_value=True, config=Config(iterations=10)
    )
    assert report.batch_delta_logloss.gt(0).all()
    assert report.score.eq(0).all() and not report.selected.any()
    assert report.p_value.eq(1).all()


def test_multiclass_callable_with_native_categories_and_unsorted_folds():
    rng = np.random.default_rng(42)
    n = 960
    y = rng.integers(3, size=n)
    group = np.array(["red", "green", "blue"], dtype=object)[y]
    group[::13] = None
    x = pd.DataFrame(dict(noise=rng.normal(size=n), group=group, extra=rng.normal(size=n)))
    order = rng.permutation(n)
    tr, va = order[:600], order[620:]

    def log_score(y_true, y_score):
        np.testing.assert_array_equal(y_true, y[va])
        assert y_score.shape == (len(va), 3)
        return -losses(y_true, y_score).mean()

    opts = dict(method="loco", device="cpu", cv=[(tr, va)], config=Config(iterations=8))
    ranked = select(x, y, metric=log_score, **opts)
    row = ranked.iloc[0]
    assert row.feature == "group" and row.encoder == "native" and row.encoded_columns == 1
    assert row.selected and row.score == pytest.approx(row.delta_logloss)
    reduced = select(x, y, features=["noise", "extra"], **opts)
    np.testing.assert_allclose(row.base_logloss, reduced.logloss)
    with pytest.raises(ValueError, match="Multiclass"):
        select(x, y, metric="ap", **opts)
