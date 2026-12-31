"""The full model remains a real reference. The audit never selects the mask."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import mifsift as ms


def table(n=1200):
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(n, 6)), columns=list("abcdef"))
    y = (x.a + rng.normal(size=n) * 0.18 > 0.5).astype(int).rename("outcome")
    return x, y


class Score(BaseEstimator):
    """Policies with known score changes and reversed probability columns."""

    fits = []
    queries = []

    def __init__(self, mode="sparse"):
        self.mode = mode

    def fit(self, X, y):
        self.fits.append((tuple(X.columns), X.index.copy(), y.copy()))
        self.classes_ = np.array([1, 0])
        self.feature_importances_ = np.arange(X.shape[1], 0, -1.0)
        return self

    def predict_proba(self, X):
        self.queries.append((tuple(X.columns), X.index.copy()))
        value = X.iloc[:, 0].to_numpy()
        if self.mode == "dense":
            value = X.sum(axis=1).to_numpy()
        if self.mode == "volatile":
            value = value + len(self.fits) / 10
        if self.mode == "invalid":
            value[:] = np.nan
        p = 1 / (1 + np.exp(-value))
        return np.c_[p, 1 - p]


def test_narrowest_competitive_set_and_refits_are_honest():
    x, y = table()
    model = Score()
    Score.fits.clear()
    Score.queries.clear()
    fs = ms.reduction_path(x.assign(outcome=y), "outcome", estimator=model)
    assert fs.report_.width.tolist() == [6, 3, 2, 1]
    assert fs.report_.eligible.all() and fs.report_.selected.sum() == 1
    assert fs.selected_features_ == fs.confirmed_features_ == ["a"]
    assert fs.get_support(True).tolist() == [0]
    assert fs.split_sizes_ == (720, 240, 240)
    assert fs.n_fits_ == len(Score.fits) == 6
    assert not hasattr(model, "classes_")
    for cols, rows, labels in Score.fits:
        assert "outcome" not in cols
        assert rows.equals(x.index[:720])
        np.testing.assert_array_equal(labels, y[:720])
    assert [cols for cols, rows in Score.queries if rows[0] >= 960] == [tuple(x), ("a",)]
    assert fs.audit_.decision.item() == "confirmed"
    assert fs.audit_.ap.item() == pytest.approx(average_precision_score(y[960:], x.a[960:]))
    assert fs.audit_.paired_se.item() == 0
    assert fs.validate_input(x[["a"]], strict=True).status.item() == "ok"
    for other in (fs, pickle.loads(pickle.dumps(fs)), fs.export_plan()):
        pd.testing.assert_frame_equal(other.transform(x[["a"]]), x[["a"]])
        assert other.get_feature_names_out().tolist() == ["a"]
    with pytest.raises(ValueError, match="Missing"):
        fs.transform(x[["b"]])


def test_late_regression_changes_only_audit():
    x, _ = table()
    y = (x.a > 0).astype(int)
    # On tuning a single column beats a sum, then the relationship changes.
    original = ms.ReductionSelector(Score("dense"), sizes=[1]).fit(x, y)
    assert original.selected_features_ == ["a"]
    changed = y.copy()
    changed.iloc[960:] = (x.iloc[960:].sum(axis=1) > 0).astype(int)
    with pytest.warns(ms.UnconfirmedSelectionWarning):
        altered = clone(original).fit(x, changed)
    pd.testing.assert_frame_equal(original.report_, altered.report_)
    assert altered.selected_features_ == ["a"] and not altered.confirmed_features_
    assert altered.audit_.decision.item() == "unconfirmed"
    assert altered.audit_.delta.item() < -0.1
    with pytest.raises(ValueError, match="audit"):
        original.set_params(on_unconfirmed="raise").fit(x, changed)
    with pytest.raises(NotFittedError):
        original.transform(x)


def test_full_reference_can_win_and_proposals_are_deduplicated():
    x, _ = table()
    y = (x.sum(axis=1) > 0).astype(int)
    fs = ms.ReductionSelector(
        Score("dense"), proposals={"three": ["c", "b", "a"], "other": "f"}
    ).fit(x, y)
    assert fs.selected_features_ == list(x)
    assert fs.audit_.decision.item() == "reference"
    assert fs.report_.eligible.sum() == 1
    assert fs.report_.source.tolist() == ["full", "rfe", "rfe", "rfe", "proposal:other"]
    assert fs.n_fits_ == len(fs.report_) + 1
    pd.testing.assert_frame_equal(fs.transform(x.iloc[:, ::-1]), x)


def test_protected_inputs_known_masks_and_label_orientation():
    x, y = table()
    labels = pd.Series(np.where(y, "fraud", "ok"), index=x.index)
    op = ms.ReductionSelector(
        Score(), conditional="b", proposals={"past": ["a"]}, sizes=(), positive_label="fraud"
    )
    transformed = op.fit_transform(x, labels)
    assert op.classes_.tolist() == ["ok", "fraud"]
    assert op.selected_features_ == ["a", "b"]
    pd.testing.assert_frame_equal(transformed, x[["a", "b"]])
    assert op.report_.source.tolist() == ["full", "proposal:past"]
    assert op.audit_.ap.item() == pytest.approx(average_precision_score(y[960:], x.a[960:]))


def test_unmatured_labels_and_groups_and_train_only_profile():
    x, y = table()
    x["time"] = pd.date_range("2025", periods=600, freq="min").repeat(2)
    x["release"] = x.time + pd.Timedelta(minutes=2)
    x["client"] = np.arange(len(x))
    x.loc[1, "client"] = 850
    x.loc[735, "client"] = 1010
    plan = ms.as_of_split(
        x, "time", label_available_at="release", group="client", audit_end=x.time.iloc[-1]
    )
    y = y.astype(float)
    unused = np.setdiff1d(np.arange(len(y)), np.concatenate(plan.parts))
    y.iloc[unused] = np.nan
    Score.fits.clear()
    fs = ms.ReductionSelector(Score()).fit(x, y, split=plan)
    assert fs.report_.iloc[0].features == tuple("abcdef")
    assert all(r.equals(x.index[plan[0]]) for _, r, _ in Score.fits)
    assert {1, 735, 718}.issubset(unused)
    assert fs.input_schema_.n_reference.item() == len(plan[0])
    assert fs.split_sizes_ == tuple(map(len, plan))
    with pytest.raises(ValueError, match="metadata changed"):
        fs.fit(x.assign(client=0), y, split=plan)


def test_unidentifiable_audit_does_not_confirm():
    x, y = table()
    y.iloc[960:] = 0
    with pytest.warns(ms.UnconfirmedSelectionWarning):
        op = ms.reduction_path(x, y, estimator=Score())
    assert op.audit_.decision.item() == "insufficient"
    assert not op.confirmed_features_
    assert np.isnan(op.audit_.ap.item())


@pytest.mark.parametrize("scale", [0.0, 0.5, 1.0, 2.0])
def test_evidence_matches_explicit_deletion_of_tied_blocks(scale):
    x, y = table()
    x = x.round(1)
    x["time"] = pd.date_range("2025", periods=60, freq="min").repeat(20)
    plan = ms.as_of_split(x, "time")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
        model = ms.reduction_path(
            x,
            y,
            estimator=Score("dense"),
            sizes=[1, 4, 2],
            safety=scale,
            max_ap_loss=0.04,
            split=plan,
        )

    def metric(row, idx):
        return average_precision_score(
            y.iloc[idx], Score("dense").predict_proba(x.loc[idx, list(row.features)])[:, 0]
        )

    full = model.report_.iloc[0]
    tune = plan[1]
    for row in model.report_.itertuples():
        assert row.ap == pytest.approx(metric(row, tune))
        delta = []
        for dates in np.array_split(x.time.iloc[tune].unique(), 8):
            idx = tune[~x.time.iloc[tune].isin(dates)]
            delta.append(metric(row, idx) - metric(full, idx))
        assert row.paired_se == pytest.approx(np.std(delta) * np.sqrt(7))
        assert row.eligible == bool(row.delta + 0.04 >= scale * row.paired_se)
    feasible = model.report_[model.report_.eligible]
    assert (
        len(model.selected_features_)
        == feasible[feasible.ap + 0.04 >= feasible.ap.max()].width.min()
    )


def test_logistic_and_pipeline_and_array_support():
    x, y = table()
    model = ms.ReductionSelector(LogisticRegression(), max_ap_loss=0.02)
    a = x.to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
        f = clone(model).fit(a, y.to_numpy())
        pipe = make_pipeline(model, StandardScaler(), LogisticRegression())
        pipe.fit(x, y)
        assert pipe.predict_proba(x).shape == (len(x), 2)
        nested = make_pipeline(StandardScaler(), LogisticRegression())
        with pytest.raises(ValueError, match="importance_getter"):
            ms.reduction_path(x, y, estimator=nested)
        fs = ms.reduction_path(x, y, estimator=nested, importance_getter=lambda m: m[-1].coef_)
    assert fs.get_support().any()
    assert f.transform(a).shape == (len(x), len(f.selected_features_))
    assert f.get_feature_names_out(list(x)).tolist() == list(x.columns[f.support_])
    with pytest.raises(ValueError, match="width"):
        f.transform(a[:, :2])


def test_fixed_seed_tree_and_skipped_duplicates():
    x, y = table()
    tree = ExtraTreesClassifier(n_estimators=12, max_depth=5, random_state=42, n_jobs=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
        op = ms.ReductionSelector(tree, sizes=[3, 6, 2, 3], features=list(x)).fit(x, y)
    assert op.report_.width.tolist() == [6, 3, 2]
    assert not hasattr(tree, "classes_")


@pytest.mark.parametrize(
    "opts",
    [
        dict(sizes="m"),
        dict(sizes=[-1]),
        dict(sizes=[True]),
        dict(sizes=[9]),
        dict(conditional=["d", "c"], sizes=[1]),
        dict(conditional="c", features=["a", "c"]),
        dict(features="absent"),
        dict(positive_label="fraud"),
        dict(positive_label=[1]),
        dict(safety=-1),
        dict(safety=float("inf")),
        dict(max_ap_loss=2),
        dict(max_ap_loss=False),
        dict(max_ap_loss=np.nan),
        dict(on_unconfirmed="keep"),
        dict(proposals={"k": []}),
        dict(proposals={"k": "fake"}),
        dict(proposals={"k": ["a", "a"]}),
        dict(importance_getter=1),
        dict(importance_getter=lambda _: [0, 1]),
        dict(split=([0, 2, 1], [5, 6], [9])),
        dict(split=([0, 1], [1, 2], [9])),
        dict(estimator=Score("invalid")),
        dict(estimator=Score("volatile")),
    ],
)
def test_bad_options(opts):
    x, y = table()
    with pytest.raises(ValueError):
        ms.reduction_path(x, y, **{"estimator": Score(), **opts})


def test_proxy_and_invalid_rows_and_memory(monkeypatch):
    x, y = table()
    with pytest.raises(ValueError, match="target proxy"):
        ms.reduction_path(x.assign(leak=1 - y), y, estimator=Score())
    with pytest.raises(ValueError, match="index"):
        ms.reduction_path(x, y[::-1], estimator=Score())
    with pytest.raises(ValueError, match="binary"):
        ms.reduction_path(x, np.arange(len(y)) % 3, estimator=Score())
    with pytest.raises(ValueError, match="both classes"):
        ms.reduction_path(x, y.where((y.index < 720) | (y.index >= 960), 0), estimator=Score())
    monkeypatch.setattr("mifsift.memory_guard.resources.memory_budget", lambda: 512)
    with pytest.raises(MemoryError):
        ms.reduction_path(x, y, estimator=Score())
