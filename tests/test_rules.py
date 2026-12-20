from __future__ import annotations

import pickle
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

import mifsift as ms
from mifsift.discovery import DiscoveryScorer, odds_scan
from mifsift.rule_atoms import PackedBank, Predicate, popcount


def source(n=2001):
    rng = np.random.default_rng(42)
    df = pd.DataFrame(rng.binomial(1, 0.3, (n, 6)), columns=list("abcdef"))
    hit = df.a & df.c & df.f
    df["fraud"] = np.where(hit, rng.random(n) < 0.85, rng.random(n) < 0.005).astype(int)
    return df


@pytest.mark.parametrize("method", ["mi", "mdl", "bias_scan"])
@pytest.mark.parametrize("strategy", ["beam", "rit", "mcts", "hybrid"])
def test_planted_rule_and_budget(method, strategy):
    df = source()
    opts = (
        {"baseline": np.full(len(df), 0.015), "baseline_kind": "probability"}
        if method == "bias_scan"
        else {}
    )
    u = ms.discover_rules(
        df, "fraud", device="cpu", method=method, search=strategy, budget=512, **opts
    )
    r = u.report_
    assert 0 < len(r) <= r.attrs["n_evaluated"] <= 512
    assert set(r.source.iat[0]) == {"a", "c", "f"}
    assert r.selected.sum() == len(u.get_feature_names_out()) <= 10
    x = u.transform(df.drop(columns="fraud"))
    np.testing.assert_array_equal(x.iloc[:, 0], df.a & df.c & df.f)
    assert r.support.iat[0] == x.iloc[:, 0].sum()
    assert r.positives.iat[0] == df.loc[x.iloc[:, 0].astype(bool), "fraud"].sum()
    assert x.values.dtype == np.uint8
    pd.testing.assert_frame_equal(x, pickle.loads(pickle.dumps(u)).transform(df))
    assert not hasattr(clone(u), "report_")
    if method == "bias_scan":
        assert r.expected.iat[0] == pytest.approx(r.support.iat[0] * 0.015)
        assert len(r) <= 64
    else:
        assert r.score.iat[0] > 0


def test_scan_supremum_and_likelihood():
    p = np.array([0.01, 0.5, 0.005, 0.9, 0.03, 0.45])
    assert odds_scan(p, 0) == (0.0, 0.0)
    assert odds_scan(p, 1) == (0.0, 0.0)
    score, t = odds_scan(p, len(p))
    assert score == pytest.approx(-np.log(p).sum()) and np.isinf(t)
    score, t = odds_scan(p, 4)
    assert t > 0
    q = expit(np.log(p / (1 - p)) + t)
    assert q.sum() == pytest.approx(4)
    assert score == pytest.approx((np.log(q / p)[:4].sum() + np.log((1 - q) / (1 - p))[4:].sum()))
    assert np.isfinite(odds_scan(np.array([1e-12, 1e-12]), 1)[0])


def test_scan_probabilities_and_orientation():
    df = source()
    prob = np.linspace(0.001, 0.08, len(df))
    f = df.assign(score=prob, fraud=1 - df.fraud)
    a = ms.discover_rules(
        f,
        "fraud",
        positive_label=0,
        baseline="score",
        baseline_kind="probability",
        device="cpu",
        refine=None,
    )
    b = ms.discover_rules(
        df, "fraud", baseline=np.log(prob / (1 - prob)), device="cpu", refine=None
    )
    pd.testing.assert_frame_equal(a.report_, b.report_, check_exact=False)
    assert a.report_.method.iat[0] == "bias_scan"
    assert a.report_.attrs["n_supported"] == len(a.report_)
    assert "score" not in set(sum(a.report_.source, ()))


def test_conditional_and_packed_mi_match_select():
    df = source()
    for conditional in [None, ["b"]]:
        scorer = DiscoveryScorer(df, "fraud", conditional=conditional, device="cpu")
        x = df.a.to_numpy().astype(bool)
        row = scorer.evaluate(x, binary=True)
        other = ms.select(
            df, "fraud", features=["a"], conditional=conditional, method="mi", device="cpu"
        ).iloc[0]
        assert row["mi"] == pytest.approx(other.mi)
        assert row["score"] == pytest.approx(other.score)
        if conditional is None:
            packed = scorer.from_counts(int(x.sum()), int((x * df.fraud).sum()))
            assert packed == row
    control = ms.discover_rules(df, "fraud", conditional="a", device="cpu")
    assert all("a" not in names for names in control.report_.source)


def test_values_are_frozen_and_escaped_for_sql():
    rng = np.random.default_rng(804)
    n = 1211
    key = 'field"1'
    df = pd.DataFrame({key: rng.choice(["O'Neil", "other", None], n), "x": rng.normal(size=n)})
    df.loc[::19, "x"] = np.nan
    y = ((df[key] == "O'Neil") | df[key].isna() | (df.x > 0.8)) & (rng.random(n) < 0.65)
    a = ms.discover_rules(df, y, method="mi", device="cpu", top_k=20, budget=100, bins=3)
    new = pd.DataFrame(
        {key: ["O'Neil", "other", None, "new"], "x": [np.nan, 1e12, 0.0, -1e12]},
        index=[8, 9, 10, 11],
    )
    sql = a.to_sql()
    assert sql and any("O''Neil" in v for v in sql.values())
    x = a.transform(new)
    with closing(sqlite3.connect(":memory:")) as db:
        new.to_sql("d", db, index=False)
        dbrows = db.execute("SELECT " + ", ".join(sql.values()) + " FROM d").fetchall()
    np.testing.assert_array_equal(x, dbrows)
    pd.testing.assert_frame_equal(x.iloc[:1], a.transform(new.iloc[:1]))
    assert x.index.equals(new.index)
    assert x.columns.tolist() == a.selected_features_


def test_packed_count_lru_and_partial_byte():
    n = 100_003
    df = source(n)
    bank = PackedBank(
        [Predicate(name, ">", 0.0, True) for name in "abcdef"], df, df.fraud.to_numpy(), None, 1
    )
    bank.capacity = 1
    assert popcount(bank.intersect((0, 2, 5))) == int((df.a & df.c & df.f).sum())
    assert len(bank.cache) == 1
    bank.capacity = 0
    bank.cache.clear()
    assert popcount(bank.get(2)) == df.c.sum()


def test_index_validation_and_never_request_target_in_transform():
    df = source()
    with pytest.raises(NotFittedError):
        ms.RuleSelector().transform(df)
    with pytest.raises(ValueError, match="index"):
        ms.discover_rules(df, df.fraud[::-1])
    with pytest.raises(ValueError, match="baseline"):
        ms.discover_rules(df, "fraud", method="bias_scan")
    with pytest.raises(ValueError, match="binary"):
        ms.discover_rules(df, np.arange(len(df)) % 3)
    u = ms.discover_rules(df.assign(copy=1 - df.fraud), "fraud", device="cpu")
    assert u.report_.attrs["target_proxies"] == ["copy"]
    with pytest.raises(ValueError, match="input_features"):
        u.get_feature_names_out(["wrong"])
    with pytest.raises(ValueError, match="Missing rule"):
        u.transform(df.drop(columns="a"))
    with pytest.raises(ValueError, match="target"):
        u.fit(df, "unknown")
    assert not hasattr(u, "rules_")
    for args in (
        {"budget": 0},
        {"max_depth": False},
        {"features": ["fraud"]},
        {"search": "random"},
        {"min_support": -1},
        {"bins": 1},
        {"max_overlap": 1.3},
        {"refine": 0},
        {"config": {}},
        {"method": "unknown"},
    ):
        with pytest.raises(ValueError):
            ms.discover_rules(df, "fraud", device="cpu", **args)


def test_empty_selection_array_and_duplicate_inputs():
    df = source()
    a = ms.discover_rules(df[["a"]].to_numpy(), df.fraud.to_numpy(), device="cpu", min_support=5000)
    assert len(a.report_) == 0 and a.transform(df[["a"]].to_numpy()).shape == (len(df), 0)
    a = ms.discover_rules(
        df.assign(aa=df.a), "fraud", max_overlap=1.0, device="cpu", budget=900, top_k=25
    )
    assert a.report_.reason.eq("redundant").any()
    assert not a.transform(df.assign(aa=df.a)).T.duplicated().any()


def test_integration_only_replays_frozen_definitions():
    data = source(4500)
    earlier, fresh = data.iloc[:1600], data.iloc[1600:]
    learned = ms.discover_rules(earlier, "fraud", device="cpu", top_k=3)
    frozen = learned.report_.copy()
    new = learned.transform(fresh)
    opts = dict(method="mi", device="cpu", p_value=True, n_bootstrap=15)
    actual = ms.select(fresh, "fraud", discovery=learned, **opts)
    expected = ms.select(new, fresh.fraud, **opts)
    pd.testing.assert_frame_equal(actual, expected)
    fast = dict(device="cpu", budget=1, on_failure="reject")
    assert ms.quick_select(fresh, "fraud", discovery=learned, **fast) == ms.quick_select(
        new, fresh.fraud, **fast
    )
    fit = dict(method="mi", device="cpu", final_model="boost", on_failure="reject")
    a = ms.recommend(fresh, "fraud", discovery=learned, **fit)
    b = ms.recommend(new, fresh.fraud, **fit)
    pd.testing.assert_frame_equal(a.audit, b.audit)
    assert a.features_to_add == b.features_to_add
    pd.testing.assert_frame_equal(frozen, learned.report_)
    with pytest.raises(ValueError, match="already exists"):
        ms.recommend(fresh.join(new), "fraud", discovery=learned, **fit)
    with pytest.raises(ValueError, match="context"):
        ms.select(fresh, "fraud", context=earlier)


def test_history_replay_with_mixed_candidates():
    df = source(3600)
    df["at"] = pd.date_range("2020", periods=len(df), freq="min")
    df["id"] = 1
    df["fraud"] = df.a.shift(1, fill_value=0) | df.fraud
    previous, later = df.iloc[:1200], df.iloc[1200:]
    pattern = ms.discover_sequences(
        previous,
        "fraud",
        entity="id",
        time="at",
        values="a",
        windows=[1, 2],
        aggregations=["mean"],
        device="cpu",
    )
    rules = ms.discover_rules(previous, "fraud", features=["b", "d", "f"], device="cpu")
    args = dict(discovery=[pattern, rules], context=previous, features=["a"], device="cpu")
    res = ms.recommend(
        later, "fraud", method="mi", final_model="boost", on_failure="reject", **args
    )
    assert set(res.ranking.feature) == set(
        pattern.selected_features_ + rules.selected_features_ + ["a"]
    )
    with pytest.raises(ValueError, match="chronological"):
        ms.quick_select(later, "fraud", chronological=False, **args)
    with pytest.raises(ValueError, match="Sort"):
        ms.recommend(later.iloc[::-1], "fraud", **args)
    tied = later.copy()
    tied.iloc[1440, tied.columns.get_loc("at")] = tied.at[2639, "at"]
    with pytest.raises(ValueError, match="simultaneous"):
        ms.recommend(tied, "fraud", **args)

    with pytest.raises(ValueError, match="simultaneous"):
        ms.select(
            tied, "fraud", method="tree", cv=[(np.arange(1440), np.arange(1440, 2400))], **args
        )
    with pytest.raises(ValueError, match="Temporal"):
        ms.select(
            later, "fraud", method="tree", cv=[(np.arange(1400, 2400), np.arange(1400))], **args
        )


def test_target_recoding_and_missingness():
    df = source()
    df["status"] = np.where(df.fraud, "rejected", "accepted")
    df["x"] = np.where(df.fraud, np.inf, np.arange(len(df)))
    df["channel"] = np.where(df.fraud, None, np.where(df.a, "a", "b"))
    op = ms.discover_rules(df, "fraud", device="cpu")
    assert op.report_.attrs["target_proxies"] == ["status", "x", "channel"]
    df["at"] = pd.date_range("2020", periods=len(df), freq="min")
    with pytest.raises(ValueError, match="copies"):
        ms.discover_sequences(df, "fraud", entity="status", time="at", events="a", device="cpu")


def test_no_positional_shift_or_implicit_pipeline_generation():
    df = source()
    x = df[list("abcdef")].to_numpy()
    rules = ms.discover_rules(x, df.fraud.to_numpy(), device="cpu")
    with pytest.raises(ValueError, match="number of columns"):
        rules.transform(x[:, 1:])
    with pytest.raises(ValueError, match="Reserved"):
        ms.MIFSiftSelector(options={"discovery": rules}).fit(x, df.fraud)
