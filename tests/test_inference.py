from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

from mifsift import METHODS, Config, select
from mifsift.direct import null_means
from mifsift.paired import combine, model_evidence


def sample(n=640):
    rng = np.random.default_rng(42)
    y = rng.binomial(1, 0.17, n)
    frame = pd.DataFrame(
        {
            "up": y + rng.normal(size=n) * 0.6,
            "down": -y + rng.normal(size=n) * 0.45,
            "noise": rng.normal(size=n),
            "old": rng.integers(0, 2, n),
        }
    )
    return frame, y


def metric(key, y, x):
    if key == "roc_auc":
        return roc_auc_score(y, x)
    if key == "ap":
        return average_precision_score(y, x)
    p, r, _ = precision_recall_curve(y, x)
    return auc(r, p)


@pytest.mark.parametrize("key", ["roc_auc", "ap", "pr_auc"])
def test_direct_concordance_two_directions_ties_and_no_fitting(key):
    x, y = sample()
    x["down"] = x.down.round(1)
    x.loc[::13, "up"] = np.nan
    rows = select(
        x,
        y,
        method="raw_" + key,
        conditional=["old"],
        cv=1,
        device="cpu",
        p_value=True,
        n_bootstrap=49,
    )
    for r in rows.itertuples():
        v = x[r.feature].fillna(x[r.feature].median()).to_numpy()
        hi, lo = metric(key, y, v), metric(key, y, -v)
        np.testing.assert_allclose([r.score_up, r.score_down, r.score], [hi, lo, max(hi, lo)])
        assert r.direction == ("higher" if hi > lo else "lower")
        assert 0 <= r.p_value <= r.q_value <= 1 and r.conditioning == "marginal"
        assert 0 <= r.ci_low <= r.ci_high <= 1
    assert rows.set_index("feature").loc["down", "direction"] == "lower"


def test_direct_auc_two_sided_and_delong_interval():
    x, y = sample()
    v = x.down.to_numpy()
    r = select(x, y, ["down"], method="raw_roc_auc", p_value=True).iloc[0]
    p = stats.mannwhitneyu(
        v[y == 1], v[y == 0], alternative="two-sided", method="asymptotic"
    ).pvalue
    assert r.p_value == pytest.approx(p, abs=0, rel=1e-10)
    comparisons = v[y == 1, None] - v[y == 0][None, :]
    u = (comparisons > 0) + 0.5 * (comparisons == 0)
    se = np.sqrt(u.mean(axis=1).var(ddof=1) / sum(y) + u.mean(axis=0).var(ddof=1) / sum(1 - y))
    np.testing.assert_allclose(
        [r.ci_low, r.ci_high], r.score + np.array([-1, 1]) * stats.norm.ppf(0.975) * se
    )
    assert r.ci_method == "delong_projected"


def test_small_auc_and_sign_search():
    x = np.arange(8.0)
    y = np.r_[np.ones(3), np.zeros(5)]
    r = select(x[:, None], y, method="raw_roc_auc", p_value=True).iloc[0]
    assert r.score == 1.0 and np.isclose(r.p_value, 2 / 56) and r.ci_low < 1.0
    assert "exact_two_sided" in r.p_method


def test_null_means_exhaust_all_label_assignments_with_ties():
    x = np.array([5, 5, 5, 3, 2, 2, 1])
    ref = null_means(np.array([3, 1, 2, 1]), 2)
    for k in ("roc_auc", "ap", "pr_auc"):
        values = [
            metric(k, np.isin(np.arange(len(x)), idx), x) for idx in combinations(range(len(x)), 2)
        ]
        assert np.isclose(np.mean(values), ref[k])


def test_bootstrap_p_corrects_search_in_each_draw():
    # Compare against a separately computed maximum of the two sklearn APs.
    v = np.repeat([0.0, 1.0, 2.0, 3.0], [11, 7, 9, 13])
    y = np.isin(np.arange(40), [1, 5, 13, 16, 19, 21, 24, 30, 31, 34, 37]).astype(int)
    B = 99
    r = select(v[:, None], y, method="raw_apr", p_value=True, n_bootstrap=B, random_state=10).iloc[
        0
    ]
    rng = np.random.default_rng(10)
    m, n = y.sum(), len(y) - y.sum()
    pool = np.bincount(v.astype(int)) / len(y)
    p1 = np.bincount(v[y == 1].astype(int), minlength=4) / m
    p0 = np.bincount(v[y == 0].astype(int), minlength=4) / n
    labels = np.r_[np.ones(m), np.zeros(n)]
    maxima = []
    for _ in range(B):
        x1 = np.repeat(np.arange(4), rng.multinomial(m, pool))
        x0 = np.repeat(np.arange(4), rng.multinomial(n, pool))
        rng.multinomial(m, p1)
        rng.multinomial(n, p0)
        maxima.append(
            max(average_precision_score(labels, sign * np.r_[x1, x0]) for sign in (-1, 1))
        )
    assert np.isclose(r.p_value, (1 + (np.asarray(maxima) >= r.score - 1e-12).sum()) / (B + 1))
    assert r.method == "raw_ap" and r.p_method == "pooled_bootstrap_max"


def test_unordered_category_and_constant():
    y = np.arange(40) % 2
    x = pd.DataFrame(
        {
            "text": np.where(y, "hit", "ok"),
            "bool": y.astype(bool),
            "flat": 1.0,
            "ordered": pd.Categorical(y, ordered=True),
        }
    )
    r = select(x, y, method="raw_ap", p_value=True, n_bootstrap=19).set_index("feature")
    assert r.loc["text", "reason"] == "unordered_category" and np.isnan(r.loc["text", "p_value"])
    assert r.loc["flat", "p_value"] == 1 and not r.loc["flat", "selected"]
    assert r.loc["ordered", "score"] == 1.0 and r.loc["bool", "score"] == 1.0


def test_inference_is_opt_in_filter_is_separate_and_q_is_per_method(capsys):
    x, y = sample()
    methods = ["mi", "raw_roc_auc", "raw_ap", "newton"]
    kw = dict(method=methods, cv=2, config=Config(fdr="by"), device="cpu")
    plain = select(x, y, **kw)
    assert not capsys.readouterr().out
    assert not {"p_value", "q_value", "ci_low", "ci_high"}.intersection(plain)
    full = select(x, y, p_value=True, n_bootstrap=39, **kw)
    msg = capsys.readouterr().out
    assert msg.count("p-value") == 1 and "больше времени" in msg
    pd.testing.assert_frame_equal(
        plain[["feature", "method", "rank", "score", "selected", "reason"]],
        full[["feature", "method", "rank", "score", "selected", "reason"]],
    )
    for _, g in full.groupby("method"):
        np.testing.assert_allclose(g.q_value, stats.false_discovery_control(g.p_value, method="by"))
    filtered = select(x, y, p_value=True, n_bootstrap=39, filter_by_q=True, alpha=0.01, **kw)
    assert filtered[filtered.selected].q_value.le(0.01).all()
    assert filtered.selected.sum() < full.selected.sum()
    cols = ["feature", "q_value", "score", "rank"]
    slim = select(
        x,
        y,
        p_value=True,
        n_bootstrap=39,
        filter_by_q=True,
        alpha=0.01,
        columns=cols,
        selected_only=True,
        **kw,
    )
    pd.testing.assert_frame_equal(slim, filtered[filtered.selected][cols].reset_index(drop=True))


def test_information_fisher_g_and_bootstrap():
    x, y = sample()
    t = select(
        x,
        y,
        method=["mi", "stats"],
        device="cpu",
        config=Config(bins=4),
        p_value=True,
        n_bootstrap=29,
    )
    r = t[t.method == "mi"].set_index("feature")
    assert r.loc["old", "p_method"] == "fisher_exact"
    assert np.isclose(r.loc["old", "p_value"], stats.fisher_exact(pd.crosstab(x.old, y)).pvalue)
    assert r.loc["noise", "p_method"] == "g_test_chi2"
    assert np.isclose(
        r.loc["noise", "p_value"], stats.chi2.sf(2 * len(y) * r.loc["noise", "mi"], 3)
    )
    np.testing.assert_allclose(t[t.method == "mi"].p_value, t[t.method == "stats"].p_value)
    small = select(
        x.iloc[:90],
        y[:90],
        features=["up"],
        method="mi",
        device="cpu",
        p_value=True,
        n_bootstrap=19,
    )
    assert small.iloc[0].p_method == "conditional_null_bootstrap" and small.iloc[0].p_value >= 0.05


def test_explicit_mi_permutation_override_retains_interval(capsys):
    x, y = sample()
    t = select(x, y, method="mi", p_value=True, n_permutations=49, n_bootstrap=29, device="cpu")
    assert t.p_method.eq("conditional_permutation").all() and t.ci_low.notna().all()
    assert capsys.readouterr().out.count("p-value") == 1
    np.testing.assert_allclose(t.p_value * 50, np.rint(t.p_value * 50))


@pytest.mark.parametrize(
    "method,ref",
    [("pearson", stats.pearsonr), ("spearman", stats.spearmanr), ("kendall", stats.kendalltau)],
)
def test_signed_correlations(method, ref):
    x, y = sample(1000)
    r = select(x, y, ["down"], method=method, p_value=True, n_bootstrap=29, device="cpu").iloc[0]
    expected = ref(x.down, y)
    assert r.p_value == pytest.approx(expected.pvalue, rel=1e-8, abs=0)
    assert r.signed_ci_high < 0 and r.ci_low >= 0 and r.ci_low <= r.ci_high


def test_fixed_path_conditions_and_xor():
    x = np.tile([[0, 0], [1, 1], [1, 0], [0, 1]], (200, 1))
    y = x[:, 0] ^ x[:, 1]
    t = select(
        x,
        y,
        conditional=[0],
        method=["mrmr", "cmim", "jmi"],
        p_value=True,
        n_bootstrap=49,
        device="cpu",
    )
    assert t.inference_scope.eq("fixed_references").all()
    # MID has no power for pure XOR. JMI and CMIM recover the conditional signal.
    assert t.iloc[0].p_value > 0.05 and t.iloc[0].score == 0
    assert t.iloc[1:].p_value.lt(0.05).all()
    assert not t.iloc[0].selected


def test_paired_model_t_and_delong_against_explicit_pair_matrix():
    rng = np.random.default_rng(127)
    y = rng.binomial(1, 0.25, 400)
    a = rng.uniform(size=len(y))
    b = 0.5 * a + 0.5 * rng.uniform(size=len(y))

    def probs(p):
        return np.column_stack([1 - p, p])

    d = SimpleNamespace(y=y, resample_units=None, level=0.95, seed=42, B=30)
    e = model_evidence(d, np.arange(len(y)), [probs(a)], probs(b), ["logloss", "roc_auc"])
    gain = np.log(probs(b)[np.arange(len(y)), y]) - np.log(probs(a)[np.arange(len(y)), y])
    log = combine(d, [e["logloss"]], [gain.mean()], "logloss")
    assert np.isclose(log["p_value"], stats.ttest_1samp(gain, 0.0, alternative="greater").pvalue)

    def u(x):
        return (x[y == 1, None] > x[y == 0][None, :]).astype(float)

    diff = u(b) - u(a)
    err = np.sqrt(diff.mean(0).var(ddof=1) / sum(1 - y) + diff.mean(1).var(ddof=1) / sum(y))
    auc_test = combine(d, [e["roc_auc"]], [diff.mean()], "roc_auc")
    assert np.isclose(auc_test["std_error"], err)
    assert np.isclose(auc_test["p_value"], stats.norm.sf(diff.mean() / err))


def test_group_and_repeated_validation_bootstrap():
    x, y = sample()
    kw = dict(method=["tree", "ap"], p_value=True, n_bootstrap=35, device="cpu")
    grouped = select(x, y, ["up"], groups=np.arange(len(y)) // 4, cv=2, **kw)
    assert grouped.p_method.str.contains("cluster").all()
    cv = [(np.arange(320), np.arange(320, 640))] * 2
    repeated = select(x, y, ["up"], cv=cv, **kw)
    assert repeated.p_method.str.contains("cluster").all() and repeated.ci_high.notna().all()


def test_full_catalogue_no_inference_changes_score():
    pytest.importorskip("torch")
    pytest.importorskip("catboost")
    x, y = sample(360)
    cfg = Config(
        neural_steps=4,
        gate_steps=3,
        neural_batch_size=64,
        hidden=8,
        iterations=4,
        bins=4,
        repeats=2,
    )
    kw = dict(
        method=METHODS,
        features=["up", "down", "noise"],
        conditional=["old"],
        device="cpu",
        cv=2,
        config=cfg,
        top_k=1,
    )
    plain = select(x, y, **kw)
    r = select(x, y, p_value=True, n_bootstrap=29, **kw)
    assert len(METHODS) == 44
    assert r.groupby("method").size().to_dict() == dict.fromkeys(METHODS, 3)
    assert r.p_value.between(0, 1).all() and r.q_value.between(0, 1).all()
    assert (r.ci_low <= r.ci_high).all()
    pd.testing.assert_frame_equal(
        plain[["method", "feature", "rank", "score", "selected"]],
        r[["method", "feature", "rank", "score", "selected"]],
    )


@pytest.mark.parametrize(
    "options",
    [
        dict(filter_by_q=True),
        dict(p_value=1),
        dict(confidence_level=1.0),
        dict(n_bootstrap=1),
        dict(columns="small"),
        dict(columns=["q_value"]),
        dict(columns=["rank", "rank"]),
    ],
)
def test_bad_options(options):
    x, y = sample()
    with pytest.raises(ValueError):
        select(x, y, device="cpu", **options)


def test_large_dense_mi_delta_interval_matches_empirical_influence():
    rng = np.random.default_rng(515)
    n = 16000
    x = rng.integers(0, 4, n)
    y = rng.binomial(1, 0.08 + 0.04 * x)
    t = select(x[:, None], y, p_value=True, n_bootstrap=19, device="cpu").iloc[0]
    assert t.ci_method == "fixed_strata_delta"
    counts = pd.crosstab(x, y).to_numpy()
    logratio = np.log(counts * n / np.outer(counts.sum(1), counts.sum(0)))[x, y]
    centered = logratio - pd.Series(logratio).groupby(y).transform("mean").to_numpy()
    assert np.isclose(t.std_error, np.linalg.norm(centered) / n / t.target_entropy)


def test_presentation_options_and_ci_level():
    x, y = sample()
    small = select(
        x, y, method="raw_roc_auc", p_value=True, confidence_level=0.8, columns="compact"
    )
    large = select(x, y, method="raw_roc_auc", p_value=True, confidence_level=0.99)
    assert {
        "score_up",
        "score_down",
        "direction",
        "p_value",
        "q_value",
        "ci_low",
        "ci_high",
    } <= set(small)
    assert (small.ci_low >= large.ci_low).all() and (small.ci_high <= large.ci_high).all()
    np.testing.assert_array_equal(small.p_value, large.p_value)
