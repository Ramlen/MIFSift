"""Compare both segment window semantics with direct filtering of raw events."""

import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import false_discovery_control
from sklearn.base import clone

from mifsift import Config, SequenceSelector, select, select_sequences
from mifsift.segments import parse_segments
from mifsift.sequence_plan import generate, materialize, sources_for

CPU = dict(device="cpu", method="mi")
LONG = dict(entity="client", time="at")


def stream(n=240, seed=27):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        dict(
            at=pd.Timestamp("2025") + pd.to_timedelta(np.arange(n) // 3, unit="h"),
            client=rng.integers(0, 4, n),
            channel=rng.choice(["app", "pos", None], size=n, p=[0.6, 0.3, 0.1]),
            currency=rng.choice(["USD", "EUR"], n),
            amount=rng.integers(-10, 30, n).astype(float),
            fee=rng.integers(0, 5, n),
            y=rng.binomial(1, 0.3, n),
        )
    )
    df.loc[::13, "amount"] = np.nan
    return df


def expand(df, seq="amount", **kwargs):
    p = SimpleNamespace(data=df, **clone(SequenceSelector(seq, **kwargs)).get_params(deep=False))
    sources = sources_for(df, seq, p.entity, p.time, p.timestamps, p.order, p.current)
    rows = np.arange(len(df))
    recipes = []
    actual = {}
    for recipe, col, _ in generate(
        df,
        sources,
        p.windows,
        p.aggregations,
        p.feature_set,
        rows,
        128,
        rules=parse_segments(p, sources),
        segment_aggregations=p.segment_aggregations,
        segment_window=p.segment_window,
        max_segments=p.max_segments,
    ):
        recipes.append(recipe)
        actual[recipe.name] = col
    df2 = materialize(df, recipes, 17)
    pd.testing.assert_frame_equal(df2, pd.DataFrame(actual, index=df.index))
    return df2, recipes


def test_explicit_and_current_composite_segments_against_row_filter():
    f = stream(135).sample(frac=1, random_state=10)
    f.index = np.arange(len(f)) // 2
    group = ("channel", "currency")
    out, recipes = expand(
        f,
        ["amount", "fee"],
        **LONG,
        segments={"channel": ["pos"], group: [("app", "USD")]},
        same_as_current=["channel", group],
        aggregations={"fee": "max", "amount": ["last"]},
        segment_aggregations={"amount": "auto", "fee": ["sum"]},
        windows=[4, "6h", None],
        segment_window="both",
    )
    assert out.shape[1] == 6 + 4 * (5 + 1) * 4
    for pos, event in enumerate(f.itertuples()):
        past = f[(f.client == event.client) & (f["at"] < event.at)].sort_values("at", kind="stable")
        for key in [("channel",), group]:
            for current in [True, False]:
                fixed = ("pos",) if len(key) == 1 else ("app", "USD")
                vals = tuple(getattr(event, k) for k in key) if current else fixed
                ok = all(pd.notna(v) for v in vals)
                matches = np.ones(len(past), dtype=bool)
                for col, value in zip(key, vals):
                    matches &= past[col].to_numpy(dtype=object) == value
                for suffix, scope in [
                    ("4", "global"),
                    ("4", "segment"),
                    ("6h", "global"),
                    ("all", "global"),
                ]:
                    if suffix == "6h":
                        lo = (past["at"] < event.at - pd.Timedelta(hours=6)).sum()
                    elif suffix == "all":
                        lo = 0
                    elif scope == "segment":
                        lo = np.flatnonzero(matches)[-4] if matches.sum() >= 4 else 0
                    else:
                        lo = max(len(past) - 4, 0)
                    prefix = (
                        "same_" + "&".join(key)
                        if current
                        else ("by_" + "&".join(f"{k}={v}" for k, v in zip(key, vals)))
                    )
                    suf = f"__{suffix}__{prefix}__{scope}"
                    overall = past.amount.to_numpy()[lo:]
                    subset = overall[matches[lo:]]
                    clean = subset[np.isfinite(subset)]
                    total = np.nansum(overall)
                    total_count = np.isfinite(overall).sum()
                    amount = clean.sum() if len(clean) or not len(subset) else np.nan
                    expected = dict(
                        sum=amount,
                        count=len(clean),
                        mean=clean.mean() if len(clean) else np.nan,
                        sum_share=amount / total if total else np.nan,
                        count_share=len(clean) / total_count if total_count else np.nan,
                    )
                    for k, v in expected.items():
                        actual = out["amount__" + k + suf].iat[pos]
                        assert np.isclose(actual, v if ok else np.nan, equal_nan=True)
                    fees = past.fee.to_numpy()[lo:][matches[lo:]]
                    assert np.isclose(
                        out["fee__sum" + suf].iat[pos], fees.sum() if ok else np.nan, equal_nan=True
                    )
    cut = pd.Timestamp("2025") + pd.Timedelta(hours=27)
    prev, future = f[f["at"] < cut], f[f["at"] >= cut]
    test = materialize(future, recipes, 11, context=prev)
    pd.testing.assert_frame_equal(out.loc[(f["at"] >= cut).to_numpy()], test)


def test_aligned_ragged_arrays_both_orders_missing_and_zero():
    df = pd.DataFrame(
        dict(
            x=[[100, 50, 20, 10], [], [np.nan, 7], [5, -5], [2, 3], [1, 2]],
            c=[["A", "B", "A", "C"], [], ["A", "B"], ["A", "A"], [None, "B"], ["B", "A"]],
            k=[[1, 1, 1, 1], [], [1, 1], [1, 2], [1, 1], [1, 1]],
            now=["A", "A", "A", "A", "A", None],
            code=1,
            purchase=100.0,
        )
    )
    df["at"] = pd.Timestamp("2025")
    df["ts"] = [
        t - pd.to_timedelta(np.arange(len(x), 0, -1), unit="h") for t, x in zip(df["at"], df.x)
    ]
    opts = dict(
        same_as_current={("c", "k"): ("now", "code")},
        current="purchase",
        aggregations=[],
        segment_aggregations="all",
        windows=[2, "2h", None],
        segment_window="both",
        timestamps="ts",
        time="at",
    )
    out, _ = expand(df, "x", **opts)

    def values(stat, w, scope="global"):
        return out[f"x__{stat}__{w}__same_c&k__{scope}"]

    np.testing.assert_equal(values("sum", 2).to_numpy(), [20, 0, np.nan, 5, 0, np.nan])
    np.testing.assert_equal(values("sum", 2, "segment").to_numpy(), [120, 0, np.nan, 5, 0, np.nan])
    assert values("current_ratio", 2).iloc[0] == 5
    assert np.isnan(values("sum_share", 2).iloc[3])
    assert values("count_share", 2).iloc[2] == 0
    assert values("sum_share", 2, "segment").iloc[0] == pytest.approx(120 / 180)
    np.testing.assert_allclose(values("sum", 2), values("sum", "2h"))
    rev = df.copy()
    for col in ("x", "c", "k", "ts"):
        rev[col] = df[col].map(lambda v: v[::-1])
    other, _ = expand(rev, "x", order="newest_first", **opts)
    pd.testing.assert_frame_equal(other, out)


def test_auto_categories_ignore_future_and_freeze_at_transform():
    rng = np.random.default_rng(42)
    n = 1200
    df = pd.DataFrame(
        dict(
            x=list(rng.normal(size=(n, 4))),
            channel=[["web", "app", "app", "app"]] * n,
            currency=[["USD", "EUR", "EUR", "EUR"]] * n,
        )
    )
    df.loc[720:, "channel"] = pd.Series([["new"] * 4] * (n - 720), index=df.index[720:])
    y = (np.stack(df.x)[:, -3:].sum(axis=1) + rng.normal(size=n) > 0.6).astype(int)
    # Keep one occurrence of app on each future row to exercise frozen names.
    for i in range(720, n):
        df.at[i, "channel"] = ["new"] * 3 + ["app"]
    fs = SequenceSelector(
        "x",
        segments=[("channel", "currency")],
        max_segments=1,
        aggregations=[],
        segment_aggregations=["sum"],
        windows=[4],
        device="cpu",
        top_k=1,
        options={"final_methods": ["mi"], "on_failure": "reject"},
    ).fit(df, y)
    assert fs.report_.segment_value.iloc[0] == ("app", "EUR")
    assert fs.report_.segment_mode.iloc[0] == "auto"
    assert fs.report_.attrs["n_discovery"] == 720
    assert fs.selected_features_ == ["x__sum__4__by_channel=app&currency=EUR__global"]
    saved = pickle.loads(pickle.dumps(fs))
    actual = saved.transform(df.iloc[-80:])
    np.testing.assert_allclose(actual.iloc[:, 0], np.stack(df.x)[-80:, -1])
    assert saved.get_feature_names_out().tolist() == saved.selected_features_


def test_catalogue_counts_raw_visible_events_once_and_excludes_final_ties():
    f = pd.DataFrame(
        dict(
            client=0,
            at=pd.to_datetime(
                ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"] + ["2025-01-05"] * 10
            ),
            value=1,
            channel=["early", "frequent", "frequent", "frequent"] + ["future"] * 10,
        )
    )
    _, recipes = expand(
        f,
        "value",
        **LONG,
        segments="channel",
        max_segments=1,
        windows=[None],
        aggregations=[],
        segment_aggregations=["sum"],
    )
    assert recipes[0].segment.values == ("frequent",)


def test_new_channel_is_usable_only_after_first_observation():
    f = stream(900)
    f["channel"] = "web"
    opts = dict(
        **LONG,
        **CPU,
        windows=[2],
        same_as_current="channel",
        aggregations=[],
        segment_aggregations="sum",
    )
    score = f.groupby("client").amount.transform(
        lambda v: v.shift().rolling(2, min_periods=1).sum()
    )
    y = (score.fillna(0) > 20).astype(int)
    fs = SequenceSelector("amount", **opts).fit(f, y)
    future = pd.DataFrame(
        dict(
            client=0,
            at=pd.date_range("2026", periods=4, freq="h"),
            amount=[5, 6, 7, 9],
            channel=["new", "new", "app", "new"],
        )
    )
    transformed = fs.transform(future, context=f.drop(columns=["fee", "y", "currency"]))
    np.testing.assert_array_equal(transformed.iloc[:, 0], [0, 5, 0, 6])


def test_information_fields_fdr_and_incremental_mi_by_key():
    f = stream(700)
    params = dict(
        **LONG,
        segments={"channel": ["pos", "app"]},
        same_as_current="channel",
        segment_window="both",
        windows=[2, 5],
        aggregations=[],
        segment_aggregations="sum",
    )
    out, _ = expand(f, **params)
    cfg = Config(feature_batch_size=3, bins=4)
    with pytest.warns(UserWarning, match="Overlapping"):
        ranked = select_sequences(
            f, "y", "amount", **CPU, **params, config=cfg, p_value=True, n_bootstrap=29, top_k=None
        )
    assert len(ranked) == 12
    np.testing.assert_allclose(ranked.q_value, false_discovery_control(ranked.p_value))
    for _, r in ranked.iterrows():
        if r.window == 2:
            assert pd.isna(r.previous_window)
            continue
        assert r.previous_window == 2
        prev = r.feature.replace("__5__", "__2__")
        expected = select(out, f.y, features=[r.feature], conditional=[prev], config=cfg, **CPU)
        assert r.incremental_mi == pytest.approx(expected.mi.iloc[0])
    assert np.all(ranked.match_rate.between(0, 1))
    assert np.all(ranked.coverage >= ranked.match_rate)
    classic = select_sequences(
        f,
        "y",
        "amount",
        **LONG,
        method="anova",
        device="cpu",
        windows=[4],
        aggregations=[],
        segments={"channel": ["app"]},
        segment_aggregations="sum",
    )
    assert classic.segment_mode.tolist() == ["fixed"]


def test_segmentation_and_transfer_entropy():
    f = stream(720)
    result = select_sequences(
        f,
        "y",
        ["amount", "fee"],
        **LONG,
        method="transfer_entropy",
        label_delay="3h",
        segments=["channel"],
        aggregations={"amount": ["sum"]},
        segment_aggregations={"fee": ["mean"]},
        max_segments=1,
        windows=[4],
        device="cpu",
    )
    assert np.isfinite(result.transfer_entropy).all()
    assert result.loc[result.segment_mode.notna(), "sequence"].tolist() == ["fee"]
    assert result.loc[result.segment_mode.isna(), "sequence"].tolist() == ["amount"]


@pytest.mark.parametrize(
    "changes",
    [
        dict(segments=["y"]),
        dict(segments=["at"]),
        dict(segments="client"),
        dict(segments=["missing"]),
        dict(segments={"channel": []}),
        dict(segments={"channel": [None]}),
        dict(segments={("channel", "currency"): ["app"]}),
        dict(segments={"channel": ["x", "x"]}),
        dict(max_segments=0),
        dict(max_segments=True),
        dict(segment_window="before"),
        dict(segment_aggregations="mean_shift"),
        dict(same_as_current={"channel": "y"}),
        dict(aggregations={"nonexistent": ["count"]}),
        dict(segment_aggregations={"amount": ["undefined"]}),
    ],
)
def test_bad_keys_and_label_protection(changes):
    kw = dict(segments="channel", windows=[1], **LONG, **CPU)
    with pytest.raises(ValueError):
        select_sequences(stream(), "y", "amount", **(kw | changes))


def test_array_alignment_and_copy_protection():
    f = stream()
    f["copied"] = f.y
    with pytest.raises(ValueError, match="copy of the target"):
        select_sequences(f, f.y.to_numpy(), "amount", **LONG, **CPU, segments="copied")
    f["history"] = [[1, 2]] * len(f)
    f["bad"] = [[1]] * len(f)
    with pytest.raises(ValueError, match="Align segment"):
        select_sequences(f, f.y, "history", **CPU, segments="bad", windows=[2])
    with pytest.raises(ValueError, match="scalar current"):
        select_sequences(f, f.y, "history", **CPU, same_as_current=["bad"], windows=[2])


@pytest.mark.parametrize("method", ["mi", "anova"])
def test_large_numeric_key_and_missing_keys_in_compact_report(method):
    f = stream(280)
    key = 2**60 + 31
    f["key"] = pd.Series(np.where(f.channel == "app", key, key + 1), dtype="Int64")
    f.loc[::13, "key"] = pd.NA
    report = select_sequences(
        f,
        "y",
        "amount",
        **LONG,
        method=method,
        device="cpu",
        windows=[5],
        aggregations=["sum"],
        segment_aggregations=["sum"],
        segments={"key": [key]},
        same_as_current="key",
        columns="compact",
    )
    row = report.loc[report.segment_mode == "fixed"].iloc[0]
    assert int(row.segment_value) == key and row.segment_by == "key"
    assert 0 < row.match_rate < 1 and row.segment_window == "global"
    assert report.loc[report.segment_mode == "current", "coverage"].iat[0] < 1


def test_vocabulary_cap_and_mixed_types():
    df = pd.DataFrame(dict(x=[[10, 20, 30, 40, 50, 60]], k=[[10, "10", 10, "10", "10", 11]]))
    opts = dict(
        segments=["k"], max_segments=2, windows=[6], aggregations=[], segment_aggregations=["sum"]
    )
    out, rules = expand(df, "x", **opts)
    assert [r.segment.values for r in rules] == [("10",), (10,)]
    np.testing.assert_array_equal(out.to_numpy(), [[110, 40]])


def test_current_and_same_key_are_independent():
    f = stream(500)
    f["query"] = "app"
    out, _ = expand(
        f,
        **LONG,
        windows=[3],
        current=True,
        aggregations=[],
        segment_aggregations=["current_delta", "sum"],
        segments={"channel": ["app"]},
        same_as_current={"channel": "query"},
    )
    np.testing.assert_allclose(out.iloc[:, :2], out.iloc[:, 2:])
    assert out.iloc[:, 0].isna().any() and out.iloc[:, 0].notna().any()
