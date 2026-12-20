"""Public contract for row metadata, Python objectives and reports."""

from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from mifsift import Config, MIFSiftSelector, quick_select, recommend, select, visualize


def frame():
    rng = np.random.default_rng(1081)
    n = 900
    signal, noise = rng.normal(size=(2, n))
    event = signal + rng.normal(0, 0.35, n) > 0.8
    return pd.DataFrame(
        dict(
            signal=signal,
            noise=noise,
            amount=rng.uniform(200, 1000, n),
            event=np.where(event, "bad", "good"),
        ),
        index=rng.permutation(n) + 400,
    )


def loss(y, p, *, amount):
    return float(amount @ ((y - p) ** 2))


def test_metadata_by_name_series_and_positional_vector_are_equivalent():
    df = frame()
    opt = dict(metric=loss, method="tree", positive_label="bad", greater_is_better=False)
    t = select(df, "event", metric_data={"amount": "amount"}, **opt)
    s = select(df, "event", metric_data={"amount": df.amount}, **opt)
    a = select(
        df,
        "event",
        features=["signal", "noise"],
        metric_data={"amount": df.amount.to_numpy()},
        **opt,
    )
    pd.testing.assert_frame_equal(t, s)
    pd.testing.assert_frame_equal(t, a)
    assert t.feature.tolist() == ["signal", "noise"]
    assert t.positive_label.eq("bad").all() and t.metric_name.eq("loss").all()
    assert t.score.iloc[0] > 100 and not t.greater_is_better.any()
    direct = select(df, "event", features=["amount"], metric_data={"amount": "amount"}, **opt)
    assert direct.feature.tolist() == ["amount"]


def test_numpy_metadata_and_mixed_types():
    df = frame()
    x = df[["signal", "noise", "amount"]].to_numpy()
    flag = (df.event == "bad").to_numpy()

    def utility(y, p, *, amount, channel):
        assert np.all(channel == np.where(y, "hit", "clean"))
        return amount @ (1 - abs(y - p))

    out = select(
        x,
        flag,
        method="boost",
        metric=utility,
        metric_data=dict(amount=2, channel=np.where(flag, "hit", "clean")),
    )
    assert out.feature.tolist() == [0, 1]


@pytest.mark.parametrize("bad", [True, [1], np.array([0.1]), np.nan, np.inf, 1j, "1", None])
def test_bad_result_returns_explanation(bad):
    with pytest.raises(ValueError, match="one finite real number"):
        select(frame(), "event", method="tree", metric=lambda y, p: bad)


def test_errors_preserve_context_and_input():
    df = frame()
    original = df.copy(deep=True)
    opt = dict(method="tree", metric=loss)
    with pytest.raises(ValueError, match="Series index"):
        select(df, "event", **opt, metric_data={"amount": df.amount[::-1]})
    for bad in [
        dict(amount=[1]),
        dict(amount="absent"),
        dict(amount=np.ones((len(df), 1))),
        {0: "amount"},
        ["amount"],
    ]:
        with pytest.raises(ValueError, match="metric_data"):
            select(df, "event", **opt, metric_data=bad)
    with pytest.raises(ValueError, match="loss.*metric_data") as exc:
        select(df, "event", **opt)
    assert isinstance(exc.value.__cause__, TypeError)

    def unsafe(y, p, amount):
        amount[0] = 0
        y[0] = 0
        p[0] = 0
        return 1

    with pytest.raises(ValueError, match="unsafe"):
        select(df, "event", method="tree", metric=unsafe, metric_data={"amount": "amount"})
    pd.testing.assert_frame_equal(df, original)
    for f in [select, quick_select, recommend]:
        with pytest.raises(ValueError, match="greater_is_better"):
            f(df, "event", greater_is_better="False")


@dataclass
class Utility:
    multiplier: float

    def __call__(self, y, prob):
        return np.array(self.multiplier * average_precision_score(y, prob))


def test_unhashable_callable_partial_and_mixed_reports():
    df = frame()
    opt = dict(
        features=["signal", "noise"], method=["mi", "tree"], config=Config(extra_metrics=False)
    )
    result = select(df, "event", **opt, metric=Utility(2.0))
    ap = select(df, "event", **opt, metric=partial(average_precision_score))
    builtin = select(df, "event", **opt, metric="ap")
    assert result.loc[result.method == "tree", "metric_name"].eq("Utility").all()
    assert result.loc[result.method == "mi", "metric_name"].isna().all()
    np.testing.assert_allclose(ap.score, builtin.score)
    np.testing.assert_allclose(
        result.score, np.where(result.method == "tree", 2 * ap.score, ap.score)
    )
    assert "ap" not in result.columns
    compact = select(df, "event", **opt, metric=Utility(2.0), columns="compact")
    assert {"metric_name", "greater_is_better"}.issubset(compact)


def test_selector_in_cross_validation_sees_only_training_rows():
    df = frame()
    x = df.drop(columns="event")
    y = df.event
    seen = set()

    def cost(y, p, amount):
        seen.update(amount)
        return loss(y, p, amount=amount)

    selector = MIFSiftSelector(
        method="tree",
        top_k=1,
        positive_label="bad",
        options=dict(metric=cost, metric_data={"amount": "amount"}, greater_is_better=False),
    )
    for tr, va in StratifiedKFold(3).split(x, y):
        seen.clear()
        trained = clone(selector).fit(x.iloc[tr], y.iloc[tr])
        assert seen == set(x.amount.iloc[tr])
        assert trained.transform(x.iloc[va]).columns.tolist() == ["signal"]
        assert seen.isdisjoint(set(x.amount.iloc[va]))


def test_encoder_tuning_metric_uses_inner_rows_only():
    df = frame()
    df["band"] = np.where(df.signal > 0.8, "high", "low")
    tr = np.arange(100, 700)
    va = np.arange(700, 900)
    calls = []

    def cost(y, p, amount):
        calls.append(amount.copy())
        return loss(y, p, amount=amount)

    out = select(
        df,
        "event",
        features=["band"],
        method="boost",
        cv=[(tr, va)],
        config=Config(cat_encoding="auto", cat_metric=cost, iterations=3),
        metric_data={"amount": "amount"},
        greater_is_better=False,
    )
    assert calls
    for v in calls:
        np.testing.assert_array_equal(v, df.amount.to_numpy()[tr[450:]])
    detail = out.encoder_validation.item()[0]
    assert out.encoder.item() == min(detail["scores"], key=detail["scores"].get)
    assert detail["metric_name"] == "cost" and not detail["greater_is_better"]


def test_custom_negative_utility_is_visible_and_escaped():
    pytest.importorskip("matplotlib")
    df = frame()

    def net(y, p, amount):
        return -loss(y, p, amount=amount)

    net.__name__ = "<net_result>"
    out = recommend(
        df,
        "event",
        method=["mi", "boost"],
        metric=net,
        final_metric=net,
        metric_data={"amount": "amount"},
        final_model="boost",
        device="cpu",
        config=Config(iterations=5),
        on_failure="reject",
    )
    assert out.audit.gain.item() > 0
    assert out.audit.score.item() < 0
    assert out.report.feature.isin(["signal", "noise"]).all()
    v = visualize(out)
    fig = v.plot("audit")
    assert fig.axes[0].get_xlim()[0] < out.audit.baseline.item()
    html = v.to_html()
    assert "&lt;net_result&gt;" in html and "<net_result>" not in html
