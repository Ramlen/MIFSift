"""Production preflight must not learn from the new table or the final audit."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

import mifsift as ms
from mifsift.input_checks import _check, capture


def _sample(n=600):
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "amount": rng.lognormal(size=n),
            "channel": rng.choice(["shop", "web"], n),
            "code": rng.choice([1, 2, 3], n),
            "constant": "ignore",
        }
    )


def _gen(frame):
    return ms.FeatureGenerator(keep_original=True, operations=["log"], categorical=["code"]).fit(
        frame
    )


def test_checks_and_reasons_and_no_relearning():
    df = _sample()
    op = _gen(df)
    before = op.transform(df)
    check = op.validate_input(df.drop(columns="constant"), strict=True)
    assert list(check.feature) == op.required_features_ == ["amount", "channel", "code"]
    assert check.status.eq("ok").all() and (check.psi == 0).all()
    assert "shop" not in repr(op._input_profile_)
    new = df.copy()
    new.loc[:199, "amount"] = np.inf
    new["channel"] = pd.Categorical(["unknown"] * len(df))
    new["code"] = new["code"].astype(float)
    result = op.validate_input(new).set_index("feature")
    assert result.loc["amount", "missing"] == pytest.approx(1 / 3)
    assert "more_missing" in result.loc["amount", "reasons"]
    assert "distribution_shift" in result.loc["channel", "reasons"]
    assert "unknown_levels" in result.loc["channel", "reasons"]
    assert result.loc["channel", "unknown_rate"] == 1
    assert result.loc["code", "unknown_rate"] == 0
    with pytest.raises(ValueError, match="unknown_levels"):
        op.validate_input(new, strict=True)
    pd.testing.assert_frame_equal(before, op.transform(df))
    pd.testing.assert_frame_equal(check, pickle.loads(pickle.dumps(op)).validate_input(df))


def test_absent_invalid_and_empty_are_separate_and_duplicates_fail():
    x = _sample()
    op = _gen(x)
    bad = x.drop(columns="channel").assign(code="bogus", amount=None)
    check = op.validate_input(bad).set_index("feature")
    assert check.loc["channel", "reasons"] == ("missing_column",)
    assert check.loc["code", "reasons"] == ("incompatible_type",)
    assert "more_missing" in check.loc["amount", "reasons"]
    with pytest.raises(ValueError, match="unique"):
        op.validate_input(pd.concat([x, x], axis=1))
    assert op.validate_input(x.iloc[:0]).status.eq("warning").all()
    with pytest.raises(NotFittedError):
        ms.AutoSelector().validate_input(x)


def test_high_cardinality_complement_is_not_reported_as_novelty():
    frame = _sample(17500)
    frame["channel"] = np.arange(len(frame)).astype(str)
    op = _gen(frame)
    check = op.validate_input(frame).set_index("feature")
    assert (check.n_checked == 8192).all() and (check.n_reference == 8192).all()
    assert check.loc["channel", "outside_rate"] > 0.9
    assert np.isnan(check.loc["channel", "unknown_rate"])
    assert np.all(op.validate_input(frame, sample_size=111).n_checked == 111)


def test_discovery_only_no_embedded_indices_and_no_audit_reference():
    frame = _sample(1200)[["amount"]]
    y = (frame.amount > 1).astype(int).to_numpy(copy=True)
    y[::37] = 1 - y[::37]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
        model = ms.auto_select(frame, y, effort="light", generation="off")
        other = frame.copy()
        other.iloc[-120:, 0] *= 100
        model2 = ms.auto_select(other, y, effort="light", generation="off")
    assert model.required_features_ == ["amount"]
    assert model._input_profile_ == model2._input_profile_
    assert model._input_profile_[0].n <= model.sample_["discovery_end"]
    assert not hasattr(model, "_profile_rows_")
    result = model.validate_input(other.iloc[-120:]).iloc[0]
    assert result.status == "warning" and result.psi > 1


def test_vectors_lengths_keys_and_timestamp_kinds():
    df = pd.DataFrame(
        dict(
            vector=[[1, 2], None],
            series=[[1], [2, 3]],
            key=["u", "v"],
            t=pd.date_range("2020", periods=2, tz="UTC"),
        )
    )
    fields = capture(
        df, list(df), vectors={"vector": 2}, arrays=["series"], clocks=["t"], identifiers=["key"]
    )
    assert fields[2].keys == () and fields[3].kind == "aware"
    for field in fields:
        assert _check(field, df, slice(None), 0, 0, 0)["status"] == "ok"
    df.at[0, "vector"] = [12]
    df["t"] = df.t.dt.tz_localize(None)
    df["series"] = 1
    for i in [0, 1, 3]:
        assert _check(fields[i], df, slice(None), 1, 1, 1)["status"] == "error"


@pytest.mark.parametrize(
    "opts",
    [
        dict(strict="raise"),
        dict(max_psi=np.nan),
        dict(max_missing_increase=-1),
        dict(max_unknown_rate=2),
        dict(sample_size=True),
        dict(sample_size=0),
    ],
)
def test_control_validation(opts):
    df = _sample()
    with pytest.raises(ValueError):
        _gen(df).validate_input(df, **opts)


def test_arrays_and_rule_inputs():
    x = _sample().drop(columns=["channel", "constant"]).to_numpy()
    gen = ms.FeatureGenerator(operations=["product"]).fit(x)
    assert len(gen.validate_input(x, strict=True)) == 2
    with pytest.raises(ValueError, match="number"):
        gen.validate_input(x[:, :1])
    op = ms.RuleSelector(budget=50, top_k=1).fit(x, (x[:, 0] > 3).astype(int))
    assert len(op.validate_input(x, strict=True)) == len(op.required_features_) > 0
    del op._input_profile_
    with pytest.raises(ValueError, match="Refit"):
        op.validate_input(x)


@pytest.mark.parametrize("dtype", ["uint64", "UInt64", "category", object])
def test_numeric_levels_retain_exact_large_keys(dtype):
    base = 2**60
    s = pd.Series([base, base + 1, base + 2] * 10, dtype=dtype)
    ref = capture(pd.DataFrame({"n": s}), ["n"], categorical=["n"])[0]
    assert len(ref.keys) == 3
    frame = pd.DataFrame({"n": pd.Series([base + 2, base + 3, base + 4], dtype=dtype)})
    check = _check(ref, frame, slice(None), 1, 100, 0.1)
    assert check["unknown_rate"] == pytest.approx(2 / 3)
    assert "unknown_levels" in check["reasons"]


def test_numeric_level_negative_zero_and_uint64_max_not_negative_one():
    s = pd.Series([-1, 0, 1, -1], dtype="Int64")
    ref = capture(pd.DataFrame({"n": s}), ["n"], categorical=["n"])[0]
    for values, expected in (([-0.0, 1.0], 0.0), ([2**64 - 1], 1.0)):
        check = _check(ref, pd.DataFrame({"n": values}), slice(None), 1, 100, 0.1)
        assert check["unknown_rate"] == expected
