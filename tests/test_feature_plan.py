"""Round trips on the actual scoring path, including CLI and bad inputs."""

import json
import pickle
import sys
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

import mifsift as ms
from mifsift.__main__ import main


def _x(n=1700):
    rng = np.random.default_rng(42)
    x = pd.DataFrame(
        dict(
            a=rng.normal(size=n),
            b=rng.normal(size=n),
            n=pd.array(rng.integers(10, size=n), dtype="Int64"),
            tag=pd.Categorical(rng.choice(["раз", "two", "x' \n <script>"], n)),
            alt=rng.choice(["two", "other", None], n),
        )
    )
    x.loc[::13, "n"] = None
    return x


def test_table_json_roundtrip_on_all_scalar_recipes(tmp_path):
    x = _x()
    path = tmp_path / "portable.json"
    op = ms.FeatureGenerator(effort="heavy", keep_original=True).fit(x)
    plan = op.export_plan(path)
    assert plan == ms.FeaturePlan.load(path) == ms.FeaturePlan(plan.to_json())
    assert plan == pickle.loads(pickle.dumps(plan))
    assert "outputs=" in repr(plan)
    assert all(c not in plan.to_json() for c in ["_input_profile_", "training_rows", "pickle"])
    with pytest.raises(FileExistsError):
        op.export_plan(path)
    with pytest.raises(FrozenInstanceError):
        plan._nodes = ()
    assert list(plan.get_feature_names_out()) == list(op.get_feature_names_out())
    for method in [None, ["xor", "both", "same", "log_ratio", "relative_gap"]]:
        if method:
            op = ms.FeatureGenerator(operations=method, keep_original=True).fit(x)
            plan = op.export_plan()
            assert set(method) <= set(plan.report_.operation)
        query = x.iloc[::3].copy()
        query.index = np.arange(len(query)) // 2
        query["tag"] = query.tag.astype(object)
        query.iloc[0, query.columns.get_loc("tag")] = "unseen"
        query.iloc[::19, 0] = np.inf
        frozen = op.transform(query)
        pd.testing.assert_frame_equal(plan.transform(query), frozen, check_exact=True)
        for source in (query, (query.iloc[i : i + 17] for i in range(0, len(query), 17))):
            blocks = plan.transform_batches(source, batch_size=11)
            pd.testing.assert_frame_equal(pd.concat(blocks), frozen, check_exact=True)
        assert plan.report_.formula.str.len().min() > 0
        pd.testing.assert_frame_equal(plan.transform(query.iloc[:0]), frozen.iloc[:0])


def test_rule_levels_missing_and_numeric():
    x = _x()
    y = ((x.tag == "two") & (x.a > 0.1) | x.n.isna()).astype(int)
    op = ms.RuleSelector(budget=200, top_k=5, method="mi").fit(x, y)
    plan = op.export_plan()
    assert len(plan.report_) and plan.report_.operation.eq("rule").all()
    pd.testing.assert_frame_equal(op.transform(x), plan.transform(x[plan.required_features_]))
    assert (plan.transform(x).dtypes == np.uint8).all()


def test_auto_minimal_inputs_and_no_target():
    rng = np.random.default_rng(42)
    data = pd.DataFrame(rng.normal(size=(4200, 79)), columns=[f"x{i}" for i in range(79)])
    data["target"] = ((data.x52 > 0) ^ (data.x73 > 0)).astype(int)
    op = ms.auto_select(data, "target", effort="light")
    plan = op.export_plan()
    assert set(plan.required_features_) == {"x52", "x73"}
    assert "target" not in plan.to_json()
    pd.testing.assert_frame_equal(op.transform(data), plan.transform(data[["x73", "x52"]]))
    with pytest.raises(ValueError, match="Missing"):
        plan.transform(data[["x52"]])
    with pytest.raises(ValueError, match="Incompatible type"):
        plan.transform(data.assign(x73="one"))
    with pytest.raises(ValueError, match="DataFrame"):
        plan.transform(data.to_numpy())
    with pytest.raises(ValueError, match="batch_size"):
        list(plan.transform_batches(data, batch_size=False))


def test_integer_columns_and_unsafe_looking_names_are_data():
    x = _x()[["a", "b"]]
    for names in [[1, 2], ["__import__('sys').exit()", "b or True"]]:
        x.columns = names
        model = ms.FeatureGenerator(keep_original=True).fit(x)
        plan = model.export_plan()
        assert plan.required_features_ == names
        pd.testing.assert_frame_equal(plan.transform(x), model.transform(x))


def test_stateful_export_is_explicitly_rejected(tmp_path):
    x = _x()
    op = ms.FeatureGenerator(effort="medium", feature_set="all", operations=["geometry"])
    op.fit(x[["a", "b"]], (x.a > 0).astype(int))
    with pytest.raises(ValueError, match="fitted transform"):
        op.export_plan(tmp_path / "bank.json")
    assert not list(tmp_path.iterdir())


def _example():
    return json.loads(
        ms.FeatureGenerator(operations="product").fit(_x()[["a", "b"]]).export_plan().to_json()
    )


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(format="mifsift-features/2"),
        lambda d: d.update(imports=["os"]),
        lambda d: d.update(outputs=[]),
        lambda d: d["outputs"].append(d["outputs"][0]),
        lambda d: d["outputs"][0].update(op="eval"),
        lambda d: d["outputs"][0].update(sources=["b"]),
        lambda d: d["outputs"][0].update(sources=["a", "c"]),
        lambda d: d["outputs"][0].update(level=42),
        lambda d: d["outputs"][0].update(name="a"),
        lambda d: d["outputs"][0].update(op="rule", level=[["=", 1, False]]),
        lambda d: d["outputs"][0].update(op="rule", level=[["=", None, False], ["exec", 2, True]]),
        lambda d: d["outputs"][0].update(op="xor", level=[["gt", np.nan], ["eq", 2]]),
        lambda d: d["outputs"][0].update(op="both", level=[["x", 0], ["eq", 2]]),
        lambda d: d["inputs"][0].update(kind="text"),
        lambda d: d["inputs"][0].update(coerce="yes"),
        lambda d: d["inputs"].append(d["inputs"][0]),
    ],
)
def test_bad_plan_fails_closed(change):
    d = _example()
    change(d)
    with pytest.raises(ValueError):
        ms.FeaturePlan(json.dumps(d))


def test_size_and_duplicate_key():
    with pytest.raises(ValueError, match="Duplicate"):
        ms.FeaturePlan('{"format": 1, "format": 2}')
    with pytest.raises(ValueError, match="8 MiB"):
        ms.FeaturePlan(" " * (8 * 1024**2 + 1))


def test_cli_learn_then_replay(tmp_path, monkeypatch, capsys):
    x = _x()[["a", "b"]]
    x["target"] = (x.a * x.b < 0).astype(int)
    csv = tmp_path / "train.csv"
    x.to_csv(csv, index=False)
    plan = tmp_path / "plan.json"
    out = tmp_path / "results.csv"
    report = tmp_path / "fit.html"

    def call(*args):
        monkeypatch.setattr(sys, "argv", ["mifsift", str(csv), *map(str, args)])
        main()
        return json.loads(capsys.readouterr().out)

    result = call("--target", "target", "--output", report, "--export-plan", plan)
    assert result["plan"] == str(plan) and report.exists()
    frozen = ms.FeaturePlan.load(plan)
    x.drop(columns="target").to_csv(csv, index=False)
    replay = ["--apply-plan", plan, "--output", out, "--batch-size", "47"]
    meta = call(*replay)
    assert meta["rows"] == len(x)
    assert meta["features"] == result["features"]
    pd.testing.assert_frame_equal(pd.read_csv(out), frozen.transform(pd.read_csv(csv)))
    with pytest.raises(SystemExit):
        call(*replay)
    assert len(pd.read_csv(out)) == len(x)


@pytest.mark.parametrize(
    "csv_text",
    [
        "a,b\n1,2\n3,4\n5,bad\n",
        "a,b,a\n1,2,3\n",
        "b,c\n2,3\n",
        "a,b\n0,1,2\n3,4,5\n",
        "a,b,ignored\n1,2,3\n2,3\n",
        "a,b\n1,2\n3,4\n5,6,7\n",
        'a,b\n1,2\n3,"4\n',
        "a,b\n1,2\n3,4\x00\n",
    ],
)
def test_failed_csv_replay_leaves_no_output(tmp_path, monkeypatch, csv_text):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(_example()))
    csv = tmp_path / "x.csv"
    csv.write_text(csv_text)
    out = tmp_path / "result.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        ["mifsift", str(csv), "--apply-plan", str(path), "--output", str(out), "--batch-size", "2"],
    )
    with pytest.raises(SystemExit):
        main()
    assert set(tmp_path.iterdir()) == {csv, path}


def test_fit_cli_label_and_strict_guard(tmp_path, monkeypatch, capsys):
    path = tmp_path / "data.csv.gz"
    out = tmp_path / "summary.html"
    plan = tmp_path / "cols.json"
    data = _x()[["a", "b"]]
    data["event"] = np.where(data.a > 1, "fraud", "normal")

    def invoke():
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "mifsift",
                str(path),
                "--target",
                "event",
                "--positive-label",
                "fraud",
                "--generation",
                "off",
                "--search-mode",
                "full",
                "--review",
                "auto",
                "--on-unconfirmed",
                "raise",
                "--output",
                str(out),
                "--export-plan",
                str(plan),
            ],
        )
        main()

    data.to_csv(path, index=False)
    invoke()
    result = json.loads(capsys.readouterr().out)
    assert result["positive_label"] == "fraud" and result["decision"] == "confirmed"
    assert out.exists() and plan.exists()
    out, plan = tmp_path / "rejected.html", tmp_path / "rejected.json"
    idx = data.index[-240:]
    data.loc[idx, "event"] = np.where(data.loc[idx, "a"] <= 1, "fraud", "normal")
    data.to_csv(path, index=False)
    with pytest.raises(SystemExit) as exc:
        invoke()
    assert exc.value.code == 2 and "unconfirmed" in capsys.readouterr().err
    assert not out.exists() and not plan.exists()


def test_training_rejects_mangled_names(tmp_path, monkeypatch, capsys):
    path = tmp_path / "train.csv"
    path.write_text("x,x,y\n1,2,1\n2,3,0\n")
    out = tmp_path / "report.html"
    monkeypatch.setattr(sys, "argv", ["mifsift", str(path), "--target", "y", "--output", str(out)])
    with pytest.raises(SystemExit):
        main()
    assert "unique" in capsys.readouterr().err and not out.exists()


def _raw_plan(roles):
    return json.dumps(
        dict(
            format="mifsift-features/1",
            producer=ms.__version__,
            inputs=[dict(name=k, kind=v, coerce=False) for k, v in roles.items()],
            outputs=[dict(name=k, op="raw", sources=[k], level=None) for k in roles],
        )
    )


@pytest.mark.parametrize("size", [1, 2, 256])
def test_exact_csv_fields_and_nonstandard_na_token(tmp_path, monkeypatch, size):
    plan = tmp_path / "input.json"
    plan.write_text(_raw_plan(dict(id="number", code="text", price="number", signed="number")))
    x = tmp_path / "x.csv"
    x.write_text(
        "code,id,signed,price\n"
        "001,18446744073709551615,-9223372036854775808,0.30000000000000004\n"
        "NA,?,9007199254740993,0.1\n"
        "?,9007199254740993,?,?\n",
        encoding="utf-8",
    )
    out = tmp_path / "out.csv"
    types = dict(code="string", id="UInt64", signed="Int64", price="float64")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mifsift",
            str(x),
            "--apply-plan",
            str(plan),
            "--output",
            str(out),
            "--batch-size",
            str(size),
            "--csv-types",
            json.dumps(types),
            "--na-token",
            "?",
        ],
    )
    main()
    assert out.read_text().splitlines() == [
        "id,code,price,signed",
        "18446744073709551615,001,0.30000000000000004,-9223372036854775808",
        "?,NA,0.1,9007199254740993",
        "9007199254740993,?,?,?",
    ]


@pytest.mark.parametrize(
    ("types", "bad"),
    [
        ('{"a":"UInt64"}', "-1"),
        ('{"a":"UInt64"}', "18446744073709551616"),
        ('{"a":"Int64"}', "1.0"),
        ('{"a":"Int64"}', "-9223372036854775809"),
        ('{"a":"Int64"}', "9223372036854775808"),
        ('{"a":"Int64"}', "9999999999999999999999999"),
        ('{"a":"Int64","a":"Float64"}', "1"),
        ('{"a":"object"}', "1"),
        ("[]", "1"),
        ('{"a":"Int64"}', "1e10"),
        ('{"misspelt":"Int64"}', "1"),
    ],
)
def test_invalid_csv_type_does_not_publish_partial_file(tmp_path, monkeypatch, types, bad):
    plan = tmp_path / "input.json"
    plan.write_text(_raw_plan(dict(a="number")))
    x = tmp_path / "x.csv"
    x.write_text("a\n1\n" + bad + "\n")
    output = tmp_path / "pred.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mifsift",
            str(x),
            "--apply-plan",
            str(plan),
            "--output",
            str(output),
            "--batch-size",
            "1",
            "--csv-types",
            types,
        ],
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert set(tmp_path.iterdir()) == {x, plan}


def test_cli_train_preserves_nominal_levels_with_leading_zeros(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(42)
    x = pd.DataFrame(dict(code=rng.choice(["001", "002", "003", "004"], 2200)))
    x["target"] = x.code.isin(["001", "004"]).astype(int)
    x.loc[::13, "target"] = 1 - x.target.iloc[::13]
    data, output, plan = (tmp_path / name for name in ("data.csv", "report.html", "p.json"))
    x.to_csv(data, index=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mifsift",
            str(data),
            "--target",
            "target",
            "--csv-types",
            '{"code":"string"}',
            "--generation",
            "off",
            "--output",
            str(output),
            "--export-plan",
            str(plan),
        ],
    )
    main()
    assert json.loads(capsys.readouterr().out)["features"] == ["code"]
    assert ms.FeaturePlan.load(plan).input_schema_.kind.tolist() == ["text"]
