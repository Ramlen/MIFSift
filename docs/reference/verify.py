"""Дополнительные интеграционные проверки. Нужна установка .[all]."""

import os
import tempfile
import warnings
from contextlib import redirect_stdout
from dataclasses import replace
from io import BytesIO, StringIO
from unittest.mock import patch

import history
import numpy as np
import pandas as pd
from catalog import DATA
from pages import build_pages
from reports import REASONS, TABLES

import mifsift as ms
from mifsift.normalization import MODES


def validate(table, name):
    source = "report" if name == "sequence_report" else name
    known = {key for _, group in TABLES[source] for keys in group for key in keys.split()}
    if name == "sequence_report":
        known.update(
            word
            for key in history.REPORT | history.DECISION | history.SEGMENT_FIELDS
            for word in key.split()
        )
    unknown = set(table.columns) - known
    if unknown:
        raise ValueError(f"{name}: {sorted(unknown)}")
    if name == "report":
        missing = set(table.reason.dropna()) - {s for keys in REASONS for s in keys.split()}
        if missing:
            raise ValueError(f"Unknown reasons: {sorted(missing)}")


def scenarios(df):
    cfg = ms.Config(
        iterations=3, neural_steps=4, gate_steps=4, neural_batch_size=64, mrmr_trace=True
    )
    table = ms.select(
        df,
        "fraud",
        conditional=["amount"],
        method=list(ms.METHODS),
        device="cpu",
        cv=2,
        p_value=True,
        n_bootstrap=4,
        config=cfg,
    )
    validate(table, "report")
    if set(table.method) != set(ms.METHODS):
        raise ValueError("Missing method")
    for mode in ("search", "tournament", "conditional_tournament", "quick"):
        if mode == "quick":
            result = ms.quick_select(
                df, "fraud", device="cpu", return_report=True, p_value=True, n_bootstrap=4
            )
        else:
            result = ms.recommend(
                df,
                "fraud",
                method=["mi", "anova", "extra_trees"],
                strategy=mode,
                conditional=["amount"] if mode == "conditional_tournament" else [],
                device="cpu",
                cv=2,
                config=cfg,
                elimination=mode != "search",
                final_model="boost",
            )
        for key in ("report", "ranking", "overview", "search", "audit"):
            validate(getattr(result, key), key)
    print(f"Checked {len(ms.METHODS)} selectors and 4 recommendation scenarios.")


def custom_scenarios(df):
    """Keep the examples aligned with the actual callback and report contracts."""
    data = df.assign(amount=df.amount.fillna(0.0))
    cfg = ms.Config(iterations=3, repeats=2)

    def cost(y_true, y_score, *, amount):
        assert y_true.ndim == y_score.ndim == amount.ndim == 1
        assert len(y_true) == len(y_score) == len(amount)
        assert np.all((y_score >= 0.0) & (y_score <= 1.0))
        return float(np.mean((1 + amount) * (y_true - y_score) ** 2))

    options = dict(metric_data={"amount": "amount"}, greater_is_better=False)
    screening = ms.select(
        data,
        "fraud",
        method=["tree", "boost", "newton", "catboost", "catboost_batch", "permutation", "loco"],
        metric=cost,
        device="cpu",
        cv=2,
        config=cfg,
        p_value=True,
        n_bootstrap=16,
        **options,
    )
    validate(screening, "report")
    assert "amount" not in set(screening.feature)
    assert screening.metric.eq("delta_custom").all()
    assert screening.metric_name.eq("cost").all()
    assert not screening.greater_is_better.any()
    np.testing.assert_allclose(screening.score, screening.delta_custom, atol=1e-10)
    np.testing.assert_allclose(
        screening.delta_custom, screening.base_custom - screening.custom, atol=1e-10
    )

    final = ms.recommend(
        data,
        "fraud",
        method=["mi", "boost"],
        metric="logloss",
        final_metric=cost,
        final_model="boost",
        cv=2,
        device="cpu",
        config=cfg,
        **options,
    )
    for key in ("report", "ranking", "overview", "search", "audit"):
        validate(getattr(final, key), key)
    for frame in (final.overview, final.search, final.audit):
        assert frame.metric.eq("custom").all()
        assert frame.metric_name.eq("cost").all()
        assert not frame.greater_is_better.any()
    row = final.audit.iloc[0]
    assert row.metric == "custom" and row.metric_name == "cost"
    np.testing.assert_allclose(row.gain, row.baseline - row.score, atol=1e-10)
    quick = ms.quick_select(
        data,
        "fraud",
        features=["velocity", "channel", "noise"],
        return_report=True,
        metric=cost,
        metric_data={"amount": data.amount},
        greater_is_better=False,
        device="cpu",
        max_rows=1500,
        budget=2,
        on_failure="reject",
    )
    for key in ("report", "ranking", "overview", "search", "audit"):
        validate(getattr(quick, key), key)
    row = quick.audit.iloc[0]
    np.testing.assert_allclose(row.gain, row.baseline - row.score, atol=1e-10)

    selector = ms.MIFSiftSelector(
        method="boost",
        options={"metric": cost, **options},
        device="cpu",
        config=ms.Config(cat_metric=cost, cat_encoding="auto", iterations=3),
    )
    selector.fit(data.drop(columns="fraud"), data.fraud)
    validate(selector.report_, "report")
    assert "amount" not in set(selector.report_.feature)

    named = ms.select(
        data,
        "fraud",
        features=["amount", "velocity"],
        method="tree",
        metric=cost,
        device="cpu",
        cv=2,
        config=cfg,
        **options,
    )
    assert set(named.feature) == {"amount", "velocity"}
    # Using row-aligned values as an array must give the same criterion.
    vector = ms.select(
        data,
        "fraud",
        features=["amount", "velocity"],
        method="tree",
        metric=cost,
        device="cpu",
        cv=2,
        config=cfg,
        metric_data={"amount": data.amount.to_numpy()},
        greater_is_better=False,
    )
    np.testing.assert_allclose(vector.score, named.score)

    def class_cost(y_true, y_score):
        assert y_score.shape == (len(y_true), 3)
        return float(np.mean(1 - y_score[np.arange(len(y_true)), y_true]))

    table = ms.select(
        data[["velocity", "noise"]],
        np.arange(len(data)) % 3,
        method=["tree", "boost", "permutation", "loco"],
        cv=2,
        metric=class_cost,
        greater_is_better=False,
        config=cfg,
        device="cpu",
    )
    validate(table, "report")
    np.testing.assert_allclose(table.score, table.base_custom - table.custom, atol=1e-10)
    print("Checked custom metrics, directions, multiclass, metadata and selector integration.")


def information_scenarios(df):
    """Verify displayed scales and the additive identity before rank filtering."""
    settings = dict(
        data=df,
        target="fraud",
        features=["velocity", "channel", "noise"],
        conditional=["amount"],
        device="cpu",
    )
    methods = ["mi", "stats", "pair_mi", "unique_mi", "shapley_mi"]
    for mode in MODES:
        cfg = ms.Config(bins=2, mi_normalization=mode, mi_report_all=True)
        frame = ms.select(**settings, method=methods, config=cfg, p_value=True, n_bootstrap=16)
        validate(frame, "report")
        for key in MODES:
            assert "score_" + key in frame
        assert frame.mi_normalization.eq(mode).all()
        np.testing.assert_allclose(frame.score, frame["score_" + mode], atol=1e-12)
        columns = frame[frame.method.isin(("mi", "stats"))]
        np.testing.assert_allclose(columns.nmi, columns.mi / columns.target_entropy, atol=1e-12)
        np.testing.assert_allclose(columns.score_none, columns.mi - columns.null_mi, atol=1e-12)
        unique = frame[frame.method == "unique_mi"]
        shares = frame[frame.method == "shapley_mi"]
        np.testing.assert_allclose(
            unique.unique_mi + unique.without_mi, unique.joint_mi, atol=1e-12
        )
        np.testing.assert_allclose(
            shares.criterion_nats.sum(), shares.joint_mi - shares.joint_null_mi, atol=1e-12
        )
        np.testing.assert_allclose(shares.shapley_mi.sum(), shares.joint_mi, atol=1e-12)
        if mode in ("target", "none"):
            np.testing.assert_allclose(shares.score.sum(), shares.joint_score, atol=1e-12)
        assert shares.shapley_exact.all() and shares.shapley_se.eq(0).all()
        assert unique.p_method.str.startswith("unique_").all()
        assert shares.p_method.str.startswith("shapley_endpoints_").all()
        for table in (unique, shares):
            assert table.resamples.eq(16).all()
            assert table.ci_method.eq("vector_stratified_absolute_bootstrap").all()
    sampled = ms.select(
        **settings,
        method="shapley_mi",
        config=ms.Config(bins=2, shapley_exact_max=0, shapley_permutations=12),
    )
    validate(sampled, "report")
    assert not sampled.shapley_exact.any()
    assert sampled.shapley_permutations.eq(12).all()
    np.testing.assert_allclose(sampled.score.sum(), sampled.joint_score, atol=1e-12)
    # Within each stratum the columns encode the same levels, but the
    # mapping changes from identity to complementation between strata.
    z = np.arange(len(df)) % 2
    signal = (df.velocity.to_numpy() > 1).astype(int)
    copies = df.assign(original=signal, recoded=signal ^ z, stratum=z)
    aliases = ms.select(
        copies,
        "fraud",
        features=["original", "recoded"],
        conditional=["stratum"],
        categorical=["original", "recoded", "stratum"],
        device="cpu",
        method=["unique_mi", "shapley_mi"],
        config=ms.Config(bins=2, shapley_exact_max=0, shapley_permutations=1),
    )
    assert aliases[aliases.method == "unique_mi"].redundant.all()
    shared = aliases[aliases.method == "shapley_mi"].set_index("feature")
    assert shared.loc["recoded", "vector_duplicate_of"] == "original"
    np.testing.assert_allclose(shared.score, shared.joint_score / 2, atol=1e-12)
    assert shared.shapley_se.isna().all()
    mixed = ms.recommend(
        **settings,
        method=["unique_mi", "shapley_mi"],
        config=ms.Config(bins=2),
        final_model="boost",
        on_failure="reject",
    )
    validate(mixed.report, "report")
    print(f"Checked {len(MODES)} MI scales, conditional contributions and Shapley additivity.")


def wide_scenarios(df):
    """Compare refits and paired mask scores without equating their scales."""
    data = df.assign(extra=df.index.to_numpy() % 7)
    options = dict(
        data=data,
        target="fraud",
        features=["velocity", "channel", "noise", "extra"],
        conditional=["amount"],
        cv=2,
        device="cpu",
    )
    cfg = ms.Config(
        loco_model="tree",
        cat_encoding="onehot",
        neural_batch_size=64,
        neural_steps=5,
        mask_batch_size=2,
        hidden=8,
        mi_normalization="none",
    )
    result = ms.select(
        **options, method=["loco", "masked_mine"], config=cfg, p_value=True, n_bootstrap=32
    )
    validate(result, "report")
    assert len(result) == 8 and result.folds.eq(2).all()
    assert result.n_scored.eq(len(data)).all()
    assert "mi_denominator" not in result
    for column in ["p_value", "q_value", "ci_low", "ci_high"]:
        assert np.isfinite(result[column]).all()
    refit = result[result.method == "loco"].set_index("feature")
    assert refit.comparison.eq("leave_one_covariate_out").all()
    assert refit.loco_model.eq("tree").all()
    assert refit.loc["channel", "encoded_columns"] > 1
    np.testing.assert_allclose(refit.score, refit.base_logloss - refit.logloss, atol=1e-12)
    np.testing.assert_allclose(
        refit.batch_delta_logloss, refit.original_logloss - refit.logloss, atol=1e-12
    )
    masked = result[result.method == "masked_mine"]
    assert masked.metric.eq("masked_delta_over_hy").all()
    assert masked.conditioning.eq("protected_inputs").all()
    # Ten slots across four candidates leave eight usable slots under equal allocation.
    assert masked.single_mask_steps.eq(2).all()
    np.testing.assert_allclose(
        masked.masked_delta_nats, masked.critic - masked.reference_critic, atol=1e-12
    )
    np.testing.assert_allclose(masked.masked_joint_nats, masked.masked_joint_nats.iloc[0])

    single = ms.select(
        data, "fraud", features=["velocity"], method="masked_mine", cv=2, device="cpu", config=cfg
    )
    assert single.single_mask_steps.eq(0).all()
    assert single.reference_critic.eq(0).all()
    np.testing.assert_allclose(single.masked_delta_nats, single.masked_joint_nats)
    protected = ms.select(**{**options, "features": ["velocity"]}, method="masked_mine", config=cfg)
    assert protected.single_mask_steps.eq(cfg.neural_steps).all()
    for steps, width, count in [(1, 1, 1), (2, 8, 2)]:
        # Cover both accumulated gradients and an oversized mask block.
        check = ms.select(
            **options,
            method="masked_mine",
            config=replace(cfg, neural_steps=steps, mask_batch_size=width),
        )
        assert check.single_mask_steps.eq(count).all() and np.isfinite(check.score).all()

    external = ms.select(
        **options,
        method=["loco", "masked_mine"],
        baseline=np.log(data.amount.fillna(1.0)) - 6,
        metric="ap",
        config=cfg,
    )
    validate(external, "report")
    assert set(external.conditioning) == {"external_calibrated", "external_margin"}
    refit = external[external.method == "loco"]
    np.testing.assert_allclose(refit.score, refit.ap - refit.base_ap, atol=1e-12)

    multiclass = ms.select(
        data[["velocity", "channel", "noise"]],
        np.arange(len(data)) % 3,
        method=["loco", "masked_mine"],
        config=cfg,
        cv=2,
        device="cpu",
    )
    validate(multiclass, "report")
    assert len(multiclass) == 6 and np.isfinite(multiclass.score).all()
    print(
        "Checked LOCO refits and masked critic under conditional, external and multiclass inputs."
    )


def sequence_scenarios():
    """Check time boundaries and report fields on the same fixtures as the examples."""
    ns = {}
    exec(history.DATA, ns)
    events, cells = ns["events"], ns["cells"]
    args = dict(
        sequences=["amount"], entity="client", time="at", windows=[3], method="mi", device="cpu"
    )
    X = events.drop(columns="fraud")
    y = events.fraud
    # Training labels depend on the previous amount. A tie must not change its peer's past.
    fs = ms.SequenceSelector(**args, aggregations=["last"]).fit(X.iloc[:1800], y.iloc[:1800])
    assert fs.selected_features_ == ["amount__last__3"]
    expected = X.groupby("client").amount.shift().to_numpy()
    future = fs.transform(X.iloc[1800:], context=X.iloc[:1800])
    np.testing.assert_allclose(future.iloc[:, 0], expected[1800:])
    assert future.index.equals(X.index[1800:])
    assert list(fs.get_feature_names_out()) == list(future)
    tied = X.iloc[[0, 8, 16, 24]].copy()
    tied.iloc[:, tied.columns.get_loc("amount")] = [1.0, 2.0, 3.0, 4.0]
    tied.loc[16, "at"] = tied.loc[8, "at"]
    np.testing.assert_allclose(fs.transform(tied).iloc[:, 0], [np.nan, 1, 1, 3])
    with np.testing.assert_raises(ValueError):
        fs.transform(tied.iloc[2:], context=tied.iloc[:2])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        table = ms.select_sequences(
            events,
            "fraud",
            **args,
            current=True,
            aggregations="all",
            feature_set="all",
            config=ms.Config(feature_batch_size=3),
            p_value=True,
            n_bootstrap=4,
        )
    assert any("Overlapping histories" in str(w.message) for w in caught)
    assert set(table.aggregation) == set(
        history.AGGREGATIONS | history.CURRENT | history.CHANGES | history.KERNELS
    )
    assert table.attrs["n_candidates"] == len(table)
    assert {"p_value", "q_value", "ci_low", "ci_high"} <= set(table)
    assert len(table.attrs["features_to_add"]) <= 5
    sparse = ms.select_sequences(events, "fraud", **args, aggregations=["last"], min_coverage=1.0)
    assert sparse.reason.iat[0] == "low_coverage" and not sparse.selected.any()
    direct = ms.select_sequences(
        events,
        "fraud",
        ["amount"],
        entity="client",
        time="at",
        method="mi",
        windows=["1h"],
        aggregations=["mean", "max"],
        device="cpu",
    )
    assert direct.selected.all()
    np.testing.assert_allclose(direct.score, direct.score.iat[0])

    # A lag released exactly at query time becomes available only at a later event.
    lag_args = dict(
        method="transfer_entropy",
        aggregations=["last"],
        time="at",
        windows=[3],
        label_delay="40min",
        device="cpu",
    )
    lag = ms.select_sequences(events, "fraud", ["amount"], entity="client", **lag_args)
    assert lag.label_coverage.iat[0] == (len(events) - 16) / len(events)
    assert lag.transfer_entropy.iat[0] == lag.mi.iat[0]
    reversed_cells = cells.copy()
    for col in ["past", "when", "labels"]:
        reversed_cells[col] = reversed_cells[col].map(lambda v: v[::-1])
    other = ms.select_sequences(
        reversed_cells,
        "fraud",
        ["past"],
        timestamps="when",
        target_history="labels",
        order="newest_first",
        **lag_args,
    )
    np.testing.assert_allclose(lag.score, other.score, atol=1e-12)

    # Recreate an explicit split, preserving the original row positions.
    controlled = ms.select_sequences(
        events,
        "fraud",
        ["amount"],
        entity="client",
        time="at",
        windows=[3, "1h"],
        aggregations=["mean", "max"],
        method="auto",
        final_methods=["mi", "mrmr"],
        top_k=2,
        split=np.split(np.arange(len(events)), [1440, 1920]),
        label_delay="5min",
        on_failure="reject",
        device="cpu",
    )
    assert controlled.attrs["n_discovery"] == 1439
    assert controlled.attrs["features_to_add"] == list(
        controlled.loc[controlled.selected, "feature"]
    )
    assert controlled.attrs["audit"]["decision"] == controlled.decision.iat[0]
    assert set(controlled.window_kind) == {"events", "time"}
    assert controlled.attrs["audit"]["n_selector_evaluations"] == 2
    duplicate = controlled[controlled.reason == "duplicate_window"]
    assert len(duplicate) == 1 and not duplicate.shortlisted.any()
    assert duplicate.duplicate_of.iat[0] in set(controlled.loc[controlled.shortlisted, "feature"])
    assert set(controlled.attrs) <= set(history.ATTRS)
    for report in (table, lag, controlled):
        validate(report, "sequence_report")
    print(
        f"Checked {len(table)} history operations, strict event and release times, context and audit."
    )


def segment_scenarios():
    """Exercise documented scopes and missing values on fixed and changing keys."""
    # The first period favors POS. Later rows make ATM more common overall.
    i = np.arange(1000)
    active = (i < 600) & (i % 3 != 0)
    y = (active ^ (i % 7 == 0)).astype(int)
    X = pd.DataFrame(
        {
            "past": [[10, 20, 30, 40, 50] for _ in i],
            "channels": [["pos" if flag else "atm"] * 5 for flag in active],
            "channel": "pos",
        }
    )
    args = dict(
        sequences=["past"], windows=[2], aggregations=[], method="mi", top_k=None, device="cpu"
    )
    fixed = ms.SequenceSelector(
        **args,
        segments={"channels": ["pos"]},
        segment_window="both",
        segment_aggregations=["count", "sum", "count_share", "sum_share"],
    ).fit(X, y)
    validate(fixed.report_, "sequence_report")
    assert set(fixed.report_.segment_mode) == {"fixed"}
    assert fixed.report_.match_rate.eq(active.mean()).all()
    assert fixed.report_.coverage.eq(1).all()
    sample = pd.DataFrame(
        {
            "past": [[10, 20, 30, 40, 50], [10, 20], [np.nan, 50], [10, 20, 30, 40, 50], [1, -1]],
            "channels": [
                ["pos", "atm", "atm", "pos", "atm"],
                ["atm", "atm"],
                ["pos", "atm"],
                ["atm", "atm", "atm", "pos", "atm"],
                ["pos", "atm"],
            ],
            "channel": ["pos", None, "pos", "pos", "pos"],
        }
    )
    out = fixed.transform(sample)
    names = fixed.report_.set_index(["segment_window", "aggregation"]).feature
    assert len(out.columns) == 8
    for scope, expected in {
        "global": [1, 40, 1 / 2, 40 / 90],
        "segment": [2, 50, 2 / 5, 50 / 150],
    }.items():
        cols = [names.loc[scope, agg] for agg in ("count", "sum", "count_share", "sum_share")]
        np.testing.assert_allclose(out.loc[0, cols], expected)
        np.testing.assert_allclose(out.loc[1, cols], 0)
        np.testing.assert_allclose(out.loc[2, cols], [0, np.nan, 0, np.nan])
        assert np.isnan(out.loc[4, cols[-1]])
    np.testing.assert_allclose(out.loc[3, names.loc["segment", "sum_share"]], 40 / 150)

    current = ms.SequenceSelector(
        **args, same_as_current={"channels": "channel"}, segment_aggregations=["sum"]
    ).fit(X, y)
    amount = current.transform(sample).iloc[:, 0]
    np.testing.assert_allclose(amount, [40, np.nan, np.nan, 40, 1])
    misaligned = sample.copy()
    misaligned.at[0, "channels"] = ["pos"]
    with np.testing.assert_raises(ValueError):
        current.transform(misaligned)

    automatic = dict(segments="channels", max_segments=1, segment_aggregations=["count"])
    fs = ms.SequenceSelector(**args, **automatic).fit(X.iloc[:600], y[:600])
    assert fs.report_.segment_value.to_list() == ["pos"]
    assert fs.transform(X.iloc[600:]).iloc[:, 0].eq(0).all()
    audit = ms.select_sequences(
        X,
        y,
        **{**args, "method": "auto", "top_k": 1},
        **automatic,
        final_methods=["mi"],
        on_failure="reject",
    )
    assert audit.attrs["n_discovery"] == 600
    assert audit.segment_value.to_list() == ["pos"]
    assert audit.segment_mode.to_list() == ["auto"]
    validate(audit, "sequence_report")
    all_ops = ms.select_sequences(
        X.assign(amount=30),
        y,
        **args,
        segments={"channels": ["pos"]},
        segment_aggregations="all",
        current="amount",
    )
    assert set(all_ops.aggregation) == set(history.AGGREGATIONS | history.CURRENT | history.SHARES)
    print(
        f"Checked {len(all_ops)} segment operations, window denominators, missing keys and frozen categories."
    )


def check_s3_example(rank_object):
    """Exercise default and named clients without consulting local AWS credentials."""
    payload = b"amount,channel,fraud\n10,web,0\n50,app,1\n20,web,0\n70,app,1\n"
    location = dict(Bucket="example-bucket", Key="data/train.csv")
    options = dict(profile="storage", endpoint_url="https://s3.example.org", region="us-east-1")
    for named in (False, True):
        with patch("boto3.Session") as session, patch("boto3.client") as default:
            custom = session.return_value.client
            client = (custom if named else default).return_value
            client.head_object.return_value = {"ETag": '"v1"', "ContentLength": len(payload)}
            client.get_object.return_value = {"Body": BytesIO(payload)}
            report = rank_object("s3://example-bucket/data/train.csv", **(options if named else {}))
            if named:
                session.assert_called_once_with(profile_name=options["profile"])
                custom.assert_called_once_with(
                    "s3", endpoint_url=options["endpoint_url"], region_name=options["region"]
                )
                default.assert_not_called()
            else:
                session.assert_not_called()
                default.assert_called_once_with("s3")
            client.head_object.assert_called_once_with(**location)
            client.get_object.assert_called_once_with(**location, IfMatch='"v1"')
            assert report.attrs["mifsift"]["n_rows"] == 4
            assert set(report.feature) == {"amount", "channel"}
            assert set(report.method) == {"mi", "anova"}


def main():
    pages = build_pages()
    source = os.getcwd()
    with tempfile.TemporaryDirectory() as work:
        os.chdir(work)
        try:
            from matplotlib import pyplot as plt

            failed = {}
            for page in pages:
                ns = {}
                try:
                    with redirect_stdout(StringIO()):
                        exec(page.setup, ns)
                        exec(page.example, ns)
                        if page.key == "s3":
                            check_s3_example(ns["rank_object"])
                except Exception as exc:
                    failed[page.key] = repr(exc)
                    print(page.key, repr(exc), flush=True)
                finally:
                    plt.close("all")
            if failed:
                raise RuntimeError(failed)
            print(f"Executed {len(pages)} examples.")
            ns = {}
            exec(DATA, ns)
            scenarios(ns["df"])
            custom_scenarios(ns["df"])
            information_scenarios(ns["df"])
            wide_scenarios(ns["df"])
            sequence_scenarios()
            segment_scenarios()
        finally:
            os.chdir(source)


if __name__ == "__main__":
    main()
