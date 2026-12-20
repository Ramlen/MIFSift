"""Chronological comparison of unsegmented, fixed and current-channel histories."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import warnings
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import catboost
import numpy as np
import pandas as pd
import scipy
import sklearn
from public_data import predict
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import mifsift as ms

CLIENTS, TRAIN, TEST = 384, 80, 40
SEEDS = (19, 29, 39)
CHANNELS = ("pos", "atm", "web", "app", "bank", "wallet")
WINDOWS = (5, 20)
K = 4
CONFIG = dict(iterations=16, depth=3, threads=2)
OPTIONS = dict(shortlist_size=12, cv=2, metric="ap", p_value=False, on_failure="warn")
ORDINARY = ("ordinary_mi", "ordinary_auto")
METHODS = (
    "channel",
    *ORDINARY,
    "manual",
    "listed_mi",
    "frequent_mi",
    "same_mi",
    "same_segment_mi",
    "combined_mi",
    "combined_both_mi",
    "combined_auto",
)
LIMITS = {"overall": 2600, "matching": 800}


def _past(x):
    """Previous 20 rounds per client. Exclude the current row even for the first round."""
    padded = np.pad(x, ((20, 0), (0, 0)), constant_values=-1)
    return np.lib.stride_tricks.sliding_window_view(padded, 20, axis=0)[:-1]


def stream(seed):
    """Two paired outcomes on identical event streams, one operation per client per round."""
    rng = np.random.default_rng([91, seed])
    shape = (TRAIN + TEST, CLIENTS)
    amount = np.ceil(rng.exponential(100, size=shape))
    fee = rng.uniform(0.1, 3.0, size=shape)
    fee[rng.random(shape) < 0.07] = np.nan
    code = rng.integers(0, 5, size=shape)
    code[TRAIN:][rng.random((TEST, CLIENTS)) < 0.10] = 5
    x = pd.DataFrame(
        dict(
            client=np.tile(np.arange(CLIENTS), TRAIN + TEST),
            at=pd.date_range("2020-01-01", periods=TRAIN + TEST, freq="h").repeat(CLIENTS),
            channel=np.asarray(CHANNELS)[code.ravel()],
            amount=amount.ravel(),
            fee=fee.ravel(),
        )
    )
    prior = np.maximum(0, _past(amount))
    matched = _past(code) == code[..., None]
    totals = dict(overall=prior.sum(-1), matching=(prior * matched).sum(-1))
    u = rng.random(shape)
    labels = {
        name: (u < np.where(values > LIMITS[name], 0.16, 0.002)).astype(np.int8).ravel()
        for name, values in totals.items()
    }
    return x, labels, totals


def hand_features(x):
    """Independent pandas implementation on a rectangular stream, no label access."""
    amount = pd.DataFrame(x.amount.to_numpy().reshape(-1, CLIENTS))
    code = x.channel.to_numpy().reshape(-1, CLIENTS)

    def past_sum(values, width):
        return values.shift(1).rolling(width, min_periods=1).sum().to_numpy()

    sums = {w: np.zeros(code.shape) for w in WINDOWS}
    counts = np.zeros(code.shape)
    for channel in CHANNELS:
        active = code == channel
        by_channel = amount.where(active, 0.0)
        for w in WINDOWS:
            sums[w][active] = past_sum(by_channel, w)[active]
        counts[active] = past_sum(pd.DataFrame(active.astype(float)), 20)[active]
    return pd.DataFrame(
        {
            "overall_sum20": past_sum(amount, 20).ravel(),
            "matching_sum5": np.nan_to_num(sums[5].ravel()),
            "matching_sum20": np.nan_to_num(sums[20].ravel()),
            "matching_count20": np.nan_to_num(counts.ravel()),
        },
        index=x.index,
    )


def selector(method):
    family, algo = method.rsplit("_", 1)
    extra = {}
    if family != "ordinary":
        extra.update(
            segment_aggregations=["sum", "count", "mean", "count_share", "sum_share"],
            max_segments=5,
        )
        if family == "listed":
            extra["segments"] = {"channel": ["pos", "atm"]}
        if family in ("frequent", "combined", "combined_both"):
            extra["segments"] = ["channel"]
        if family in ("same", "same_segment", "combined", "combined_both"):
            extra["same_as_current"] = ["channel"]
        if family == "same_segment":
            extra["segment_window"] = "segment"
        if family == "combined_both":
            extra["segment_window"] = "both"
    return ms.SequenceSelector(
        ["amount", "fee"],
        entity="client",
        time="at",
        windows=WINDOWS,
        aggregations=["sum", "count", "mean"],
        method=algo,
        top_k=K,
        random_state=42,
        device="cpu",
        config=ms.Config(**CONFIG),
        options=OPTIONS,
        **extra,
    )


def check_segments(report, x, a, b, totals):
    """Reconstruct the selected segmented features on boundary cases."""
    data = pd.concat([a, b])
    channels = x.channel.to_numpy()
    cut = len(a)
    sample = np.unique(
        np.r_[
            0,
            CLIENTS + 7,
            cut - 1,
            cut,
            cut + 11,
            len(x) - 1,
            np.flatnonzero(channels == "wallet")[:20],
            np.arange(0, len(x), 311),
        ]
    )
    for r in report.loc[report.selected].itertuples():
        if pd.isna(r.segment_mode):
            continue
        assert r.segment_mode in ("fixed", "auto", "current")
        assert r.segment_by == "channel"
        current = r.segment_mode == "current"
        global_first = r.segment_window == "global"
        if (
            (r.sequence, r.aggregation, r.window) == ("amount", "sum", 20)
            and current
            and global_first
        ):
            np.testing.assert_array_equal(data[r.feature].to_numpy(), totals["matching"].ravel())
        raw = x[r.sequence].to_numpy()
        expected = []
        for i in sample:
            history = np.arange(i % CLIENTS, i, CLIENTS)
            if global_first:
                history = history[-r.window :]
            channel = channels[i] if current else r.segment_value
            matches = history[channels[history] == channel][-r.window :]
            z = raw[matches]
            valid = z[np.isfinite(z)]
            if r.aggregation in ("count", "count_share"):
                value = len(valid)
            elif r.aggregation == "mean":
                value = valid.mean() if len(valid) else np.nan
            else:
                value = valid.sum() if len(valid) or not len(z) else np.nan
            if r.aggregation.endswith("_share"):
                if not global_first and len(matches) == r.window:
                    history = history[history >= matches[0]]
                all_values = raw[history]
                finite = all_values[np.isfinite(all_values)]
                divisor = len(finite) if r.aggregation == "count_share" else finite.sum()
                value = value / divisor if divisor else np.nan
            expected.append(value)
        np.testing.assert_allclose(data[r.feature].to_numpy()[sample], expected, atol=1e-10)


def evaluate(method, x, y, totals):
    cut = TRAIN * CLIENTS
    train, test = x.iloc[:cut], x.iloc[cut:]
    assert train["at"].max() < test["at"].min()
    assert "wallet" not in set(train.channel) and "wallet" in set(test.channel)
    start = perf_counter()
    if method in ("manual", "channel"):
        features = hand_features(x) if method == "manual" else pd.DataFrame(index=x.index)
        a, b = features.iloc[:cut], features.iloc[cut:]
        seconds = perf_counter() - start
        info = dict(candidates=len(a.columns), decision="fixed")
        if method == "manual":
            for name, target in totals.items():
                values = features[name + "_sum20"].fillna(0).to_numpy()
                np.testing.assert_array_equal(values, target.ravel())
    else:
        s = selector(method)
        with warnings.catch_warnings(record=True) as alerts:
            warnings.simplefilter("always", ms.UnconfirmedSelectionWarning)
            s.fit(train, y[:cut])
            assert all(issubclass(a.category, ms.UnconfirmedSelectionWarning) for a in alerts)
        a, b = s.transform(train), s.transform(test, context=train)
        seconds = perf_counter() - start
        assert list(a) == list(b) == s.selected_features_
        assert not any("wallet" in c for c in s.report_.feature)
        if method not in ORDINARY:
            check_segments(s.report_, x, a, b, totals)
        info = dict(candidates=len(s.report_), decision="ranked", warning=bool(alerts))
        if method.endswith("_auto"):
            info.update(
                decision=s.report_.decision.iloc[0],
                audit_gain=float(s.report_.audit_gain.iloc[0]),
            )
        # Later measurements cannot change either of the first two test rounds.
        prefix = s.transform(test.iloc[: 2 * CLIENTS], context=train)
        np.testing.assert_allclose(
            b.iloc[: 2 * CLIENTS].to_numpy(), prefix.to_numpy(), rtol=1e-10, atol=1e-10
        )
    assert a.index.equals(train.index) and b.index.equals(test.index)
    cols = list(a)
    assert len(cols) <= K
    # All variants see the current channel. Amount and fee are past-only.
    a = a.assign(channel=train.channel)
    b = b.assign(channel=test.channel)
    ordered = sorted(a)
    p = predict(a[ordered], y[:cut], b[ordered], ordered)
    return dict(
        ap=float(average_precision_score(y[cut:], p)),
        seconds=seconds,
        features=cols,
        predictions_sha256=hashlib.sha256(p.astype("<f8").tobytes()).hexdigest(),
        **info,
    )


def trials(methods):
    for seed in SEEDS:
        x, labels, totals = stream(seed)
        for name, y in labels.items():
            results = {}
            for method in methods:
                out = evaluate(method, x, y, totals)
                results[method] = out
                print(
                    seed,
                    name,
                    method,
                    f"{out['ap']:.5f}",
                    f"{out['seconds']:.3f}s",
                    out["decision"],
                    out["features"],
                    flush=True,
                )
            yield dict(
                seed=seed,
                target=name,
                train_positives=int(y[: TRAIN * CLIENTS].sum()),
                test_positives=int(y[TRAIN * CLIENTS :].sum()),
                methods=results,
            )


def summarize(rows, methods):
    summary = {}
    for name in LIMITS:
        summary[name] = {}
        for method in methods:
            block = [row["methods"][method] for row in rows if row["target"] == name]
            summary[name][method] = dict(
                mean_ap=mean(r["ap"] for r in block),
                median_seconds=median(r["seconds"] for r in block),
                mean_k=mean(len(r["features"]) for r in block),
                confirmed=sum(r["decision"] == "confirmed" for r in block),
            )
    return summary


def reference(rows, filename):
    """Compare the ordinary 0.9.0 API and the same call without segments on the current code."""
    old = json.loads(filename.read_text())
    assert old["packages"]["mifsift"] == "0.9.0"
    for r, prev in zip(rows, old["trials"], strict=True):
        for key in ("seed", "target", "train_positives", "test_positives"):
            assert r[key] == prev[key]
        for method in ORDINARY:
            a = dict(r["methods"][method])
            b = dict(prev["methods"][method])
            a.pop("seconds")
            b.pop("seconds")
            assert a == b, (r["seed"], r["target"], a, b)
    return dict(match=True, packages=old["packages"], summary=old["summary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--ordinary-only", action="store_true", help="Run the baseline on 0.9.0")
    mode.add_argument("--reference", type=Path, help="Verify against an ordinary-only run")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    methods = ORDINARY if args.ordinary_only else METHODS
    with threadpool_limits(limits=2):
        rows = list(trials(methods))
    report = dict(
        packages=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            pandas=pd.__version__,
            sklearn=sklearn.__version__,
            catboost=catboost.__version__,
            mifsift=ms.__version__,
        ),
        clients=CLIENTS,
        train_rounds=TRAIN,
        test_rounds=TEST,
        thresholds=LIMITS,
        windows=WINDOWS,
        top_k=K,
        config=CONFIG,
        options=OPTIONS,
        trials=rows,
        summary=summarize(rows, methods),
    )
    if args.reference:
        report["reference"] = reference(rows, args.reference)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
