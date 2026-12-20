"""Chronological outer checks for long-format and independent array histories."""

from __future__ import annotations

import argparse
import json
import platform
import warnings
from itertools import product
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import catboost
import numpy as np
import pandas as pd
import scipy
import sklearn
from compare_versions import FILES
from public_data import boundaries, predict, source
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import mifsift as ms

WINDOWS = (6, 12, 24, 48)
FIXED, K = 12, 4
HISTORY = ("nswprice", "nswdemand")
TRAIN, TEST = 12_000, 6_000
SEEDS = (101, 102, 103)
DATASETS = ("electricity", "peak", "shift")
METHODS = ("manual", "mi_fixed", "mi_interpretable", "mi_all", "auto_interpretable", "auto_all")
CONFIG = dict(iterations=16, depth=3, threads=2)
OPTIONS = dict(shortlist_size=12, cv=2, metric="ap", p_value=False, on_failure="warn")


def electricity(folder, download):
    path = source(folder, "electricity", download, files=FILES)
    frame = pd.read_csv(
        path,
        comment="@",
        names=[
            "date",
            "day",
            "period",
            "nswprice",
            "nswdemand",
            "vicprice",
            "vicdemand",
            "transfer",
            "label",
        ],
    )
    y = frame.label.eq("UP").to_numpy(dtype=np.int8)
    periods = frame.period.to_numpy().reshape(-1, 48)
    assert len(frame) == 45_312 and y.sum() == 19_237 and np.all(periods == periods[0])
    assert np.all(np.diff(periods[0]) > 0)
    # This is an ordinal clock, not a reconstruction of actual calendar dates.
    x = frame.loc[:, list(HISTORY)].copy()
    x["market"] = 0
    x["instant"] = pd.date_range("2000-01-01", periods=len(x), freq="30min")
    cuts = boundaries(np.arange(len(x)) // 48, [0.4, 0.6, 0.8, 1.0])
    for fold, (a, b) in enumerate(zip(cuts, cuts[1:]), 1):
        assert a % 48 == b % 48 == 0
        yield "electricity", fold, x.iloc[:a], y[:a], x.iloc[a:b], y[a:b]


def synthetic(name, seed):
    """Fixed mechanisms, independent rows. The event is sampled before any missingness."""
    rng = np.random.default_rng([seed, DATASETS.index(name), 90])
    n = TRAIN + TEST
    high = rng.random(n) < 0.08
    y = (rng.random(n) < np.where(high, 0.14, 0.002)).astype(np.int8)
    history = rng.normal(0, 0.35, (n, 48)) + rng.normal(0, 1.5, (n, 1))
    if name == "peak":
        # Both classes of histories receive the same three offsets in different order.
        patterns = np.array([[-2, -2, 2], [2, -2, -2], [-2, 2, -2]])
        kinds = np.where(high, 2, rng.integers(0, 2, size=n))
        first = rng.integers(27, 42, size=n)
        history[np.arange(n)[:, None], first[:, None] + np.arange(3)] += patterns[kinds]
    else:
        assert name == "shift"
        history[high, -12:] += 1.25
    history[rng.random(history.shape) < 0.04] = np.nan
    frame = pd.DataFrame({"value": list(history)})
    return name, seed, frame.iloc[:TRAIN], y[:TRAIN], frame.iloc[TRAIN:], y[TRAIN:]


def manual(x, xt, long_format):
    """Four hand-picked inputs, no fitting or target access."""
    if long_format:
        # A future row may use earlier future measurements but never its own.
        both = pd.concat([x, xt])
        values = {}
        for col in HISTORY:
            lag = both[col].shift(1)
            values[col + "_last"] = lag
            values[col + "_mean12"] = lag.rolling(FIXED, min_periods=1).mean()
        z = pd.DataFrame(values)
        return z.iloc[: len(x)], z.iloc[len(x) :]

    def array_stats(data):
        v = pd.DataFrame(np.stack(data.value)[:, -FIXED:], index=data.index)
        last = v.ffill(axis=1).iloc[:, -1]
        return pd.DataFrame(
            dict(
                last=last,
                mean12=v.mean(axis=1),
                std12=v.std(axis=1, ddof=0),
                delta12=last - v.bfill(axis=1).iloc[:, 0],
            )
        )

    return array_stats(x), array_stats(xt)


def trial(name, i, x, y, xt, yt):
    long_format = name == "electricity"
    schema = (
        dict(sequences=HISTORY, entity="market", time="instant")
        if long_format
        else dict(sequences="value")
    )
    context = x if long_format else None
    outputs = {}
    for method in METHODS:
        start = perf_counter()
        if method == "manual":
            train, test = manual(x, xt, long_format)
            elapsed = perf_counter() - start
            extra = dict(decision="fixed", candidates=K)
        else:
            algo, feature_set = method.split("_")
            selector = ms.SequenceSelector(
                **schema,
                windows=[FIXED] if method == "mi_fixed" else WINDOWS,
                aggregations="auto",
                feature_set="interpretable" if feature_set == "fixed" else feature_set,
                method=algo,
                top_k=K,
                random_state=42,
                device="cpu",
                config=ms.Config(**CONFIG),
                options=OPTIONS,
            )
            with warnings.catch_warnings(record=True) as alerts:
                warnings.simplefilter("always", ms.UnconfirmedSelectionWarning)
                selector.fit(x, y)
                assert all(issubclass(a.category, ms.UnconfirmedSelectionWarning) for a in alerts)
            train = selector.transform(x)
            test = selector.transform(xt, context=context)
            elapsed = perf_counter() - start
            assert list(train) == list(test) == selector.selected_features_
            np.testing.assert_array_equal(selector.get_feature_names_out(), train.columns)
            # Later rows must not alter past predictions, even when the transform
            # call starts from context. This additional check is outside the timer.
            short = selector.transform(xt.iloc[:32], context=context)
            np.testing.assert_allclose(
                test.iloc[:32].to_numpy(), short.to_numpy(), rtol=1e-10, atol=1e-10, equal_nan=True
            )
            table = selector.report_
            extra = dict(candidates=len(table), decision="ranked", warning=bool(alerts))
            if algo == "auto":
                extra.update(
                    decision=table.decision.iloc[0],
                    audit_gain=float(table.audit_gain.iloc[0]),
                    proposed=table.loc[table.proposed, "feature"].tolist(),
                )
        cols = list(train)
        assert (
            len(cols) == len(set(cols)) <= K
            and train.index.equals(x.index)
            and test.index.equals(xt.index)
        )
        # Reordering a fixed feature set must not affect CatBoost.
        pred = predict(train[sorted(cols)], y, test[sorted(cols)], cols)
        ap = float(average_precision_score(yt, pred))
        outputs[method] = dict(ap=ap, seconds=elapsed, k=len(cols), features=cols, **extra)
        print(name, i, method, f"{ap:.5f}", f"{elapsed:.3f}s", extra["decision"], cols, flush=True)
    return dict(
        dataset=name,
        fold_or_seed=i,
        train_n=len(y),
        test_n=len(yt),
        train_positives=int(y.sum()),
        test_positives=int(yt.sum()),
        methods=outputs,
    )


def summarize(trials):
    result = {}
    for ds in DATASETS:
        block = [r for r in trials if r["dataset"] == ds]
        assert len(block) == 3
        result[ds] = {}
        for method in METHODS:
            rows = [r["methods"][method] for r in block]
            result[ds][method] = dict(
                ap=mean(r["ap"] for r in rows),
                mean_k=mean(r["k"] for r in rows),
                median_seconds=median(r["seconds"] for r in rows),
                with_convolutions=sum(any("__conv_" in f for f in r["features"]) for r in rows),
                provisional=sum(r["decision"] == "provisional" for r in rows),
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path(".benchmark-data"))
    p.add_argument("--download", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with threadpool_limits(limits=2):
        trials = [trial(*case) for case in electricity(args.data, args.download)]
        trials.extend(trial(*synthetic(ds, seed)) for ds, seed in product(DATASETS[1:], SEEDS))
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
        config=CONFIG,
        options=OPTIONS,
        top_k=K,
        windows=WINDOWS,
        fixed=FIXED,
        trials=trials,
        summary=summarize(trials),
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
