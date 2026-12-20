"""Small synthetic rolling-graph check. Reproduce with PYTHONPATH=src python benchmarks/graphs_0101.py."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from mifsift.graphs import discover_graphs

SEEDS = (0, 1, 2)
N, CUT = 12000, 9000
RAW = ["amount", "remote", "prior_customer", "prior_device"]
SCENARIOS = ("paths", "persistent", "null")
MODES = ("raw", "structure", "risk")


def stream(scenario, seed):
    rng = np.random.default_rng(seed)
    at = pd.date_range("2022-01-01", periods=N, freq="min")
    # All training labels have arrived before the first prediction.
    at = at + pd.to_timedelta(120 * (np.arange(N) >= CUT), unit="min")
    amount = rng.lognormal(size=N)
    remote = rng.binomial(1, 0.12, N)
    base = 0.003 + 0.012 * remote + 0.014 * (amount > 4)
    if scenario == "paths":
        # A→P, B→P, C→R, B→Q, then either A→Q (closure) or C→Q.
        # The fifth event has identical endpoint counts in either case.
        group = np.repeat(np.arange(N // 5), 5) * 3
        users = group + np.tile([0, 1, 2, 1, 2], N // 5)
        devices = group + np.tile([0, 0, 2, 1, 1], N // 5)
        closure = (np.arange(N) % 5 == 4) & (rng.random(N) < 0.10)
        users[closure] = group[closure]
        p = np.where(closure, 0.55, base)
    else:
        users = rng.integers(0, 1000, N)
        devices = rng.integers(0, 480, N)
        hot = rng.choice(480, 14, replace=False)
        p = np.where(np.isin(devices, hot), 0.45, base) if scenario == "persistent" else 0.02
    frame = pd.DataFrame(
        dict(
            customer=users,
            device=devices,
            at=at,
            amount=amount,
            remote=remote,
            fraud=(rng.random(N) < p).astype("int8"),
            known=at + pd.Timedelta("1h"),
        )
    )
    frame["prior_customer"] = frame.groupby("customer", sort=False).cumcount()
    frame["prior_device"] = frame.groupby("device", sort=False).cumcount()
    return frame


def run(frame, scenario, mode, seed):
    history = frame.iloc[:CUT]
    fresh = frame.iloc[CUT:].drop(columns=["fraud", "known"])
    x, other = history[RAW], fresh[RAW]
    selected = []
    fit_seconds = replay_seconds = 0.0
    if mode != "raw":
        options = dict(risk_label="fraud", label_available_at="known") if mode == "risk" else {}
        start = perf_counter()
        model = discover_graphs(
            history,
            "fraud",
            entity="customer",
            time="at",
            links="device",
            windows=[None],
            top_k=4,
            max_neighbors=12,
            device="cpu",
            random_state=42,
            as_of=fresh["at"].iloc[0],
            **options,
        )
        selected = model.selected_features_
        fit_seconds = perf_counter() - start
        start = perf_counter()
        x = pd.concat([x, model.transform(history)], axis=1)
        other = pd.concat([other, model.transform(fresh, context=history)], axis=1)
        replay_seconds = perf_counter() - start
    start = perf_counter()
    predictor = HistGradientBoostingClassifier(
        max_iter=60,
        max_leaf_nodes=7,
        max_bins=64,
        learning_rate=0.08,
        min_samples_leaf=40,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=42,
    ).fit(x, history.fraud)
    probability = predictor.predict_proba(other)[:, 1]
    model_seconds = perf_counter() - start
    y = frame.fraud.iloc[CUT:]
    return dict(
        scenario=scenario,
        mode=mode,
        seed=seed,
        train_n=CUT,
        test_n=len(y),
        positives=int(y.sum()),
        ap=float(average_precision_score(y, probability)),
        prevalence=float(y.mean()),
        features=selected,
        fit_seconds=fit_seconds,
        replay_seconds=replay_seconds,
        model_seconds=model_seconds,
        total_seconds=fit_seconds + replay_seconds + model_seconds,
    )


def main():
    results = []
    with threadpool_limits(limits=1):
        for scenario in SCENARIOS:
            for seed in SEEDS:
                frame = stream(scenario, seed)
                for mode in MODES:
                    results.append(run(frame, scenario, mode, seed))
    metadata = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        sklearn=sklearn.__version__,
        threads=1,
    )
    path = Path(__file__).with_suffix(".json")
    path.write_text(
        json.dumps(dict(environment=metadata, rows=results), indent=2) + "\n", encoding="utf-8"
    )
    print(
        pd.DataFrame(results)
        .groupby(["scenario", "mode"], sort=False)
        .agg(
            prevalence=("prevalence", "mean"),
            ap=("ap", "mean"),
            sd=("ap", "std"),
            fit_s=("fit_seconds", "median"),
            replay_s=("replay_seconds", "median"),
            total_s=("total_seconds", "median"),
        )
        .round(5)
    )


if __name__ == "__main__":
    main()
