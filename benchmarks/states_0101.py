"""Fixed temporal evaluation of supervised state features. See docs/STATES.md."""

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

from mifsift import PatternSelector, SequenceSelector
from mifsift.states import StateSelector

SEEDS = (37, 73, 109)
METHODS = ("windows", "patterns", "markov", "hmm", "shapelets", "auto")
SCENARIOS = ("regime", "motif", "noise")


def journal(scenario, seed):
    rng = np.random.default_rng(seed)
    periods, clients = 400, 25
    shape = periods, clients
    x = rng.normal(size=shape)
    active = np.zeros(shape, dtype=bool)
    if scenario == "regime":
        # A persistent minority state observed only through overlapping emissions.
        state = rng.random(clients) < 0.10
        for i in range(periods):
            x[i] += state * 1.5
            if i + 1 < periods:
                active[i + 1] = state
            state = rng.random(clients) < np.where(state, 0.91, 0.01)
    else:
        # Independent placements, five preceding points, no overlapping inserts.
        for i in range(5, periods, 5):
            here = rng.random(clients) < 0.4
            active[i] = here
            scale = rng.uniform(0.3, 1.8, size=here.sum())
            offset = rng.normal(size=here.sum())
            x[i - 5 : i, here] = np.array([0.0, 1.0, -1.0, 0.5, 0.0])[:, None] * scale + offset
    p = 0.03 if scenario == "noise" else np.where(active, 0.27, 0.008)
    y = (rng.random(shape) < p).ravel().astype(int)
    df = pd.DataFrame(
        dict(
            id=np.tile(np.arange(clients), periods),
            t=pd.date_range("2020", periods=periods, freq="h").repeat(clients),
            value=x.ravel(),
            event=np.digitize(x.ravel(), [-1.0, 0.0, 1.0]),
        )
    )
    cut = 280 * clients
    assert df.t.iloc[cut - 1] < df.t.iloc[cut]
    return df.iloc[:cut], y[:cut], df.iloc[cut:], y[cut:]


def estimator(method, seed):
    common = dict(
        entity="id", time="t", windows=(5, 10, 20), top_k=4, device="cpu", random_state=seed
    )
    if method == "windows":
        return SequenceSelector(
            "value",
            method="mi",
            aggregations=("mean", "min", "max", "std", "trend", "last", "delta", "ewm"),
            **common,
        )
    if method == "patterns":
        return PatternSelector(events="event", method="patterns", score="mi", budget=24, **common)
    return StateSelector(values="value", method=method, score="mi", budget=24, **common)


def run(seed, scenario):
    train, y, test, actual = journal(scenario, seed)
    metrics = []
    for method in METHODS:
        selector = estimator(method, seed)
        start = perf_counter()
        selector.fit(train, y)
        fit = perf_counter() - start
        start = perf_counter()
        features = selector.transform(train)
        future = selector.transform(test, context=train)
        replay = perf_counter() - start
        if features.shape[1]:
            model = HistGradientBoostingClassifier(
                max_iter=40,
                max_leaf_nodes=8,
                min_samples_leaf=30,
                l2_regularization=1,
                early_stopping=False,
                random_state=seed,
            ).fit(features.to_numpy(), y)
            score = model.predict_proba(future.to_numpy())[:, 1]
        else:
            score = np.full(len(test), y.mean())
        metrics.append(
            dict(
                method=method,
                ap=float(average_precision_score(actual, score)),
                columns=selector.selected_features_,
                candidates=len(selector.report_),
                fit_seconds=fit,
                replay_seconds=replay,
            )
        )
    return dict(
        scenario=scenario,
        seed=seed,
        train_size=len(train),
        test_size=len(test),
        train_positives=int(y.sum()),
        test_positives=int(actual.sum()),
        results=metrics,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        results = [run(seed, scenario) for scenario in SCENARIOS for seed in SEEDS]
    output = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        sklearn=sklearn.__version__,
        runs=results,
    )
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf-8"
    )
    for method in METHODS:
        aps = []
        seconds = []
        for scenario in SCENARIOS:
            part = [
                m
                for run_ in results
                if run_["scenario"] == scenario
                for m in run_["results"]
                if m["method"] == method
            ]
            aps.append(float(np.mean([v["ap"] for v in part])))
            seconds.extend(v["fit_seconds"] + v["replay_seconds"] for v in part)
        print(method, *[f"{a:.4f}" for a in aps], f"{np.median(seconds):.3f}")
