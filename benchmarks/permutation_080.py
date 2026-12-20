"""Conditional ranking on a hidden interaction and a matched negative control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import mifsift as ms

SEEDS = (17, 67, 113, 149, 229)
METHODS = ("permutation", "extra_trees", "newton")
SIGNAL = ("sensor", "channel")
BASE = "saved_logit"
N_FIT, N_VALID, N_TEST = 12_000, 6_000, 12_000
MODEL_SEED = 42
CFG = ms.Config(depth=5, iterations=60, min_leaf=25, repeats=5, cat_encoding="onehot", threads=1)


def sample(rng, n, interaction):
    """The saved score is the exact marginal risk given the old input."""
    p = 0.0075 + 0.07 * expit(1.3 * rng.normal(size=n) - 1.6)
    x = pd.DataFrame({BASE: logit(p)})
    for name in ("num_0", "num_1", "sensor", "num_2", "num_3"):
        x[name] = rng.normal(size=n)
    for name in ("cat_0", "cat_1", "channel", "cat_2", "cat_3"):
        x[name] = pd.Categorical(rng.choice(["a", "b"], size=n), categories=["a", "b"])
    if interaction:
        a = np.where(x.sensor > 0, 1, -1)
        b = np.where(x.channel == "b", 1, -1)
        p = p * (1 + 0.95 * a * b)
    y = (rng.random(n) < p).astype(np.int8)
    # Mask after drawing labels. The saved logit is always available.
    for name in x.columns[1:]:
        x.loc[rng.random(n) < 0.1, name] = np.nan
    return x, y


def design(frame, names):
    columns = [BASE] + [c for c in frame.columns if c in names]
    # The binary vocabulary is fixed by the generator. NaN is a third level.
    return pd.get_dummies(frame[columns], dummy_na=True, dtype=float).to_numpy()


def run(seed, interaction):
    rng = np.random.default_rng(seed)
    train, y = sample(rng, N_FIT + N_VALID, interaction)
    report = ms.select(
        train,
        y,
        baseline=BASE,
        conditional=[BASE],
        method=METHODS,
        cv=[(np.arange(N_FIT), np.arange(N_FIT, len(y)))],
        metric="ap",
        top_k=2,
        config=CFG,
        random_state=MODEL_SEED,
        device="cpu",
    )
    proposals = {}
    for method, block in report.groupby("method", sort=False):
        assert len(block) == 10 and BASE not in set(block.feature)
        if method == "permutation":
            np.testing.assert_allclose(block.score, block.ap - block.base_ap)
            np.testing.assert_allclose(block.batch_delta_ap, block.ap - block.original_ap)
            assert block.loc[block.feature == "channel", "encoded_columns"].item() == 3
        ranks = block.set_index("feature")["rank"]
        proposals[method] = dict(
            ranking=block.feature.tolist(),
            scores=block.score.tolist(),
            sensor_rank=int(ranks["sensor"]),
            channel_rank=int(ranks["channel"]),
            top_two=block.feature.iloc[:2].tolist(),
            selected=block.loc[block.selected, "feature"].tolist(),
        )
    # No test observation participates in ranking, model settings or threshold choice.
    test, target = sample(rng, N_TEST, interaction)
    cache = {}

    def assess(names):
        key = tuple(sorted(names))
        if key not in cache:
            model = HistGradientBoostingClassifier(
                max_iter=CFG.iterations,
                max_depth=CFG.depth,
                learning_rate=CFG.learning_rate,
                min_samples_leaf=CFG.min_leaf,
                l2_regularization=CFG.l2,
                early_stopping=False,
                random_state=MODEL_SEED,
            )
            model.fit(design(train, key), y)
            pred = model.predict_proba(design(test, key))[:, 1]
            cache[key] = float(average_precision_score(target, pred))
        return cache[key]

    calibrated_ap = assess([])
    frozen_ap = float(average_precision_score(target, test[BASE]))
    pair_ap = assess(SIGNAL)
    for method, record in proposals.items():
        selected, top_two = record["selected"], record["top_two"]
        yield dict(
            scenario="interaction" if interaction else "noise",
            seed=seed,
            method=method,
            **record,
            train_positives=int(y[:N_FIT].sum()),
            validation_positives=int(y[N_FIT:].sum()),
            test_positives=int(target.sum()),
            frozen_ap=frozen_ap,
            calibrated_ap=calibrated_ap,
            pair_ap=pair_ap,
            top_two_ap=assess(top_two),
            selected_ap=assess(selected),
            k=len(selected),
            both_top_two=set(top_two) == set(SIGNAL),
            both_selected=set(selected) == set(SIGNAL),
        )


def summarize(rows):
    summary = []
    for (scenario, method), group in pd.DataFrame(rows).groupby(["scenario", "method"], sort=False):
        summary.append(
            dict(
                scenario=scenario,
                method=method,
                mean_sensor_rank=float(group.sensor_rank.mean()),
                mean_channel_rank=float(group.channel_rank.mean()),
                both_top_two=int(group.both_top_two.sum()),
                both_selected=int(group.both_selected.sum()),
                nonempty=int((group.k > 0).sum()),
                mean_k=float(group.k.mean()),
                mean_frozen_ap=float(group.frozen_ap.mean()),
                mean_calibrated_ap=float(group.calibrated_ap.mean()),
                mean_pair_ap=float(group.pair_ap.mean()),
                mean_top_two_ap=float(group.top_two_ap.mean()),
                mean_selected_ap=float(group.selected_ap.mean()),
                sd_selected_ap=float(group.selected_ap.std(ddof=1)),
            )
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        rows = [r for signal in (True, False) for seed in SEEDS for r in run(seed, signal)]
    results = dict(
        versions=dict(
            mifsift=ms.__version__,
            sklearn=sklearn.__version__,
            numpy=np.__version__,
            pandas=pd.__version__,
        ),
        settings=dict(
            data_seeds=SEEDS,
            model_seed=MODEL_SEED,
            train=N_FIT,
            validation=N_VALID,
            test=N_TEST,
            repeats=CFG.repeats,
            iterations=CFG.iterations,
            depth=CFG.depth,
            min_leaf=CFG.min_leaf,
            learning_rate=CFG.learning_rate,
            l2=CFG.l2,
        ),
        summary=summarize(rows),
        rows=rows,
    )
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(pd.DataFrame(results["summary"]).to_string(index=False))


if __name__ == "__main__":
    main()
