"""Paired heavy selection under small-sample perturbations, no timing.

Use PYTHONPATH=src python benchmarks/stability_0109.py --baseline old/src --output run.json
from the repository root. Results use the exact same training rows for both versions.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
from families_0108 import SEED, vectors
from holdout_0108 import samples
from regression_0109 import VERSIONS, snapshots
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import mifsift as ms

# The Digits case is development data, with a different fraction of training rows
# deleted each time only through the random mask. Synthetic seeds are new.
SEEDS = list(range(892031, 892043))
CASES = ("digits", "raw", "joint", "noise")


def trial(case, seed):
    if case == "digits":
        x, y, (train, tune, audit), kwargs = vectors("digits")
        train = np.sort(np.random.default_rng(seed).choice(train, int(0.9 * len(train)), False))
    else:
        x, y = samples(case, seed, 3200)
        train, tune, audit = np.split(np.arange(len(y)), [1000, 1600])
        v = ms.VectorSpec(5, "coordinates", "v1")
        kwargs = dict(
            generation="off",
            schema={"features": ["amount", "balance"]},
            builders=[
                ms.TemporalFeatures("owner", "at", windows=(3,)),
                ms.EmbeddingFeatures({"left": v, "right": v}, pairs=[("left", "right")]),
            ],
        )
    selector = ms.AutoSelector(effort="heavy", **kwargs)
    early = selector.fit_transform(x.iloc[train], y[train])
    later = selector.transform(x.iloc[np.r_[tune, audit]][selector.required_features_])
    options = []
    for depth in (2, 4):
        model = HistGradientBoostingClassifier(
            max_depth=depth,
            max_iter=55,
            early_stopping=False,
            random_state=SEED,
            l2_regularization=1.0,
        ).fit(early, y[train])
        pred = model.predict_proba(later)[:, 1]
        options.append((average_precision_score(y[tune], pred[: len(tune)]), pred[len(tune) :]))
    _, scores = max(options, key=lambda pair: pair[0])
    return dict(
        seed=seed,
        ap=average_precision_score(y[audit], scores),
        width=early.shape[1],
        features=selector.selected_features_,
        builders=[type(b).__name__ for b in selector.builders_],
        confirmed=bool(selector.audit_.confirmed.item()),
        guard=selector.family_tournament_.attrs.get("guard"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path, default=Path("src"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        with warnings.catch_warnings(), threadpool_limits(1):
            warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
            results = {c: [trial(c, seed) for seed in SEEDS] for c in CASES}
        print(json.dumps({ms.__version__: results}, allow_nan=False))
        return
    with snapshots(args) as (root, meta):
        data = dict(
            source_sha256=meta["source_sha256"],
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            exposure="Digits is exposed. Remove 10% of train without replacement and preserve order. Audit and model tuning remain fixed. Other cases reproduce holdout_0108 distributions at smaller train size with new seeds. No retuning.",
            model="HGB, 55 iterations, depth 2 or 4 by AP on separate tune, seed 871031",
            seeds=SEEDS,
            runs={},
        )
        for version in VERSIONS:
            env = dict(
                os.environ,
                PYTHONPATH=str(root / version),
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
            )
            out = subprocess.check_output(
                [sys.executable, __file__, "--worker"], env=env, text=True
            )
            data["runs"][version] = json.loads(out.splitlines()[-1])[version]
            print(version, "finished", flush=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
