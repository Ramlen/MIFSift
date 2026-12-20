"""Repeat neural screening across five seeds on fixed Credit Card Fraud time windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import catboost
import numpy as np
import public_data as original
import sklearn
import torch
from compare_versions import SEED, K, load_data
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

import mifsift as ms

# All settings, including the number of neural steps, are fixed for every window.
SELECTOR_SEEDS = (42, 43, 44, 45, 46)
SETTINGS = dict(
    neural_steps=80,
    gate_steps=60,
    hidden=24,
    neural_batch_size=512,
    mine_loss="dv",
    interval_strength=0.01,
    sparsity=0.01,
    threads=1,
)
VARIANTS = {
    "ratio": ("minerva", "ratio", False),
    "interval": ("minerva", "interval", False),
    "interval_l1": ("minerva", "interval_l1", False),
    "segment_l2": ("minerva", "segment_l2", False),
    "interval_l1_projected": ("minerva", "interval_l1", True),
    "mine": ("mine", "none", False),
}


def choose(x, y, clock, seed):
    cut = original.boundaries(clock, [0.8])[0]
    assert clock[cut - 1] < clock[cut]
    cv = [(np.arange(cut), np.arange(cut, len(y)))]
    for name, (method, penalty, project) in VARIANTS.items():
        cfg = ms.Config(gate_regularizer=penalty, project_gates=project, **SETTINGS)
        start = perf_counter()
        report = ms.select(
            x, y, method=method, cv=cv, config=cfg, device="cpu", top_k=K, random_state=seed
        )
        elapsed = perf_counter() - start
        chosen = report.loc[report.selected, "feature"].tolist()
        assert len(chosen) <= K and len(chosen) == len(set(chosen))
        yield dict(
            seed=seed,
            method=name,
            selector=method,
            gate_regularizer=penalty if method == "minerva" else None,
            project_gates=project,
            inner_train_n=cut,
            inner_train_positives=int(y[:cut].sum()),
            inner_validation_n=len(y) - cut,
            inner_validation_positives=int(y[cut:].sum()),
            features=chosen,
            k=len(chosen),
            seconds=elapsed,
            outside=float(report.gate_outside_fraction.mean()) if method == "minerva" else None,
        )


def run(x, y, clock, seed, metrics):
    cuts = original.boundaries(clock, [0.4, 0.6, 0.8, 1.0])
    for fold, (i, j) in enumerate(zip(cuts, cuts[1:]), 1):
        assert clock[i - 1] < clock[i]
        # Lock every list before reading the outer test labels.
        proposals = list(choose(x.iloc[:i], y[:i], clock[:i], seed))
        for row in proposals:
            # predict() always uses the source column order and CatBoost seed 42.
            # Equal sets on the same window have exactly the same external model.
            key = fold, tuple(sorted(row["features"]))
            if key not in metrics:
                pred = original.predict(x.iloc[:i], y[:i], x.iloc[i:j], row["features"])
                metrics[key] = dict(
                    ap=float(average_precision_score(y[i:j], pred)),
                    auc=float(roc_auc_score(y[i:j], pred)),
                )
            row.update(
                dataset="creditcard",
                fold=fold,
                train_n=i,
                test_n=j - i,
                positives=int(y[i:j].sum()),
                **metrics[key],
            )
            print(seed, fold, row["method"], round(row["ap"], 6), row["features"], flush=True)
            yield row


def summarize(rows):
    """Measure variation across selector seeds, keeping external periods fixed."""
    summary = {}
    for name in VARIANTS:
        group = [r for r in rows if r["method"] == name]
        per_seed = {}
        for seed in SELECTOR_SEEDS:
            window_rows = [r for r in group if r["seed"] == seed]
            assert sorted(r["fold"] for r in window_rows) == [1, 2, 3]
            per_seed[str(seed)] = float(np.mean([r["ap"] for r in window_rows]))
        means = list(per_seed.values())
        outside = [r["outside"] for r in group if r["outside"] is not None]
        summary[name] = dict(
            ap_by_seed=per_seed,
            mean_ap=float(np.mean(means)),
            ap_seed_sd=float(np.std(means, ddof=1)),
            mean_k=float(np.mean([r["k"] for r in group])),
            mean_outside=float(np.mean(outside)) if outside else None,
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".benchmark-data"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        x, y, clock = load_data(args.data, "creditcard", args.download)
        metrics = {}
        rows = [r for seed in SELECTOR_SEEDS for r in run(x, y, clock, seed, metrics)]
    record = dict(
        versions=dict(
            mifsift=ms.__version__,
            torch=torch.__version__,
            catboost=catboost.__version__,
            sklearn=sklearn.__version__,
            numpy=np.__version__,
        ),
        settings=SETTINGS,
        catboost_seed=SEED,
        selector_seeds=SELECTOR_SEEDS,
        top_k=K,
        summary=summarize(rows),
        rows=rows,
    )
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
