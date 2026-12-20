"""One chronological comparison on synthetic transactions, with saved logits."""

from __future__ import annotations

import argparse

import numpy as np
from antifraud import transactions

from mifsift import Config, recommend


def example(model="boost", device="auto", infer=False, *, seed=92, stability=1.0):
    df = transactions(seed=seed)
    # Absolute positions in the original frame. Leave gaps for delayed outcomes.
    split = np.arange(59_000), np.arange(60_000, 79_000), np.arange(80_000, 100_000)
    # Local positions inside the discovery period only.
    cv = [(np.arange(stop - 500), np.arange(stop, stop + 14_000)) for stop in (30_000, 45_000)]
    return recommend(
        df,
        "fraud",
        conditional=["old_logit"],
        baseline="old_logit",
        categorical=["random_vendor"],
        method=["mi", "cmim", "raw_ap", "ap", "newton"],
        split=split,
        cv=cv,
        final_metric="ap",
        final_model=model,
        device=device,
        top_k=3,
        shortlist_size=5,
        min_gain=0.0005,
        stability=stability,
        p_value=infer,
        config=Config(bins=12, depth=3, iterations=25),
        random_state=42,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="boost", choices=["auto", "boost", "catboost"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--infer", action="store_true")
    args = parser.parse_args()
    choice = example(args.model, args.device, args.infer)
    print("Selected", choice.selected_features)
    for label, table in [
        ("Candidates", choice.ranking),
        ("Validation", choice.overview),
        ("Audit", choice.audit),
    ]:
        print(label)
        print(table.to_string(index=False))
