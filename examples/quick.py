"""Compare the one-call shortlist with recommend on synthetic future periods."""

from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
from antifraud import transactions
from sklearn.model_selection import TimeSeriesSplit

from mifsift import quick_select, recommend


def run(rows=100_000, repeats=1, start=2000):
    records = []
    useful = {"velocity", "region"}
    for seed in range(start, start + repeats):
        df = transactions(n=rows, seed=seed)
        args = dict(
            target="fraud",
            baseline="old_logit",
            conditional=["old_logit"],
            categorical=["random_vendor"],
            device="cpu",
        )
        split = np.split(np.arange(rows), [3 * rows // 5, 4 * rows // 5])
        for method in ["quick", "recommend"] if seed % 2 == 0 else ["recommend", "quick"]:
            t = perf_counter()
            if method == "quick":
                r = quick_select(df, return_report=True, **args)
            else:
                r = recommend(df, split=split, cv=TimeSeriesSplit(3), final_model="boost", **args)
            elapsed = perf_counter() - t
            proposed = set(r.selected_features)
            a = r.audit.iloc[0]
            accepted = set(r.features_to_add) if method == "quick" else proposed
            records.append(
                dict(
                    seed=seed,
                    method=method,
                    seconds=elapsed,
                    events=int(df.fraud.sum()),
                    proposed=sorted(proposed),
                    kept=sorted(accepted),
                    useful=len(useful & accepted),
                    extra=len(accepted - useful),
                    exact=int(accepted == useful),
                    gain=a.gain,
                    audit_events=a.positives,
                )
            )
    results = pd.DataFrame(records)
    print(results.to_string(index=False))
    print(
        results.groupby("method")
        .agg(
            seconds=("seconds", "median"),
            useful=("useful", "sum"),
            extra=("extra", "sum"),
            exact=("exact", "sum"),
            mean_gain=("gain", "mean"),
        )
        .to_string()
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--start", type=int, default=2000)
    run(**vars(parser.parse_args()))
