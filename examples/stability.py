"""Compare pruning rules on fresh independent synthetic populations."""

import argparse

import pandas as pd
from compare import example


def simulate(model, repeats=20):
    runs = []
    signal = {"velocity", "region"}
    for seed in range(1000, 1000 + repeats):
        for weight in (0.0, 1.0):
            outcome = example(model, "cpu", seed=seed, stability=weight)
            selected = set(outcome.selected_features)
            runs.append(
                dict(
                    seed=seed,
                    stability=weight,
                    retained=len(selected & signal),
                    spurious=len(selected - signal),
                    exact=selected == signal,
                    audit_gain=outcome.audit.iloc[0].gain,
                )
            )
    results = pd.DataFrame(runs)
    print(results.to_string(index=False))
    print(
        results.groupby("stability")
        .agg(
            kept_signals=("retained", "sum"),
            kept_noise=("spurious", "sum"),
            exact_sets=("exact", "sum"),
            mean_gain=("audit_gain", "mean"),
            sd_gain=("audit_gain", "std"),
        )
        .to_string()
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="boost", choices=["boost", "catboost"])
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    simulate(args.model, args.repeats)
