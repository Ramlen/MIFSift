"""Check the q filter and sampled Shapley on the fixed 0.8.2 synthetic seeds."""

import json
from pathlib import Path

import numpy as np
from information_082 import BINS, SEEDS, K, synthetic

import mifsift as ms


def run():
    data = {}
    for case in ("null", "xor3", "rare_xor3", "copies"):
        trials = []
        for seed in range(SEEDS):
            x, y, _, _, truth = synthetic(case, seed)
            kwargs = dict(device="cpu", categorical=list(x), random_state=42, top_k=K)
            exact = ms.select(
                x,
                y,
                method=["unique_mi", "shapley_mi"],
                config=ms.Config(bins=BINS),
                p_value=True,
                n_bootstrap=999,
                filter_by_q=True,
                alpha=0.05,
                **kwargs,
            )
            approx = ms.select(
                x,
                y,
                method="shapley_mi",
                config=ms.Config(bins=BINS, shapley_exact_max=0, shapley_permutations=128),
                **kwargs,
            )
            outputs = {}
            for method, t in exact.groupby("method"):
                assert not t.loc[t.selected, "q_value"].gt(0.05).any()
                cols = t.loc[t.selected, "feature"].tolist()
                outputs[method] = {
                    "selected": cols,
                    "covered": sum(bool(set(g).intersection(cols)) for g in truth),
                    "q": t.set_index("feature").q_value.to_dict(),
                }
            diff = (
                approx.set_index("feature").score
                - exact[exact.method == "shapley_mi"].set_index("feature").score
            )
            cols = approx.loc[approx.selected, "feature"].tolist()
            outputs["sampled_unfiltered"] = {
                "selected": cols,
                "covered": sum(bool(set(g).intersection(cols)) for g in truth),
                "mae": float(diff.abs().mean()),
                "efficiency_error": float(abs(approx.score.sum() - approx.joint_score.iloc[0])),
            }
            trials.append(outputs)
        data[case] = trials
        for key in trials[0]:
            print(
                case,
                key,
                sum(bool(t[key]["selected"]) for t in trials),
                sum(t[key]["covered"] == 3 for t in trials),
            )
        print("MAE", np.mean([t["sampled_unfiltered"]["mae"] for t in trials]))
    return data


if __name__ == "__main__":
    Path(__file__).with_name("conditional_tests_082.json").write_text(
        json.dumps(run(), indent=2, allow_nan=False) + "\n"
    )
