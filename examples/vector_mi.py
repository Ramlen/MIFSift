"""One vector, three questions. Run with python examples/vector_mi.py."""

from itertools import product

import numpy as np
import pandas as pd

from mifsift import Config, select


def main():
    a, b, c, noise = np.tile(list(product([0, 1], repeat=4)), (100, 1)).T
    df = pd.DataFrame(dict(a=a, b=b, c=c, noise=noise, event=a ^ b ^ c))

    # Complete, balanced truth table. Turn off chance correction to see the identities.
    report = select(
        df,
        "event",
        method=["mi", "pair_mi", "unique_mi", "shapley_mi"],
        config=Config(bias_correction=False, mi_report_all=True),
        device="cpu",
    )
    print(report.pivot(index="feature", columns="method", values="score").round(4))
    shares = report[report.method == "shapley_mi"]
    print(shares[["feature", "joint_mi", "shapley_mi", "score_target", "score_feature"]])
    np.testing.assert_allclose(shares.shapley_mi.sum(), shares.joint_mi.iloc[0])

    # The protected feature is excluded from all permutations of the candidates.
    conditional = select(
        df,
        "event",
        features=["b", "c", "noise"],
        conditional=["a"],
        method=["unique_mi", "shapley_mi"],
        config=Config(bins=3),
        p_value=True,
        filter_by_q=True,
        n_bootstrap=999,
        device="cpu",
    )
    print(conditional[["method", "feature", "joint_score", "score", "q_value", "reason"]])

    # Force sampled orders on a small example to inspect Monte Carlo uncertainty.
    copies = select(
        df.assign(copy=1 - a),
        "event",
        method="shapley_mi",
        device="cpu",
        config=Config(shapley_exact_max=0, shapley_permutations=128),
        random_state=42,
    )
    print(copies[["feature", "shapley_mi", "shapley_se", "vector_duplicate_of", "selected"]])


if __name__ == "__main__":
    main()
