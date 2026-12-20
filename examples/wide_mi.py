"""Paired refits and optional masked critic. Run with python examples/wide_mi.py."""

from importlib.util import find_spec

import numpy as np
import pandas as pd

from mifsift import Config, select


def main():
    rng = np.random.default_rng(42)
    n = 4000
    data = pd.DataFrame(rng.normal(size=(n, 16)), columns=[f"x{i}" for i in range(16)])
    data["old"] = rng.normal(size=n)
    logit = -3.2 + data.old + 1.8 * data.x0 + 1.2 * (data.x1 * data.x2 > 0.6)
    data["event"] = rng.binomial(1, 1 / (1 + np.exp(-logit)))

    # Reserve the last 1000 rows for a later independent model evaluation.
    methods = ["permutation", "loco"]
    if find_spec("torch") is not None:
        methods.append("masked_mine")
    else:
        print("Install mifsift[torch] to include masked_mine.")
    report = select(
        data.iloc[:3000],
        "event",
        conditional=["old"],
        method=methods,
        cv=3,
        device="cpu",
        config=Config(mask_batch_size=8, neural_batch_size=256),
        top_k=5,
        random_state=42,
    )
    for name in methods:
        block = report[report.method == name]
        fields = ["feature", "score", "positive_folds", "selected"]
        if name == "masked_mine":
            fields += ["masked_joint_nats", "single_mask_steps"]
        else:
            fields += ["batch_delta_logloss"]
        print(name, block.metric.iloc[0])
        print(block.head(5)[fields].round(5).to_string(index=False))
    assert len(report) == len(methods) * 16


if __name__ == "__main__":
    main()
