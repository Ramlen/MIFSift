"""One in-memory conditional interaction. Python benchmarks/large_vector_082.py"""

import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd

from mifsift import Config, select


def run(n, seed=82):
    rng = np.random.default_rng(seed)
    names = ["w1", "a", "w2", "b", "c", "w3", "z"]
    frame = pd.DataFrame(
        {key: rng.integers(0, 2, size=n, dtype=np.int8) for key in names}, copy=False
    )
    parity = (frame.a ^ frame.b ^ frame.c ^ frame.z).to_numpy()
    y = (rng.random(n, dtype=np.float32) < 0.0005 + parity * np.float32(0.019)).astype(np.int8)
    del parity
    opt = dict(config=Config(bins=2), conditional="z", top_k=3, device="cpu")
    results = {}
    for method in ["mi", "pair_mi", "unique_mi", "shapley_mi"]:
        select(frame.iloc[:10000], y[:10000], method=method, **opt)
        start = perf_counter()
        t = select(frame, y, method=method, **opt)
        results[method] = dict(
            seconds=perf_counter() - start,
            selected=t.loc[t.selected, "feature"].tolist(),
            states=int(t.joint_states[0]) if "joint_states" in t else None,
            scores=t.set_index("feature").score.to_dict(),
        )
    return dict(rows=n, seed=seed, positives=int(y.sum()), results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=10_000_000)
    options = parser.parse_args()
    print(json.dumps(run(options.rows), indent=2, allow_nan=False))
