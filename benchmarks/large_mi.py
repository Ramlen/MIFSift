"""Reproducible, in-RAM binary screening benchmark. No file or network input."""

import argparse
import json
import platform
import resource
import sys
import time

import numpy as np
import pandas as pd

from mifsift import Config, select


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=10_000_000)
    parser.add_argument("--noise", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--raw", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(20261220)
    n = args.rows
    y = (rng.random(n, dtype=np.float32) < 0.002).astype(np.int8)
    x = {
        "signal": rng.standard_normal(n, dtype=np.float32) + y * np.float32(2.5),
        "flag": np.bitwise_or(y, (rng.random(n, dtype=np.float32) < 0.03).astype(np.int8)),
    }
    for i in range(args.noise):
        x[f"noise_{i}"] = rng.standard_normal(n, dtype=np.float32)
    df = pd.DataFrame(x, copy=False)
    cfg = Config(bias_correction=not args.raw, feature_batch_size=4)
    # Include bin fitting, encoding, transfers, counting, correction, and report building.
    # Exclude random data generation and initial lazy library/device initialization.
    select(df.iloc[:10000], y[:10000], device=args.device, config=cfg)
    elapsed = []
    for _ in range(args.repeat):
        start = time.perf_counter()
        report = select(df, y, method="mi", device=args.device, config=cfg, top_k=2)
        elapsed.append(time.perf_counter() - start)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        json.dumps(
            dict(
                system=platform.system(),
                machine=platform.machine(),
                requested=args.device,
                device=report.iloc[0].device,
                device_ids=report.iloc[0].device_ids,
                gpu_count=int(report.iloc[0].gpu_count),
                n=n,
                features=len(df.columns),
                positives=int(y.sum()),
                corrected=cfg.bias_correction,
                seconds=elapsed,
                process_peak_mib=rss / (1024**2 if sys.platform == "darwin" else 1024),
                scores=dict(zip(report.feature, report.score)),
            ),
            indent=2,
        )
    )
    assert set(report[report.selected].feature) == {"signal", "flag"}


if __name__ == "__main__":
    main()
