"""Check bounded training and streaming on a million resident numeric rows."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from discovery_0100 import rss

import mifsift as ms


def main():
    rng = np.random.default_rng(141)
    n, width = 1_000_000, 24
    x = pd.DataFrame(
        rng.standard_normal((n, width), dtype=np.float32),
        columns=[f"x{i}" for i in range(width)],
    )
    y = rng.random(n) < np.where(x.x0 > 1.5, 0.24, 0.003)
    before = rss()
    start = perf_counter()
    op = ms.AutoSelector("heavy").fit(x, y)
    elapsed = perf_counter() - start
    assert op.sample_["window_rows"] <= 96_000
    assert "x0" in op.selected_features_
    seen = batches = largest = 0
    start = perf_counter()
    for part in op.transform_batches(x, batch_size=16_384):
        assert part.index.equals(x.index[seen : seen + len(part)])
        np.testing.assert_array_equal(part.x0, x.x0.iloc[seen : seen + len(part)])
        seen += len(part)
        batches += 1
        largest = max(largest, len(part))
    assert seen == n and largest <= 16_384
    result = dict(
        version=ms.__version__,
        sample=op.sample_,
        width=width,
        features=op.selected_features_,
        batches=batches,
        largest_batch=largest,
        fit_seconds=round(elapsed, 4),
        transform_seconds=round(perf_counter() - start, 4),
        initial_peak_mib=before,
        peak_mib=rss(),
    )
    print(result)
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
