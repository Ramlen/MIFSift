"""Check sensitivity to the size of the feature set selected by quick_select 0.6."""

import argparse
import json
import warnings
from pathlib import Path

import compare_versions as bench
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

import mifsift as ms


def measure(folder):
    main = json.loads(Path(__file__).with_name("results_070.json").read_text())
    indexed = {(r["dataset"], r["fold"], r["method"]): r for r in main}
    for ds in bench.DATASETS:
        x, y, clock = bench.load_data(folder, ds)
        cuts = bench.original.boundaries(clock, [0.4, 0.6, 0.8, 1.0])
        for fold, (i, j) in enumerate(zip(cuts, cuts[1:]), 1):
            # The old selector picked k on history alone, before the next test window.
            old = indexed[ds, fold, "quick_060"]
            k = len(old["features"])
            assert k and (old["train_n"], old["test_n"]) == (i, j - i)
            a, b = bench.original.boundaries(clock[:i], [0.6, 0.8])
            new = ms.quick_select(
                x.iloc[:i],
                y[:i],
                device="cpu",
                top_k=k,
                random_state=bench.SEED,
                split=tuple(np.split(np.arange(i), [a, b])),
                return_report=True,
            )
            # Classical methods return a sorted list independent of k.
            choices = {
                m: indexed[ds, fold, m]["features"][:k] for m in (*bench.CLASSIC, "quick_060")
            }
            choices["quick_070"] = new.features_to_add
            cache = {}
            for name, cols in choices.items():
                key = frozenset(cols)
                if key not in cache:
                    pred = bench.original.predict(x.iloc[:i], y[:i], x.iloc[i:j], cols)
                    cache[key] = (
                        float(average_precision_score(y[i:j], pred)),
                        float(roc_auc_score(y[i:j], pred)),
                    )
                ap, auc = cache[key]
                if name == "quick_060":
                    assert (ap, auc) == (old["ap"], old["auc"])
                print(ds, fold, name, k, len(cols), ap, flush=True)
                yield dict(
                    dataset=ds,
                    fold=fold,
                    method=name,
                    limit=k,
                    k=len(cols),
                    features=cols,
                    ap=ap,
                    auc=auc,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path(".benchmark-data"))
    p.add_argument("--output", type=Path, required=True)
    opt = p.parse_args()
    with threadpool_limits(limits=2), warnings.catch_warnings():
        warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
        rows = list(measure(opt.data))
    opt.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
