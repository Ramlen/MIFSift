"""Independent hold-out review queues on IID simulations under a locked policy.

    PYTHONPATH=src python benchmarks/confirmation_01011.py \
        --output confirmation.json --table confirmation.csv

This is an external, exchangeability-dependent diagnostic. No MIFSift thresholds
are modified. The test only addresses enrichment inside one pre-specified queue.
"""

import argparse
import json
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from auto_0103 import snapshot
from cohorts_01011 import digest
from scipy.stats import binomtest, hypergeom
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import mifsift as ms

SPEC = Path(__file__).with_name("protocol_confirmation_01011.json")
PLAN = json.loads(SPEC.read_text())


def _queue(seed, name, y, score, op):
    n = len(y)
    # Row positions are a frozen key independent of the simulated labels.
    pick = ms.allocate_alerts(
        score, max_alert_rate=0.05, tie_breaker=np.arange(n), return_mask=True
    )
    k, m, hits = int(pick.sum()), int(y.sum()), int(y[pick.to_numpy()].sum())
    assert k == n // 20 and 0 < m < n
    p = float(hypergeom.sf(hits - 1, n, m, k))
    ap = float(average_precision_score(y, score))
    internal = bool(op.confirmed_features_)
    return dict(
        seed=seed,
        scenario=name,
        selected=len(op.selected_features_),
        internal=internal,
        rows=n,
        positive=m,
        alerts=k,
        hits=hits,
        precision=hits / k,
        recall=hits / m,
        ap=ap,
        p=p,
        accepted=internal and ap > m / n and p <= 0.05,
    )


def trial(seed):
    rng = np.random.default_rng(seed)
    n = PLAN["size"]
    end = PLAN["fit"]
    y = (rng.random(n) < PLAN["prior"]).astype(int)
    noise = rng.standard_normal((n, PLAN["width"]))
    for label, offset in (("null", 0.0), ("stable", 2.5)):
        frame = pd.DataFrame(noise.copy(), columns=[f"x{i}" for i in range(PLAN["width"])])
        frame["x0"] += offset * y
        train, later = frame.iloc[:end], frame.iloc[end:]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
            op = ms.auto_select(train, y[:end], effort="light", schema={"mode": "table"})
        model = HistGradientBoostingClassifier(
            max_depth=3, max_iter=40, random_state=42, early_stopping=False
        )
        model.fit(op.transform(train), y[:end])

        def measure(x, model=model, op=op):
            return model.predict_proba(op.transform(x))[:, 1]

        yield _queue(seed, label, y[end:], measure(later), op)
        if offset:
            reverse = later.assign(x0=noise[end:, 0] - offset * y[end:])
            yield _queue(seed, "reversed", y[end:], measure(reverse), op)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    src = Path(ms.__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as d:
        before = snapshot(src, Path(d) / "before")
        reports = []
        with threadpool_limits(limits=1):
            for i in range(PLAN["replicates"]):
                reports.extend(trial(PLAN["seed_start"] + i))
                if (i + 1) % 16 == 0:
                    print(i + 1, flush=True)
        if before != snapshot(src, Path(d) / "after"):
            raise RuntimeError("Inputs changed")
    table = pd.DataFrame(reports)
    summary = {}
    for name, z in table.groupby("scenario"):
        methods = {}
        for flag in ["internal", "accepted"]:
            hits = int(z[flag].sum())
            interval = binomtest(hits, len(z)).proportion_ci(confidence_level=0.95, method="exact")
            methods[flag] = dict(
                hits=hits, n=len(z), rate=hits / len(z), lo=interval.low, hi=interval.high
            )
        summary[name] = dict(
            **methods, means=z[["ap", "precision", "recall", "selected"]].mean().to_dict()
        )
    table.to_csv(args.table, index=False)
    report = dict(
        summary=summary,
        results=reports,
        version=ms.__version__,
        source_sha256=before,
        protocol_sha256=digest(SPEC),
        runner_sha256=digest(Path(__file__)),
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
