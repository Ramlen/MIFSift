"""Time-local replay of 0.10.9 thresholds plus independent synthetic trajectories.

PYTHONPATH=src python benchmarks/monitor_01010.py --bike bike.zip --data data --output monitor.json
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import fpr_0109 as prior
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from mifsift.monitor import diagnose_drift
from mifsift.operating import calibrate_cutoff

PRIOR = json.loads(Path(__file__).with_name("fpr_0109.json").read_text())
SEED = 1010981
REPEATS = 120
MIN_RECALL = 0.50


def replay(key, loader, path):
    """Reuse the original preprocessing, training and frozen-rule checks."""
    original = prior.replay
    expected = PRIOR[key]
    result = {}

    def inspect(y, s, at, seen, cuts, window, limit):
        full = original(y, s, at, seen, cuts, window, limit)
        if window != expected["window"]:
            return full
        old = pd.DataFrame(expected["rolling"]["blocks"])
        for col in ("threshold", "fp", "tp", "negatives", "positives"):
            np.testing.assert_array_equal(full[col], old[col])
        fixed = expected["guarded"]["blocks"][0]["threshold"]
        report = diagnose_drift(
            y,
            s,
            fixed,
            max_fpr=limit,
            min_recall=MIN_RECALL,
            time=at,
            available_at=seen,
            cutoffs=cuts,
            window=window,
            confidence_level=prior.CONFIDENCE,
            audit_at=seen.max() + pd.Timedelta(seconds=1),
        )
        np.testing.assert_array_equal(report.adaptive_threshold, old.threshold)
        for col in ("cutoff", "decision_at"):
            report[col] = report[col].astype(str)
        result.update(
            window=window,
            split=expected["split"],
            released_late=int(report.excluded.sum()),
            blocks=report.to_dict("records"),
        )
        return full

    # Hook only the evaluation callback. The prior script still checks
    # the complete-maturity replay on the same scores as in 0.10.9.
    with patch.object(prior, "replay", inspect):
        loader(path)
    assert result
    return result


def simulation():
    rng = np.random.default_rng(SEED)
    neg, pos = 3000, 300
    n = neg + pos
    dates = pd.date_range("2026-01-01", periods=7, freq="D")
    at = dates[:-1].repeat(n)
    seen = at + pd.to_timedelta(np.where(np.arange(len(at)) % 20 == 0, 25, 1), unit="h")
    y = np.tile(np.repeat([0, 1], [neg, pos]), len(dates) - 1)
    limit, minimum = 0.01, 0.75
    changed = at >= dates[2]
    targets = {"stable": "keep", "location": "recalibrate", "ranking": "review_model"}
    paths = {k: [] for k in targets}
    for _ in range(REPEATS):
        s = rng.normal(4.0 * y, 1)
        fixed = calibrate_cutoff(
            s[(at == dates[0]) & (seen < dates[1]) & (y == 0)],
            limit,
            confidence_level=prior.CONFIDENCE,
        )
        for name, shift in (("stable", 0), ("location", 1.0), ("ranking", -3.0 * y)):
            report = diagnose_drift(
                y,
                s + shift * changed,
                fixed,
                max_fpr=limit,
                min_recall=minimum,
                time=at,
                available_at=seen,
                cutoffs=dates[1:-1],
                audit_at=dates[-1],
                window="1D",
            )
            assert report.adaptive_threshold.iloc[0] == fixed
            paths[name].append(report)

    def summarize(name, runs):
        target = targets[name]
        count = sum(int(r.action.iloc[-1] == target) for r in runs)
        interval = binomtest(count, len(runs)).proportion_ci(confidence_level=0.95)
        fields = ["fixed_fpr", "fixed_recall", "adaptive_fpr", "adaptive_recall", "best_recall"]
        return dict(
            final_target=target,
            final_count=count,
            exact95=[interval.low, interval.high],
            periods=[
                dict(
                    action=dict(Counter(r.action.iloc[i] for r in runs)),
                    means={k: float(np.mean([r[k].iloc[i] for r in runs])) for k in fields},
                )
                for i in range(len(runs[0]))
            ],
        )

    return dict(
        seed=SEED,
        repeats=REPEATS,
        description="One calibration day, one baseline day, four days stable, +1 shift of both classes or -3 shift of positives. Paired N(4*y,1) innovations. Daily labels delayed 1h (95%) or 25h (5%). Pointwise binomial intervals over independent paths at final day.",
        negatives=neg,
        positives=pos,
        window="1D",
        max_fpr=limit,
        min_recall=minimum,
        scenarios={k: summarize(k, runs) for k, runs in paths.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "bike", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    for key in ("creditcard", "electricity"):
        digest = hashlib.sha256()
        with (args.data / f"{key}.arff").open("rb") as file:
            while chunk := file.read(1 << 20):
                digest.update(chunk)
        assert digest.hexdigest() == PRIOR["sha256"][key]
    with threadpool_limits(1):
        results = dict(
            exposure="Previously exposed 0.10.9 scores and periods. Same operating limits, frozen guarded and rolling thresholds, only labels known by each decision. Common illustrative minimum recall. No retraining. Exploratory simulation on new seeds.",
            versions=dict(
                numpy=np.__version__,
                pandas=pd.__version__,
                scipy=scipy.__version__,
                sklearn=sklearn.__version__,
            ),
            sha256=PRIOR["sha256"],
            model=prior.MODEL,
            confidence=prior.CONFIDENCE,
            patience=2,
            min_coverage=0.9,
            min_positives=20,
            min_audit_negatives=100,
            min_recall=MIN_RECALL,
            bike=replay("bike", prior.bike, args.bike),
            creditcard=replay("creditcard", prior.credit, args.data),
            electricity=replay("electricity", prior.power, args.data),
            simulation=simulation(),
        )
    args.output.write_text(json.dumps(prior.clean(results), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
