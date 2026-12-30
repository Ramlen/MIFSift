"""Confirmatory check of the final 0.10.7 wheel, after the categorical pilot change."""

import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import mifsift as ms

# Fix all seeds before opening scores. Binary mechanism with label delays and tied decision times.
ROOT = Path(__file__).parent
PLAN = dict(
    seeds=[127031, 127033, 127037, 127039, 127043, 127051],
    n=4800,
    repeats=3,
    target="Bernoulli(.11 for c in 0..4, .008 otherwise)",
    delay="independent 0..59 minutes",
    methods=["mi", "tree"],
    top_k=1,
    config="cat_encoding=auto",
    model="boost",
    split="as_of_split default 60/20/20",
    exposure="held out before the final categorical pilot fix was frozen",
    endpoint="chosen feature and pre-audit selection scores invariant to flipping outer audit labels",
)


def manifest():
    h = hashlib.sha256()
    package = Path(ms.__file__).parent
    for p in sorted(package.rglob("*.py")):
        h.update(p.relative_to(package).as_posix().encode() + b"\0")
        h.update(p.read_bytes())
    return dict(
        **PLAN,
        script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        package_sha256=h.hexdigest(),
        version=ms.__version__,
    )


def run(seed):
    rng = np.random.default_rng(seed)
    n = PLAN["n"]
    c = rng.integers(30, size=n)
    time = pd.date_range("2025", periods=n // 3, freq="min", tz="UTC").repeat(3)
    df = pd.DataFrame(
        dict(
            time=time,
            category=c.astype(str),
            noise=rng.normal(size=n),
            known=time + pd.to_timedelta(rng.integers(60, size=n), unit="min"),
            y=rng.binomial(1, np.where(c < 5, 0.11, 0.008)),
        )
    )
    plan = ms.as_of_split(df, "time", label_available_at="known")

    def fit():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
            return ms.recommend(
                df,
                "y",
                ["category", "noise"],
                method=PLAN["methods"],
                split=plan,
                final_model="boost",
                final_metric="ap",
                config=ms.Config(cat_encoding="auto"),
                top_k=1,
            )

    first = fit()
    df.loc[plan[2], "y"] = 1 - df.loc[plan[2], "y"]
    changed = fit()
    fields = ["method", "feature", "rank", "score"]
    pd.testing.assert_frame_equal(first.report[fields], changed.report[fields], check_exact=True)
    pd.testing.assert_series_equal(first.ranking["feature"], changed.ranking["feature"])
    stage = [h for h in plan.history if h["stage"] == "cat_pilot"]
    assert stage and any(h["candidates"] > h["used"] for h in stage)
    return dict(
        seed=seed,
        eligible=plan.report.used.tolist(),
        unchanged=True,
        first=first.ranking.feature.iloc[0],
        ap=float(first.audit.score.item()),
        prevalence=float(first.audit.audit_prevalence.item()),
        purged_per_pilot=int(max(h["candidates"] - h["used"] for h in stage)),
    )


if __name__ == "__main__":
    path = ROOT / "delayed_plan.json"
    if "--freeze" in sys.argv:
        with path.open("x") as f:
            json.dump(manifest(), f, indent=2)
    else:
        assert json.loads(path.read_text()) == manifest()
        results = [run(seed) for seed in PLAN["seeds"]]
        (ROOT / "delayed_results.json").write_text(json.dumps(results, indent=2))
        print(len(results), "invariant, mean AP", np.mean([r["ap"] for r in results]))
