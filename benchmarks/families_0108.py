"""Paired AutoSelector comparison on two exposed datasets and a synthetic control.

python benchmarks/families_0108.py --baseline old/src --bike bike.zip --output families.json
"""

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import zipfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import mifsift as ms

SEED = 871031
BIKE = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"


def bike(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != BIKE:
        raise ValueError("Check Bike Sharing input")
    with zipfile.ZipFile(path) as a:
        (key,) = [k for k in a.namelist() if k.endswith("hour.csv")]
        data = pd.read_csv(a.open(key))
    data["at"] = pd.to_datetime(data.dteday) + pd.to_timedelta(data.hr, unit="h")
    data = data.sort_values("at", kind="stable").reset_index(drop=True)
    data["seen"] = data["at"] + pd.Timedelta(hours=2)
    data["network"] = 0
    plan = ms.as_of_split(data, "at", label_available_at="seen")
    y = (data.cnt > data.cnt.iloc[plan[0]].quantile(0.8)).to_numpy(int)
    cols = (
        "season yr mnth hr holiday weekday workingday weathersit temp atemp hum windspeed".split()
    )
    op = ms.TemporalFeatures(
        "network", "at", event_type="weathersit", types=(1, 2, 3), windows=(3, 24), short=3600.0
    )
    return (
        data[cols + ["at", "seen", "network"]],
        y,
        tuple(plan[i] for i in range(3)),
        dict(schema=dict(time="at", label_available_at="seen", features=cols), builders=[op]),
    )


def vectors(case):
    if case == "digits":
        d = load_digits()
        x = d.images[:, :, :4].reshape(-1, 32)
        v = d.images[:, :, ::-1][:, :, :4].reshape(-1, 32)
        y = (d.target == 8).astype(int)
    else:
        rng = np.random.default_rng(108031)
        x = rng.normal(size=(5000, 8))
        x /= np.linalg.norm(x, axis=1)[:, None]
        y = rng.binomial(1, 0.05, len(x))
        v = x * (2 * y[:, None] - 1) + rng.normal(scale=0.11, size=x.shape)
        if case == "null":
            y = rng.binomial(1, 0.05, len(x))
    frame = pd.DataFrame(np.column_stack([x, v])).add_prefix("pixel_")
    raw = frame.columns.tolist()
    frame["left"] = list(x)
    frame["right"] = list(v)
    parts = np.split(np.arange(len(y)), [3 * len(y) // 5, 4 * len(y) // 5])
    spec = ms.VectorSpec(x.shape[1], "coordinates", "v1")
    builder = ms.EmbeddingFeatures({"left": spec, "right": spec}, pairs=[("left", "right")])
    return frame, y, parts, dict(schema={"features": raw}, builders=[builder])


def evaluate(args):
    with threadpool_limits(limits=1):
        x, y, (train, tune, audit), kwargs = (
            bike(args.bike) if args.case == "bike" else vectors(args.case)
        )
        assert np.array_equal(train, np.arange(len(train)))
        start = perf_counter()
        selector = ms.AutoSelector(effort=args.effort, **kwargs)
        z = selector.fit_transform(x.iloc[train], y[train])
        # Include unlabelled observations in the gap before the next period.
        held = x.iloc[len(train) :]
        fallback = False
        try:
            future = selector.transform(held)
        except ValueError as err:
            if (ms.__version__, args.case, args.effort, str(err)) != (
                "0.10.7",
                "bike",
                "heavy",
                "Missing time or coordinates for class geometry",
            ):
                raise
            # 0.10.7's composer omitted the timestamp needed by geometry.
            # Replay those exact fitted recipes with the missing clock supplied.
            # This is an assisted quality comparison only. Discard its timings.
            fallback = True
            joined = pd.concat(
                [
                    held[selector._extra_ + ["at"]],
                    *[op.transform(held) for op in selector.builders_],
                ],
                axis=1,
            )
            future = selector._inner_.transform(joined)
        assert future.columns.equals(z.columns)
        elapsed = perf_counter() - start
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            1024**2 if sys.platform == "darwin" else 1024
        )
        matrix = pd.concat([z, future]).to_numpy(float)
        assert len(matrix) == len(y)
        options = []
        for depth in (2, 4):
            model = HistGradientBoostingClassifier(
                max_depth=depth,
                max_iter=55,
                early_stopping=False,
                random_state=SEED,
                l2_regularization=1.0,
            ).fit(matrix[train], y[train])
            options.append(
                (average_precision_score(y[tune], model.predict_proba(matrix[tune])[:, 1]), model)
            )
        _, best = max(options, key=lambda pair: pair[0])
        score = best.predict_proba(matrix[audit])[:, 1]
        return dict(
            version=ms.__version__,
            sizes=list(map(len, (train, tune, audit))),
            features=selector.selected_features_,
            assisted=fallback,
            seconds=None if fallback else elapsed,
            peak_mib=None if fallback else round(peak, 1),
            builders=[type(b).__name__ for b in selector.builders_],
            depth=best.max_depth,
            confirmed=bool(selector.audit_.confirmed.item()),
            ap=average_precision_score(y[audit], score),
            scores=score.tolist(),
            truth=y[audit].tolist(),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--bike", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case")
    parser.add_argument("--effort")
    args = parser.parse_args()
    if args.case:
        print(json.dumps(evaluate(args), allow_nan=False))
        return
    from validation_0107 import paired

    result = dict(
        exposure="Bike and Digits reuse 0.10.7. Sphere + independent labels use fresh seed 108031. Same frames and ordered splits in both releases. One fresh CPU process per cell.",
        bike_sha256=BIKE,
        seed=SEED,
        trials=[],
    )
    for case in ("bike", "digits", "sphere", "null"):
        for effort in ("light", "medium", "heavy") if case in ("bike", "digits") else ("medium",):
            runs = {}
            sources = [args.baseline, Path("src")]
            if len(result["trials"]) % 2:
                sources.reverse()
            for source in sources:
                env = dict(
                    os.environ,
                    PYTHONPATH=str(source.resolve()),
                    OMP_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                )
                command = [
                    sys.executable,
                    __file__,
                    "--case",
                    case,
                    "--effort",
                    effort,
                    "--bike",
                    str(args.bike),
                ]
                run = json.loads(
                    subprocess.check_output(command, env=env, text=True).splitlines()[-1]
                )
                runs[run["version"]] = run
                print(case, effort, run["version"], run["ap"], len(run["features"]), flush=True)
            a, b = runs["0.10.7"], runs["0.10.8"]
            truth = a.pop("truth")
            assert truth == b.pop("truth") and a["sizes"] == b["sizes"]
            change = paired(
                np.asarray(truth),
                np.asarray(a.pop("scores")),
                np.asarray(b.pop("scores")),
                {"digits": 10, "bike": 24}.get(case, 1),
            )
            result["trials"].append(dict(dataset=case, effort=effort, runs=runs, change=change))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
