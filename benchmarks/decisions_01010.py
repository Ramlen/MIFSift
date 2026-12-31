"""Cross light feature selection with two objectives on the same calibration block.

    python benchmarks/decisions_01010.py --csv canonical-csv --data data \
        --output benchmarks/decisions_01010.json --table decisions.csv

--data holds the original Credit Card ARFF (amounts and clock). The exposed
CSV audit blocks are unchanged. Labels are assumed mature at each boundary.
All prices are scenarios in arbitrary units, not realized financial losses.
"""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import mifsift as ms

SEED = 1010871
LOSS = "missed_loss"
OBJECTIVES = ("recall", "cost")


def synthetic(n=72000, seed=SEED):
    """Two competing mechanisms. Draw exposures before outcomes, never from y."""
    rng = np.random.default_rng(seed)
    premium = rng.random(n) < 0.06
    x = rng.normal(size=(n, 10))
    rare = rng.normal(size=n)
    risky = np.where(premium, rare > 1.3, x.sum(axis=1) / np.sqrt(x.shape[1]) > 2)
    y = (rng.random(n) < np.where(risky, 0.70, 0.001)).astype(np.int8)
    frame = pd.DataFrame(x, columns=[f"channel_{j}" for j in range(x.shape[1])])
    frame["premium"] = premium.astype(int)
    frame["rare_signal"] = rare
    return frame, y, np.where(premium, 1500.0, 15.0)


def cases(args):
    import public_data
    from regression_0108 import digest

    prior = json.loads(Path(__file__).with_name("regression_0109.json").read_text())
    for case in prior["trials"]:
        name = case["dataset"]
        if name not in ("creditcard", "handbook", "electricity"):
            continue
        path = args.csv / f"{name}-{case['seed']}.csv"
        if digest(path) != case["csv_sha256"]:
            raise ValueError(f"Different input for {name}")
        frame = pd.read_csv(path, float_precision="round_trip")
        y = frame.pop("target").to_numpy(np.int8)
        info = dict(csv_sha256=case["csv_sha256"], max_fpr=0.01, fp_cost=4.0, review_cost=1.0)
        if name == "creditcard":
            raw, labels, clock = public_data.load_data(args.data, name)
            np.testing.assert_array_equal(raw[frame.columns].to_numpy(), frame.to_numpy())
            np.testing.assert_array_equal(labels, y)
            loss = raw["Amount"].to_numpy()
            del raw
            a, b = clock.searchsorted([24 * 3600, 36 * 3600])
            info.update(
                max_fpr=0.001, fn_cost="Amount (cost only)", arff_sha256=public_data.FILES[name][2]
            )
        else:
            clock = frame["at"] = pd.to_datetime(frame["at"])
            if name == "handbook":
                a, b = clock.searchsorted(pd.to_datetime(["2018-06-30", "2018-08-06"]))
                loss = frame["value"].to_numpy()
                info.update(fn_cost="value (original feature available to all selectors)")
            else:
                a, b = 500 * 48, 700 * 48
                loss = 5.0
                info.update(max_fpr=0.05, fp_cost=1.0, review_cost=0.1, fn_cost=loss)
        assert 0 < a < b == case["train"] and len(y) - b == case["test"]
        assert clock[a - 1] < clock[a] and clock[b - 1] < clock[b]
        yield name, frame, y, loss, int(a), int(b), info

    frame, y, loss = synthetic()
    yield (
        "segments",
        frame,
        y,
        loss,
        36000,
        54000,
        dict(
            seed=SEED, max_fpr=0.01, fp_cost=4.0, review_cost=1.0, fn_cost="premium 1500, other 15"
        ),
    )


def predict(train, future, labels, model):
    if not train.shape[1]:
        return np.full(len(future), labels.mean())
    train, future = train.copy(deep=False), future.copy(deep=False)
    for col in train:
        if not pd.api.types.is_numeric_dtype(train[col]):
            train[col] = train[col].astype("category")
            future[col] = pd.Categorical(future[col], categories=train[col].cat.categories)
    hgb = HistGradientBoostingClassifier(**model).fit(train, labels)
    return hgb.predict_proba(future)[:, 1]


def trial(frame, y, loss, a, b, selection, model, limits, prices):
    """Fit on [:a], fix both thresholds on [a:b], and price each on [b:]."""
    train, future = frame.iloc[:a], frame.iloc[a:]
    kwargs = {}
    if selection != "ap":
        if not np.isscalar(loss):
            train = train.assign(**{LOSS: loss[:a]})
        kwargs["policy"] = ms.OperatingPolicy(
            objective="cost" if selection == "unguarded" else selection,
            protect_ap=selection != "unguarded",
            **limits,
            **prices,
            fn_cost=loss if np.isscalar(loss) else LOSS,
        )
    start = perf_counter()
    op = ms.auto_select(train, y[:a], effort="light", **kwargs)
    early = op.transform(frame.iloc[:a])
    later = op.transform(future)
    seconds = perf_counter() - start
    assert LOSS not in early and early.columns.equals(later.columns)
    assert early.index.equals(train.index) and later.index.equals(future.index)
    scores = predict(early, later, y[:a], model)
    cal, audit = scores[: b - a], scores[b - a :]
    fn_cal, fn_audit = (loss, loss) if np.isscalar(loss) else (loss[a:b], loss[b:])
    cuts = {
        objective: ms.optimize_cutoff(
            y[a:b], cal, objective=objective, **limits, **prices, fn_cost=fn_cal
        ).iloc[0]
        for objective in OBJECTIVES
    }
    ap = average_precision_score(y[b:], audit)
    for objective, cut in cuts.items():
        report = (
            ms.decision_cost(y[b:], audit, cut.threshold, **prices, fn_cost=fn_audit)
            .iloc[0]
            .to_dict()
        )
        if np.isposinf(report["threshold"]):
            report["threshold"] = "+inf"  # Silent rule, JSON has no infinity.
        yield dict(
            selection=selection,
            cutoff_objective=objective,
            width=early.shape[1],
            features=list(early),
            decision=op.audit_.decision.iloc[0],
            seconds=seconds,
            ap=ap,
            calibration_status=cut.status,
            calibration_fpr=cut.fpr,
            calibration_recall=cut.recall,
            calibration_mean_cost=cut.mean_cost,
            over_fpr=bool(report["fpr"] > limits["max_fpr"]),
            below_recall=bool(report["recall"] < limits["min_recall"]),
            **report,
        )


def main():
    from auto_0103 import snapshot
    from fpr_0108 import MODEL

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("csv", "data", "output", "table"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    model = dict(MODEL, categorical_features="from_dtype")
    results = dict(
        exposure="Development. Exposed 0.10.9 audit suffixes plus new simulated segments. "
        "No calibration or audit labels in selection or HGB. Assume mature labels at boundaries.",
        timing="One light fit and both transforms, excluding downstream HGB and calibration.",
        model=model,
        versions=dict(
            mifsift=ms.__version__,
            numpy=np.__version__,
            pandas=pd.__version__,
            sklearn=sklearn.__version__,
        ),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scenarios={},
        rows=[],
    )
    source = Path(ms.__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(1):
        results["source_sha256"] = snapshot(source, Path(tmp) / "before")
        for name, frame, y, loss, a, b, info in cases(args):
            info["min_recall"] = 0.05
            for key, block in zip(
                ("train", "calibration", "audit"), np.split(y, [a, b]), strict=True
            ):
                info[key] = dict(rows=len(block), positives=int(block.sum()))
            results["scenarios"][name] = info
            limits = {k: info[k] for k in ("max_fpr", "min_recall")}
            prices = {k: info[k] for k in ("fp_cost", "review_cost")}
            for selection in ("ap", *OBJECTIVES, "unguarded"):
                rows = trial(frame, y, loss, a, b, selection, model, limits, prices)
                results["rows"].extend(dict(dataset=name, **row) for row in rows)
                print(name, selection, "done", flush=True)
        if snapshot(source, Path(tmp) / "after") != results["source_sha256"]:
            raise RuntimeError("Package sources changed during the benchmark")
    args.output.write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")
    table = pd.DataFrame(results["rows"]).drop(columns="features")
    for key in ("max_fpr", "min_recall", "fp_cost", "fn_cost", "review_cost"):
        table[key] = [results["scenarios"][name][key] for name in table.dataset]
    table.to_csv(args.table, index=False)


if __name__ == "__main__":
    main()
