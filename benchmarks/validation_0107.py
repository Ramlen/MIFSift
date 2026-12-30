"""Replay the preregistered audit for 0.10.7. The two holdouts are now exposed.

    python benchmarks/validation_0107.py --bike bike.zip --out results --freeze
    python benchmarks/validation_0107.py --bike bike.zip --out results

Use the UCI Bike Sharing zip (hour.csv). Results are development data after first use.
"""

import argparse
import hashlib
import json
import platform
import resource
import sys
import zipfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import binomtest
from sklearn.datasets import load_digits
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score as ap
from threadpoolctl import threadpool_limits

import mifsift as ms

SEED = 871031
REPS = 120
BOOT = 299
MODEL = dict(max_iter=55, early_stopping=False, random_state=SEED, l2_regularization=1.0)
PLAN = {
    "previously_exposed": "regression_0107.py, first five entries and frozen splits of auto_0106.json, two runs per selector",
    "first_pass_source_sha256": "290878db10b9fafb2d3f106b74f622e6190d4ca20eed86623a4bea98d7e1d858",
    "exposure": "Replay after version assignment, interface guards, layout fixes and release-aware categorical encoding. All holdouts already exposed by first pass. Do not treat as new evidence.",
    "held_out_until_first_freeze": {
        "digits": "sklearn digits, file order, 8 vs rest, mirror halves in row-major order, 60/20/20",
        "bike": "UCI hour.csv, cnt above training 80th percentile, no count predictors, 60/20/20, labels +2h",
        "sphere": "independent U and +/- U, 8 coordinates, 5% positives and independent controls",
        "transfer": "independent test event per client, same queries and refs for every summary",
        "errors": "correlated binary candidates, 2 methods x 4 features, 599 event permutations, alpha=.05",
        "oracle": "iid, n=5000, label-blind disjoint exact pairs, confidence .95",
    },
    "model": MODEL,
    "seed": SEED,
    "simulations": REPS,
    "bootstrap": BOOT,
    "protocol": "First 60% train, middle 20% select depth 2 vs 4 on AP, last 20% audit on frozen model. Paired resampling by 24-hour-sized blocks on Bike and 10-row blocks on digits. Sensitivity intervals, not guaranteed coverage.",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def peak():
    return round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
        1,
    )


def manifest(bike):
    h = hashlib.sha256()
    package = Path(ms.__file__).parent
    for p in sorted(package.rglob("*.py")):
        h.update(p.relative_to(package).as_posix().encode() + b"\0")
        h.update(p.read_bytes())
    return dict(
        **PLAN,
        package=ms.__version__,
        source_sha256=h.hexdigest(),
        bike_zip=digest(bike),
        script=digest(Path(__file__)),
        python=platform.python_version(),
        os=platform.system(),
        arch=platform.machine(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pandas=pd.__version__,
        sklearn=sklearn.__version__,
    )


def paired(y, left, right, chunk):
    rng = np.random.default_rng(SEED + 1)
    groups = [np.arange(i, min(i + chunk, len(y))) for i in range(0, len(y), chunk)]
    diffs = []
    for _ in range(BOOT):
        ix = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if y[ix].min() != y[ix].max():
            diffs.append(ap(y[ix], right[ix]) - ap(y[ix], left[ix]))
    return dict(
        delta=float(ap(y, right) - ap(y, left)),
        sensitivity=np.quantile(diffs, [0.025, 0.975]).tolist(),
        block=chunk,
    )


def fit(x, y, parts):
    train, tune, audit = parts
    start = perf_counter()
    attempts = []
    for depth in (2, 4):
        model = HistGradientBoostingClassifier(**MODEL, max_depth=depth).fit(x[train], y[train])
        p = model.predict_proba(x[tune])[:, 1]
        attempts.append((ap(y[tune], p), model, p))
    score, model, p = max(attempts, key=lambda t: t[0])
    pred = model.predict_proba(x[audit])[:, 1]
    result = dict(
        width=x.shape[1],
        tune=score,
        depth=model.max_depth,
        seconds=perf_counter() - start,
        ap=ap(y[audit], pred),
        peak_mib=peak(),
    )
    return result, pred, p


def evaluate(designs, y, parts, chunk):
    _, _tune, audit = parts
    results = {}
    base = None
    for key, x in designs.items():
        stats, pred, _dev = fit(np.asarray(x, float), y, parts)
        if base is None:
            base = pred
        stats.update(paired(y[audit], base, pred, chunk))
        results[key] = stats
    return dict(
        n=list(map(len, parts)),
        positive=int(y[audit].sum()),
        prevalence=y[audit].mean(),
        models=results,
    )


def geometry(x, v, y, chunk):
    dim = x.shape[1]
    spec = ms.VectorSpec(dim, "coordinates", "v1")
    frame = pd.DataFrame(dict(left=list(x), right=list(v)))
    parts = np.split(np.arange(len(y)), [3 * len(y) // 5, 4 * len(y) // 5])
    designs = {"raw": np.column_stack([x, v])}
    cost = {}
    for name, pairs, angles in [
        ("norm_stats", [], False),
        ("angles", [], True),
        ("pair", [("left", "right")], False),
    ]:
        start = perf_counter()
        z = ms.EmbeddingFeatures(
            {"left": spec, "right": spec}, pairs=pairs, angles=angles
        ).fit_transform(frame)
        if pairs:
            z = z.filter(regex="^pair__")
        designs[name] = z
        cost[name] = perf_counter() - start
    designs["raw_pair"] = np.column_stack([x, v, designs["pair"]])
    return dict(**evaluate(designs, y, parts, chunk), generation_seconds=cost)


def digits():
    ds = load_digits()
    data = ds.images
    y = (ds.target == 8).astype(int)
    return geometry(
        data[:, :, :4].reshape(-1, 32), data[:, :, ::-1][:, :, :4].reshape(-1, 32), y, 10
    )


def sphere():
    rng = np.random.default_rng(SEED)
    u = rng.normal(size=(5000, 8))
    u /= np.linalg.norm(u, axis=1)[:, None]
    y = rng.binomial(1, 0.05, len(u))
    right = u * (2 * y[:, None] - 1)
    return dict(
        signal=geometry(u, right, y, 1),
        independent=geometry(u, right, rng.binomial(1, 0.05, len(u)), 1),
    )


def bike(path):
    with zipfile.ZipFile(path) as a:
        (key,) = [k for k in a.namelist() if k.endswith("hour.csv")]
        data = pd.read_csv(a.open(key))
    data["at"] = pd.to_datetime(data.dteday) + pd.to_timedelta(data.hr, unit="h")
    data = data.sort_values("at", kind="stable").reset_index(drop=True)
    data["seen"] = data["at"] + pd.Timedelta(hours=2)
    data["network"] = 0
    plan = ms.as_of_split(data, "at", label_available_at="seen")
    y = (data.cnt > data.cnt.iloc[plan[0]].quantile(0.8)).to_numpy(int)
    cols = [
        "season",
        "yr",
        "mnth",
        "hr",
        "holiday",
        "weekday",
        "workingday",
        "weathersit",
        "temp",
        "atemp",
        "hum",
        "windspeed",
    ]
    x = data[cols].to_numpy(float)
    start = perf_counter()
    builder = ms.TemporalFeatures(
        "network", "at", event_type="weathersit", types=(1, 2, 3), windows=(3, 24), short=3600.0
    )
    past = builder.fit_transform(data)
    seconds = perf_counter() - start
    combined = np.column_stack([x, past])
    result = evaluate({"calendar_weather": x, "plus_history": combined}, y, plan, 24)
    result.update(generation_seconds=seconds, split=plan.report.to_dict("records"))
    # One scalar retained state, hour. This separate diagnostic uses fixed depth and calibration.
    train, tune, audit = plan

    def fixed(design):
        model = HistGradientBoostingClassifier(**MODEL, max_depth=4).fit(design[train], y[train])
        return model.predict_proba(design[audit])[:, 1], model.predict_proba(design[tune])[:, 1]

    g, c = fixed(combined)
    base, d = fixed(x[:, [3]])
    actual = y[audit]
    result["drop_to_hour"] = ms.information_loss(actual, g, x[audit, 3]).iloc[0].to_dict()
    result["brier_loco"] = float(((base - actual) ** 2 - (g - actual) ** 2).mean())
    result["block"] = ms.low_fpr(actual, g, grid=[0.01], target_prior=0.05).iloc[0].to_dict()
    result["frozen"] = (
        ms.audit_cutoff(
            actual,
            g,
            ms.calibrate_cutoff(c[y[tune] == 0], 0.01),
            reference_score=base,
            reference_threshold=ms.calibrate_cutoff(d[y[tune] == 0], 0.01),
        )
        .iloc[0]
        .to_dict()
    )
    return result


def transfer():
    rng = np.random.default_rng(SEED + 2)
    clients = 500
    per = 10
    ids = np.tile(np.arange(clients), per + 1)
    bank = clients * per
    latent = rng.normal(size=clients)
    x = rng.normal(size=len(ids))
    y = rng.binomial(1, 1 / (1 + np.exp(3 - 1.6 * x - latent[ids])))
    t = pd.date_range("2020", periods=len(ids), freq="min")
    df = pd.DataFrame(
        dict(
            person=ids,
            at=t,
            label=t + pd.Timedelta("13min"),
            index_at=t + pd.Timedelta("40min"),
            x=x,
        )
    )
    op = ms.HistoricalNeighbors(
        ["x"], "at", entity="person", scope="both", label_available_at="label", index_at="index_at"
    )
    start = perf_counter()
    op.fit(df.iloc[:bank], y[:bank])
    features = op.transform(df.iloc[bank:])
    seen = y[bank:]
    result = dict(
        seconds=perf_counter() - start,
        queries=clients,
        bank=bank,
        positive=int(seen.sum()),
        peak_mib=peak(),
    )
    for name in ("personal", "other"):
        ref = features.filter(regex=f"^ref__{name}__").copy()
        ref.columns = ref.columns.str.split("__").str[-1]
        scores = {
            "count": ref.prior,
            "raw": -ref.nearest_1.fillna(np.inf).replace(np.inf, 1e8),
            "tail": -ref.rank_tail.fillna(1),
        }
        result[name] = {
            k: dict(ap=ap(seen, s), **paired(seen, ref.prior.to_numpy(), s.to_numpy(), 1))
            for k, s in scores.items()
        }
        result[name].update(defined=int(ref.rank_tail.count()), n_mean=ref.n.mean())
    result["other_minus_personal"] = paired(
        seen,
        -features.ref__personal__rank_tail.fillna(1).to_numpy(),
        -features.ref__other__rank_tail.fillna(1).to_numpy(),
        1,
    )
    return result


def rate(samples):
    k = int(sum(samples))
    ci = binomtest(k, len(samples)).proportion_ci()
    return dict(rate=k / len(samples), low=ci.low, high=ci.high, count=k, n=len(samples))


def certificate():
    results = {}
    rng = np.random.default_rng(SEED + 3)
    for name, strength in [
        ("null", 0),
        ("xor", 0.5),
        ("weak", 0.12),
        ("wrong", 0.5),
        ("sparse", 0.5),
        ("nonlinear", 0.35),
    ]:
        rows = []
        for _ in range(REPS):
            n = 5000
            x, z = rng.integers(2, size=(2, n))
            u = rng.uniform(-1, 1, n)
            sign = 2 * ((np.abs(u) > 0.5).astype(int) if name == "nonlinear" else x ^ z) - 1
            g = 0.5 + strength * sign
            y = rng.binomial(1, g)
            if name == "wrong":
                g = 1 - g
            if name == "null":
                g = 0.5 + 0.4 * sign
            if name == "sparse":
                z = np.column_stack([z, rng.integers(10000, size=n)])
            r = ms.information_loss(y, g, z, independent_audit=True)
            rows.append(
                (
                    float(r.brier_lower.item()),
                    float(r.observed.item()),
                    float(r.matched_mass.item()),
                    float(((0.5 - y) ** 2 - (g - y) ** 2).mean()),
                )
            )
        lower, estimate, mass, loco = np.asarray(rows).T
        results[name] = dict(
            theta=strength**2,
            coverage=rate(lower <= strength**2),
            detected=rate(lower > 0),
            observed=estimate.mean(),
            lower=lower.mean(),
            matched_mass=mass.mean(),
            brier_loco=loco.mean(),
        )
    # Same XOR distribution, measured from a fitted model, including the existing CV LOCO selector.
    x, z = rng.integers(2, size=(2, 12000))
    y = x ^ z
    start = perf_counter()
    cv = ms.select(
        pd.DataFrame(dict(x=x[:6000], z=z[:6000])), y[:6000], method="loco", cv=3, device="cpu"
    )
    runtime = perf_counter() - start
    model = HistGradientBoostingClassifier(**MODEL, max_depth=2, min_samples_leaf=10).fit(
        np.column_stack([x, z])[:6000], y[:6000]
    )
    pred = model.predict_proba(np.column_stack([x, z])[6000:])[:, 1]
    start = perf_counter()
    bound = ms.information_loss(y[6000:], pred, z[6000:], independent_audit=True)
    results["loco_example"] = dict(
        certificate_seconds=perf_counter() - start,
        loco_seconds=runtime,
        metric="logloss",
        loco=cv.set_index("feature").score.to_dict(),
        lower=bound.brier_lower.item(),
    )
    return results


def events():
    rng = np.random.default_rng(SEED + 4)
    results = {}
    for alternative in (False, True):
        records = {key: [] for key in ["by", "bonferroni"]}
        for rep in range(REPS):
            n = 180
            x, z, w = rng.integers(2, size=(3, n))
            y = x ^ rng.binomial(1, 0.27, n) if alternative else rng.integers(2, size=n)
            data = pd.DataFrame(
                dict(x=x, z=z, w=w, duplicate=z ^ rng.binomial(1, 0.05, n), id=np.arange(n), y=y)
            )
            many = data.iloc[np.repeat(np.arange(n), 1 + np.arange(n) % 3)]
            test = ms.event_tests(
                many,
                "y",
                ["x", "z", "w", "duplicate"],
                event_id="id",
                n_permutations=599,
                random_state=SEED + rep,
                exchangeable=True,
            )
            for key, rej in [("by", test.reject), ("bonferroni", test.p_value * len(test) <= 0.05)]:
                false = (rej & ((test.feature != "x") if alternative else True)).sum()
                records[key].append(
                    (
                        false > 0,
                        bool((rej & (test.feature == "x")).any()),
                        false / max(1, rej.sum()),
                    )
                )
        for key, rows in records.items():
            error, power, fdp = np.asarray(rows).T
            results[key + ("_alt" if alternative else "_null")] = dict(
                any_false=rate(error), detect_x=rate(power), mean_fdp=fdp.mean()
            )
    return results


def prior():
    x = pd.DataFrame(
        dict(
            y=np.repeat([0, 1], 100),
            a=np.r_[np.zeros(150), np.ones(50)],
            b=np.r_[np.zeros(85), np.ones(115)],
        )
    )
    representative = x.iloc[np.repeat(np.arange(200), np.where(x.y, 1, 99))]
    a = ms.prior_information(x, "y", target_prior=0.01)
    b = ms.prior_information(representative, "y")
    c = ms.prior_information(x, "y")

    def scores(d):
        return d.pivot(index="feature", columns="method", values="score").to_dict()

    return dict(balanced=scores(c), corrected=scores(a), direct=scores(b))


def scale():
    result = []
    rng = np.random.default_rng(SEED + 5)
    for n in (10000, 100000):
        t = pd.date_range("2025", periods=n, freq="s")
        d = pd.DataFrame(
            dict(
                t=t,
                id=np.arange(n) % 128,
                seen=t + pd.to_timedelta(rng.integers(300, size=n), unit="s"),
            )
        )
        op = ms.TemporalFeatures("id", "t", available_at="seen")
        start = perf_counter()
        a = op.fit_transform(d)
        elapsed = perf_counter() - start
        split = n // 2
        op.fit(d.iloc[:split])
        b = pd.concat(op.transform_batches(d.iloc[i : i + 1000] for i in range(split, n, 1000)))
        pd.testing.assert_frame_equal(a.iloc[split:], b, check_exact=True)
        result.append(
            dict(
                family="gaps",
                rows=n,
                columns=a.shape[1],
                seconds=elapsed,
                peak_mib=peak(),
                parity=True,
            )
        )
        spec = ms.VectorSpec(16, "sphere", "1")
        frame = pd.DataFrame(
            {"a": list(rng.normal(size=(n, 16))), "b": list(rng.normal(size=(n, 16)))}
        )
        start = perf_counter()
        z = ms.EmbeddingFeatures({"a": spec, "b": spec}, pairs=[("a", "b")]).fit_transform(frame)
        result.append(
            dict(
                family="embeddings",
                rows=n,
                columns=z.shape[1],
                seconds=perf_counter() - start,
                peak_mib=peak(),
            )
        )
    return dict(measurements=result)


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return list(map(clean, obj))
    if isinstance(obj, np.generic):
        obj = obj.item()
    return None if isinstance(obj, float) and not np.isfinite(obj) else obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bike", type=Path, required=True)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    lock = args.out / "exposure_0107.json"
    frozen = manifest(args.bike)
    if args.freeze:
        with lock.open("x") as f:
            json.dump(frozen, f, indent=2)
            f.write("\n")
        return
    if json.loads(lock.read_text()) != frozen:
        raise RuntimeError("Manifest changed. Register a separate exploratory run.")
    result = {}
    for name, run in [
        ("prior", prior),
        ("events", events),
        ("certificate", certificate),
        ("scale", scale),
        ("transfer", transfer),
        ("sphere", sphere),
        ("digits", digits),
        ("bike", lambda: bike(args.bike)),
    ]:
        start = perf_counter()
        result[name] = clean(run())
        result[name]["total_seconds"] = perf_counter() - start
        print(name, round(perf_counter() - start, 2), peak(), flush=True)
        (args.out / "validation_0107.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
