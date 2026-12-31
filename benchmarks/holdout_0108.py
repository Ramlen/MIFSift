"""Frozen post-development synthetic audit of explicit builders. Run after the CPU timings."""

import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import mifsift as ms


def manifest():
    digest = hashlib.sha256()
    folder = Path(ms.__file__).parent
    for p in sorted(folder.rglob("*.py")):
        digest.update(p.relative_to(folder).as_posix().encode() + b"\0")
        digest.update(p.read_bytes())
    return {
        "source_sha256": digest.hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "exposure": "Frozen after primary and additional real datasets and pilot sphere/null. New seeds and data-generating process. Synthetic, exploratory.",
        "cases": ["raw", "joint", "noise"],
        "seeds": list(range(418790, 418806)),
        "training": 3200,
        "future": 1600,
        "effort": "medium",
        "model": dict(max_depth=3, max_iter=55, early_stopping=False, random_state=42),
        "comparison": "0.10.8, family_tournament off / auto. Raw fields plus explicitly configured builders, generation off to isolate families. Pair by seed, same fixed future, no retuning.",
    }


def samples(case, seed, n):
    rng = np.random.default_rng(seed)
    user = np.arange(n) % 5
    delay = rng.exponential(10, n).astype(int) + 1
    clock = delay.cumsum()
    a = rng.normal(size=(n, 5))
    b = rng.normal(size=(n, 5))
    X = pd.DataFrame(
        dict(
            owner=user,
            at=pd.to_datetime(clock, unit="s"),
            left=list(a),
            right=list(b),
            amount=rng.lognormal(size=n),
            balance=rng.normal(size=n),
        )
    )
    past = X.groupby("owner")["at"].diff().dt.total_seconds()
    signal = {
        "raw": X.amount.gt(3) & X.balance.gt(-0.4),
        "joint": (past < 40) & ((a * b).sum(axis=1) > 1.5),
        "noise": np.zeros(n, dtype=bool),
    }[case]
    y = rng.binomial(1, np.where(signal, 0.68, 0.025))
    return X, y


def evaluate(case, seed, spec):
    n = spec["training"]
    X, y = samples(case, seed, n + spec["future"])
    vector = ms.VectorSpec(5, "local", "1")
    out = {"seed": seed}
    for mode in ("off", "auto"):
        fs = ms.AutoSelector(
            spec["effort"],
            generation="off",
            family_tournament=mode,
            schema={"features": ["amount", "balance"]},
            builders=[
                ms.TemporalFeatures("owner", "at", windows=(3,)),
                ms.EmbeddingFeatures({"left": vector, "right": vector}, pairs=[("left", "right")]),
            ],
        )
        x = fs.fit_transform(X.iloc[:n], y[:n])
        future = fs.transform(X.iloc[n:][fs.required_features_])
        model = HistGradientBoostingClassifier(**spec["model"]).fit(x, y[:n])
        p = model.predict_proba(future)[:, 1]
        out[mode] = dict(
            ap=average_precision_score(y[n:], p),
            width=x.shape[1],
            active=len(fs.builders_),
            confirmed=bool(fs.audit_.confirmed.item()),
        )
    return out


if __name__ == "__main__":
    path = Path(__file__).with_name("holdout_0108.json")
    spec = manifest()
    if sys.argv[1:] == ["--freeze"]:
        with path.open("x") as f:
            json.dump(spec, f, indent=2)
    else:
        if json.loads(path.read_text()) != spec:
            raise RuntimeError("Frozen experiment changed or already run")
        with warnings.catch_warnings(), threadpool_limits(limits=1):
            warnings.simplefilter("ignore", ms.UnconfirmedSelectionWarning)
            spec["results"] = {
                case: [evaluate(case, seed, spec) for seed in spec["seeds"]]
                for case in spec["cases"]
            }
        path.write_text(json.dumps(spec, indent=2, allow_nan=False) + "\n")
