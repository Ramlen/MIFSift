"""Inputs for the prospective 0.10.11 comparisons. No private data or executable downloads.

    python benchmarks/cohorts_01011.py --download local-uci

Only archive checksums, synthetic recipes and aggregate measurements are committed.
See protocol_01011.json for source DOIs, exclusions and the predeclared splits.
"""

import argparse
import hashlib
import io
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import arff
from scipy.special import ndtr

PROTOCOL = Path(__file__).with_name("protocol_01011.json")
PLAN = json.loads(PROTOCOL.read_text())
ARCHIVES = {
    "aps": "5504d0402f54faaf97ac0ca085a621645763f5cfea2eb29c592b057d43d4db89",
    "occupancy": "4ae3f46aa98eedff564a9f6924d1635173e2fd2c816004342a9be93076d3a81a",
    "shoppers": "2972e6184d3ad7beaaa831d9fc2b059dc3ee29df69d1ec593c466a5cd8485d14",
    "seismic": "0acf2dc3a5df784ec77d1b8bfc4f7754ca88d0278828ce0684e4b1f73e04c37b",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def download(root):
    root.mkdir(exist_ok=True, parents=True)
    for name, spec in PLAN["public_cases"].items():
        dst = root / f"{name}.zip"
        if not dst.exists():
            url = f"https://archive.ics.uci.edu/static/public/{spec['uci']}/{spec['archive']}.zip"
            with urllib.request.urlopen(url, timeout=120) as src:
                data = src.read(80 << 20)
            if hashlib.sha256(data).hexdigest() != ARCHIVES[name]:
                raise ValueError(f"UCI archive changed for {name}. Inspect before use.")
            with dst.open("xb") as stream:
                stream.write(data)
        if digest(dst) != ARCHIVES[name]:
            raise ValueError(f"Expected the locked {name} archive")


@dataclass
class Cohort:
    frame: pd.DataFrame
    y: np.ndarray
    fit: int
    audit: int
    periods: np.ndarray | None = None
    signals: tuple = ()
    weak: tuple = ()


def _aps(archive, rng):
    def part(key):
        with archive.open(f"aps_failure_{key}_set.csv") as f:
            return pd.read_csv(f, skiprows=20, na_values=["na"])

    table = part("training")
    df = pd.concat([table.iloc[rng.permutation(len(table))], part("test")], ignore_index=True)
    labels = df.pop("class")
    assert set(labels) == {"pos", "neg"} and len(table) == 60000
    return Cohort(df, (labels == "pos").to_numpy(np.int8), 48000, len(table))


def _occupancy(archive, rng):
    def data(name):
        with archive.open(name + ".txt") as f:
            return pd.read_csv(f, index_col=0, parse_dates=["date"])

    df = pd.concat([data(name) for name in ("datatest", "datatraining", "datatest2")])
    df = df.sort_values("date", kind="stable", ignore_index=True)
    t = df.pop("date").to_numpy()
    stamps = np.unique(t)
    a, b = np.searchsorted(t, stamps[[len(stamps) // 2, len(stamps) * 7 // 10]])
    y = df.pop("Occupancy").to_numpy(np.int8)
    return Cohort(df, y, int(a), int(b), t)


def _shoppers(archive, rng):
    with archive.open("online_shoppers_intention.csv") as src:
        df = pd.read_csv(
            src,
            dtype=dict.fromkeys(
                ["OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType", "Weekend"],
                str,
            ),
        )
    df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
    month = df.pop("Month").map(
        dict(Feb=2, Mar=3, May=5, June=6, Jul=7, Aug=8, Sep=9, Oct=10, Nov=11, Dec=12)
    )
    assert month.notna().all()
    order = np.argsort(month.to_numpy(), kind="stable")
    df = df.iloc[order].reset_index(drop=True)
    y = df.pop("Revenue")
    assert pd.api.types.is_bool_dtype(y)
    del df["PageValues"]
    month = month.to_numpy()[order]
    return Cohort(df, y.to_numpy(np.int8), int((month <= 7).sum()), int((month <= 10).sum()), month)


def _seismic(archive, rng):
    stream = io.StringIO(archive.read("seismic-bumps.arff").decode("latin1"))
    values, _ = arff.loadarff(stream)
    df = pd.DataFrame(values[rng.permutation(len(values))])
    for name in df.select_dtypes(include="object"):
        df[name] = df[name].str.decode("ascii")
    y = df.pop("class").to_numpy(np.int8)
    return Cohort(df, y, len(y) * 3 // 5, len(y) * 4 // 5)


def public(name, root):
    path = root / f"{name}.zip"
    if digest(path) != ARCHIVES[name]:
        raise ValueError(f"Expected the locked {name} archive")
    readers = {"aps": _aps, "occupancy": _occupancy, "shoppers": _shoppers, "seismic": _seismic}
    with ZipFile(path) as archive:
        return readers[name](archive, np.random.default_rng(PLAN["seed"]))


def synthetic(mechanism, seed):
    """Late fields are intentionally outside a short prefix. Null columns are independent."""
    spec = PLAN["synthetic_protocol"]
    n, p = spec["n"], spec["width"]
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    a, b = sorted(rng.choice(np.arange(2 * p // 3, p), 2, replace=False))
    left, right = x[:, a], x[:, b]
    names = [f"x{i}" for i in range(p)]
    signals = [names[a], names[b]]
    weak = []
    tags = {}
    if mechanism in ("wide_xor", "categorical_xor_with_missing"):
        truth = (left > 0) ^ (right > 0)
        prob = np.where(truth, 0.98, 0.02)
        if mechanism == "categorical_xor_with_missing":
            for j in (a, b):
                values = np.where(x[:, j] > 0, "mobile", "web").astype(object)
                values[rng.random(n) < 0.08] = None
                tags[names[j]] = values
    elif mechanism == "nonmonotone_with_correlated_decoys":
        # Strong periodic feature with nearly zero linear correlation.
        latent = np.sin(18 * np.pi * ndtr(left)) > 0
        prob = np.where(latent, 0.97, 0.03)
        common = rng.normal(size=n)
        x[:, :56] += 0.12 * latent[:, None] + 0.12 * common[:, None]
        signals = [names[a]]
        weak = names[:56]
    elif mechanism == "rare_conjunction":
        prob = np.where((left > 1.28) & (right > 1.28), 0.72, 0.001)
    elif mechanism == "null":
        prob = np.full(n, 0.025)
        signals = []
    elif mechanism == "reversal":
        # A stable weak signal and a stronger one whose direction changes before tuning ends.
        direction = np.where(np.arange(n) < int(0.52 * n), 1.0, -1.0)
        prob = 1 / (1 + np.exp(3.2 - 0.8 * left - 1.6 * right * direction))
    else:
        raise ValueError(mechanism)
    y = (rng.random(n) < prob).astype(np.int8)
    df = pd.DataFrame(x, columns=names).assign(**tags)
    a = spec["fit"]
    return Cohort(df, y, a, a, signals=tuple(signals), weak=tuple(weak))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", type=Path, required=True)
    download(parser.parse_args().download)
