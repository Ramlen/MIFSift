"""Public and controlled streams for the 0.10.0 benchmark. No pickles or downloaded code."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import expit

SEEDS = (19, 29)
SIM_URL = (
    "https://fraud-detection-handbook.github.io/fraud-detection-handbook/"
    "Chapter_3_GettingStarted/SimulatedDataset.html"
)


@dataclass
class Case:
    name: str
    seed: int
    base: np.ndarray
    inputs: pd.DataFrame
    y: np.ndarray
    # Half-open partitions [0, early), [early, end), [end, n).
    early: int
    end: int
    signal: np.ndarray | None = None
    groups: np.ndarray | None = None

    @property
    def stream(self):
        return "event" in self.inputs


def _simulate_customers(people, machines, days):
    """Match the Handbook's customer-specific RNGs. Use a spatial index for nearby terminals."""
    neighbours = cKDTree(machines).query_ball_point(people[:, :2], 5.0, return_sorted=True)
    records = []
    for i, destinations in enumerate(neighbours):
        if not destinations:
            continue
        rng = np.random.RandomState(i)
        sample_terminal = random.Random(i).choice
        mu, rate = people[i, 2:]
        rows = []
        for day in range(days):
            for _ in range(rng.poisson(rate)):
                second = int(rng.normal(43200, 20000))
                if 0 < second < 86400:
                    price = rng.normal(mu, mu / 2)
                    if price < 0:
                        price = rng.random_sample() * 2 * mu
                    rows.append((day * 86400 + second, i, sample_terminal(destinations), price))
        if rows:
            records.append(np.array(rows))
    table = np.concatenate(records)
    return table[np.argsort(table[:, 0], kind="stable")]


def _frauds(seconds, customer, terminal, amount, n_customers, n_terminals, days):
    """Apply overlapping scenarios in publication order, retaining the final binary label."""
    fraud = amount > 220
    cuts = seconds.searchsorted(np.arange(days + 1) * 86400)
    counts = [int(fraud.sum())]
    for ids, population, size, duration in (
        (terminal, n_terminals, 2, 28),
        (customer, n_customers, 3, 14),
    ):
        # The reference code loops up to, but excluding, the final simulated day.
        for day in range(days - 1):
            attacked = np.random.RandomState(day).choice(population, size, replace=False)
            a, b = cuts[day], cuts[min(days, day + duration)]
            rows = a + np.flatnonzero(np.isin(ids[a:b], attacked, kind="sort"))
            if ids is customer:
                rows = random.Random(day).sample(rows.tolist(), len(rows) // 3)
                amount[rows] *= 5
            fraud[rows] = True
        counts.append(int(fraud.sum()) - sum(counts))
    return fraud.astype(np.int8), counts


def simulate(n_customers=5000, n_terminals=10000, days=183):
    """Independent implementation of sections 2.1 to 2.5 at SIM_URL."""
    people = np.random.RandomState(0).uniform(size=(n_customers, 4))
    people *= [100, 100, 95, 4]
    people[:, 2] += 5
    terminals = np.random.RandomState(1).uniform(0, 100, size=(n_terminals, 2))
    t, client, machine, cost = _simulate_customers(people, terminals, days).T
    t, client, machine = (a.astype(np.int32) for a in (t, client, machine))
    cost = cost.round(2)
    y, counts = _frauds(t, client, machine, cost, n_customers, n_terminals, days)
    return t, client, machine, cost, y, counts


def _events(entity, at, event, value):
    return pd.DataFrame(dict(entity=entity, at=at, event=event, value=value))


def handbook():
    time, client, _, cost, y, counts = simulate()
    info = dict(url=SIM_URL, rows=len(y), positives=int(y.sum()), additional_by_scenario=counts)
    # Complete histories of a predetermined tenth of the customer IDs.
    keep = client % 10 == 0
    time, client, cost, y = (v[keep] for v in (time, client, cost, y))
    at = pd.to_datetime(time, unit="s", origin="2018-04-01")
    base = np.column_stack((cost, at.hour, at.dayofweek >= 5))
    band = np.asarray(list("ABCD"))[np.searchsorted([25, 50, 100], cost)]
    x = _events(client, at, band, cost)
    a, b = time.searchsorted(np.array([30, 127]) * 86400)
    return Case("handbook", 0, base, x, y, int(a), int(b)), info


def credit(folder, download=False):
    from public_data import load_data

    x, y, seconds = load_data(folder, "creditcard", download)
    old = ["Amount", "V1", "V2"]
    a, b = seconds.searchsorted([12 * 3600, 36 * 3600])
    return Case(
        "creditcard",
        0,
        x[old].to_numpy(),
        x.drop(columns=old),
        y,
        int(a),
        int(b),
        groups=seconds // 300,
    )


def electricity(folder, download=False):
    from compare_versions import FILES
    from public_data import source

    file = source(folder, "electricity", download, files=FILES)
    df = pd.read_csv(file, comment="@", header=None)
    y = df[8].eq("UP").to_numpy(np.int8)
    period = df[2].to_numpy().reshape(-1, 48)
    assert len(y) == 45312 and y.sum() == 19237 and np.all(period == period[0])
    a, b = 200 * 48, 700 * 48
    price = df[3].to_numpy()
    cuts = np.quantile(price[:a], [0.25, 0.5, 0.75])
    code = np.asarray(list("ABCD"))[np.searchsorted(cuts, price)]
    at = pd.date_range("2000-01-01", periods=len(df), freq="30min")
    x = _events(0, at, code, price)
    return Case("electricity", 0, df[[1, 2]].to_numpy(), x, y, a, b)


def tabular(seed, null=False):
    rng = np.random.default_rng([100, seed, 1])
    n = 30000
    base = rng.normal(size=(n, 1))
    inputs = pd.DataFrame(rng.integers(2, size=(n, 8)), columns=list("abcdefgh"))
    for j in range(4):
        inputs[f"noise{j}"] = rng.normal(size=n)
    planted = inputs[["a", "b", "c"]].all(axis=1).to_numpy()
    p = 0.02 if null else expit(-6 + 0.9 * base[:, 0] + 4 * planted)
    y = (rng.random(n) < p).astype(np.int8)
    name = "null_rules" if null else "conjunction"
    return Case(name, seed, base, inputs, y, 6000, 22000, None if null else planted)


def temporal(seed, mechanism):
    rng = np.random.default_rng([100, seed, 2])
    steps, clients = 120, 240
    shape = (steps, clients)
    base = rng.normal(size=shape)
    v = rng.normal(size=shape)
    code = rng.integers(5, size=shape)
    if mechanism == "ordered":
        # The last 10 completed events contain A, B, C in adjacent positions.
        hits = np.zeros(shape, bool)
        hits[2:] = (code[:-2] == 0) & (code[1:-1] == 1) & (code[2:] == 2)
        signal = np.zeros(shape, bool)
        for lag in range(1, 9):
            signal[lag:] |= hits[:-lag]
    elif mechanism == "shifted":
        # An earlier segment carries the entire extra signal, the last five are noise.
        signal = np.zeros(shape, bool)
        signal[10:] = np.mean([v[10 - lag : -lag] for lag in range(6, 11)], axis=0) > 0.65
    else:
        assert mechanism == "null_stream"
        signal = None
    p = 0.02 if signal is None else expit(-6 + 0.9 * base + 4 * signal)
    y = (rng.random(shape) < p).astype(np.int8)
    x = _events(
        np.tile(np.arange(clients), steps),
        pd.date_range("2020-01-01", periods=steps, freq="h").repeat(clients),
        np.asarray(list("ABCDE"))[code.ravel()],
        v.ravel(),
    )
    return Case(
        mechanism,
        seed,
        base.reshape(-1, 1),
        x,
        y.ravel(),
        clients * 30,
        clients * 90,
        None if signal is None else signal.ravel(),
    )
