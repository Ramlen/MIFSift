"""Longer single-row replay, including a coordinated release of delayed observations.

    PYTHONPATH=src python benchmarks/backlog_01011.py --output backlog.json --table backlog.csv

Development measurement motivated by unstable high percentiles in online_01011.
All times exclude construction, I/O, output verification and checkpointing.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from auto_0103 import snapshot
from cohorts_01011 import digest
from online_01011 import HISTORY, _bank, _measure
from threadpoolctl import threadpool_limits

import mifsift as ms

SEED = 114941
WARM_UP = 128
REQUESTS = 8192
BURST = 65536
ARRIVAL = REQUESTS // 2
CASES = ("immediate", "mixed", "waiting", "burst")


def events(kind):
    rng = np.random.default_rng(SEED)
    end = HISTORY + WARM_UP + REQUESTS
    clock = pd.date_range("2020", periods=end, freq="s")
    ids = np.arange(end) % HISTORY
    delay = rng.integers(0, 200_000, end)
    frame = pd.DataFrame(
        dict(person=ids, clock=clock, available=clock, amount=rng.normal(size=end))
    )
    if kind == "waiting":
        frame["available"] = clock + pd.Timedelta(days=7)
    elif kind == "mixed":
        lag = np.where(ids % 2 == 0, delay, 0)
        frame["available"] = clock + pd.to_timedelta(lag, unit="s")
    elif kind == "burst":
        # Strict availability: clock[release] values are first visible one tick later.
        release = HISTORY + WARM_UP + ARRIVAL
        frame.loc[HISTORY - BURST : HISTORY - 1, "available"] = clock[release]
    elif kind != "immediate":
        raise ValueError(kind)
    return frame


def replay(kind):
    data = events(kind)
    history, live = data.iloc[:HISTORY], data.iloc[HISTORY:]
    banks = [_bank(history) for _ in range(2)]
    reference = banks[0].transform(live).to_numpy()
    visible = np.searchsorted(
        np.sort(data.available.to_numpy()), live.clock.to_numpy(), side="left"
    )
    due = np.diff(visible, prepend=visible[0])
    rows = []
    for i in range(len(live)):
        request = i - WARM_UP
        part = live.iloc[i : i + 1]
        for j in (i % 2, 1 - i % 2):
            op = banks[j]
            pending = op.state_summary_["pending"]
            duration, result = _measure(op, part, j == 1)
            assert result.index.equals(part.index)
            assert np.array_equal(result.to_numpy()[0], reference[i], equal_nan=True)
            after = op.state_summary_["pending"]
            # Every row contains exactly one finite amount, also counted for a tie.
            assert after == HISTORY + i + 1 - visible[i]
            if request >= 0:
                assert pending + 1 - after == due[i]
                rows.append(
                    dict(
                        scenario=kind,
                        request=request,
                        branch="one_pass" if j else "two_calls",
                        milliseconds=duration,
                        released=int(due[i]),
                        before=pending,
                        after=after,
                    )
                )
        assert banks[0].state_summary_ == banks[1].state_summary_
    return pd.DataFrame(rows)


def summarize(table):
    for (kind, branch), rows in table.groupby(["scenario", "branch"], sort=False):
        assert len(rows) == REQUESTS
        times = rows.milliseconds
        q = times.quantile([0.5, 0.95, 0.99, 0.999])
        largest = rows.loc[rows.released.idxmax()]
        burst = None
        if kind == "burst":
            assert largest.request == ARRIVAL + 1 and largest.released == BURST + 1
            burst = float(largest.milliseconds)
        yield dict(
            scenario=kind,
            branch=branch,
            p50=q.iloc[0],
            p95=q.iloc[1],
            p99=q.iloc[2],
            p999=q.iloc[3],
            maximum=times.max(),
            maximum_at=int(rows.loc[times.idxmax(), "request"]),
            above_5ms=int((times > 5).sum()),
            most_released=int(largest.released),
            burst_ms=burst,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    src = Path(ms.__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as work, threadpool_limits(limits=1):
        before = snapshot(src, Path(work) / "before")
        samples = []
        for kind in CASES:
            samples.append(replay(kind))
            print(kind, len(samples[-1]))
        assert before == snapshot(src, Path(work) / "after")
    table = pd.concat(samples, ignore_index=True)
    report = dict(
        summary=list(summarize(table)),
        unit="ms",
        seed=SEED,
        history=HISTORY,
        requests=REQUESTS,
        warmup=WARM_UP,
        burst=BURST,
        release_at=ARRIVAL,
        version=ms.__version__,
        source_sha256=before,
        runner_sha256=digest(Path(__file__)),
        online_sha256=digest(Path(__file__).with_name("online_01011.py")),
        exposure="Engineering follow-up to online_01011. One owner. Single requests. Local CPU.",
    )
    print(pd.DataFrame(report["summary"]).to_string(index=False))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    table.to_csv(args.table, index=False)


if __name__ == "__main__":
    main()
