"""Replay the same exposed cohorts with separate, genuinely late publication messages.

    PYTHONPATH=src python benchmarks/delivery_01011.py --output delivery.json --table delivery.csv

This checks deterministic feature parity, not a new quality estimate. The producer
alone has the complete table. The consumer receives neither labels nor scheduled
release times for values that have not yet been delivered.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from time import perf_counter

import pandas as pd
from auto_0103 import snapshot
from cohorts_01011 import digest
from discovery_data import simulate
from serving_01011 import PLAN, SPEC, _stream
from sklearn.base import clone

import mifsift as ms


def messages(events):
    """Emit a decision with an optional value and at most one late value per event."""
    events = events.reset_index(drop=True)
    visible = events.published <= events["at"]
    columns = ["customer", "at", "amount"]
    queries = events[columns].assign(
        amount=events.amount.where(visible), seen=events["at"], query=True
    )
    delayed = ~visible & (events.published <= events["at"].max())
    updates = events.loc[delayed, columns].assign(seen=events.published[delayed], query=False)
    # Stable original event position breaks publication-time ties in both replays.
    stream = pd.concat([queries, updates]).rename_axis("event_id").reset_index()
    return stream.sort_values(["seen", "event_id"], ignore_index=True)


def consume(stream, checkpoint, pause, chunk=509):
    """Only this function sees the stream in the form delivered to serving."""
    live = ms.DecayFeatures("customer", "at", "amount", decision_time="seen", **PLAN["profiles"])
    results = []
    for lo, hi in [(0, pause), (pause, len(stream))]:
        for pos in range(lo, hi, chunk):
            block = stream.iloc[pos : min(hi, pos + chunk)]
            out = live.partial_fit_transform(block[["at", "customer", "amount", "seen"]])
            # A publication updates history only. It never requests another decision.
            queries = block["query"]
            result = out.loc[queries]
            result.index = block.loc[queries, "event_id"].to_numpy()
            results.append(result)
        if hi == pause:
            live.save_checkpoint(checkpoint, position=pause)
            live = clone(live).load_checkpoint(checkpoint, position=pause)
    return pd.concat(results)


def compare(events, checkpoint):
    if not events["at"].is_monotonic_increasing:
        raise ValueError("Expected decisions ordered by event time")
    offline = ms.DecayFeatures(
        "customer", "at", "amount", available_at="published", **PLAN["profiles"]
    ).fit_transform(events.reset_index(drop=True))
    stream = messages(events)
    assert "published" not in stream and stream["query"].sum() == len(events)
    assert stream.loc[~stream["query"], "seen"].gt(stream.loc[~stream["query"], "at"]).all()
    assert not stream.loc[stream.amount.notna(), "event_id"].duplicated().any()
    # Pause at a tied clock. Some amounts belonging to earlier decisions are still absent.
    ties = stream.index[stream.seen.duplicated()]
    pause = int(ties[ties >= len(stream) // 2][0])
    now = stream.seen.iloc[pause]
    absent = int(((events["at"] < now) & (events.published > now)).sum())
    assert absent > 0
    start = perf_counter()
    actual = consume(stream, checkpoint, pause)
    elapsed = perf_counter() - start
    pd.testing.assert_frame_equal(actual, offline, check_exact=True)
    return dict(
        decisions=len(events),
        columns=len(actual.columns),
        messages=len(stream),
        late_messages=int((~stream["query"]).sum()),
        not_delivered=int((events.published > events["at"].max()).sum()),
        absent_at_restart=absent,
        exact=True,
        seconds=elapsed,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert ms.__version__ == PLAN["edition"]
    rows = []
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        src = Path(ms.__file__).resolve().parents[1]
        before = snapshot(src, root / "before")
        arrays = simulate()
        for cohort in PLAN["cohorts"]:
            events, _, _ = _stream(arrays, cohort)
            row = dict(cohort=cohort, **compare(events, root / f"live-{cohort}.jsonl"))
            rows.append(row)
            print(row, flush=True)
        assert before == snapshot(src, root / "after")
    pd.DataFrame(rows).to_csv(args.table, index=False)
    report = dict(
        version=ms.__version__,
        source_sha256=before,
        protocol_sha256=digest(SPEC),
        exposure="Post-hoc input and checkpoint parity on the existing serving cohorts",
        runner_sha256=digest(Path(__file__)),
        serving_sha256=digest(Path(__file__).with_name("serving_01011.py")),
        results=rows,
    )
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
