"""Compact, fully offline views of the public, synthetic and historical measurements."""

import json
from collections import defaultdict
from statistics import mean, median


def load_results(folder):
    def read(name):
        return json.loads((folder / f"{name}_01011.json").read_text(encoding="utf-8"))

    baseline, candidate = "0.10.10", "0.10.11"
    groups = defaultdict(list)
    for task in read("regression")["trials"]:
        for effort, versions in task["methods"].items():
            for version, runs in versions.items():
                for r in runs:
                    groups[task["dataset"], effort, version].append(
                        dict(
                            r,
                            fields=len(r["features"]),
                            names=r["features"],
                            audit=task["test"],
                            positives=task["positives"],
                            historical=True,
                        )
                    )
    exposed = read("public")["results"]
    controls = defaultdict(list)
    for row in exposed + read("synthetic")["results"]:
        if row["method"] in ("light", "medium", "heavy"):
            groups[row["dataset"], row["method"], row["version"]].append(row)
        elif row["repeat"] == 1:
            controls[row["dataset"]].append(
                {name: row[name] for name in ("method", "ap", "fields", "fpr", "recall")}
            )

    reduction = read("reduction")
    for row in reduction["results"]:
        name, method = row["dataset"], row["method"]
        if name not in ("miniboone", "phishing", "musk"):
            continue
        if method in ("medium", "heavy"):
            groups[name, method, row["version"]].append(row)
        else:
            controls[name].append({key: row[key] for key in ("method", "ap", "fields", "decision")})

    # Keep a consistent reading order despite alternating execution order.
    order = (
        "all",
        "reduction_path",
        "anova",
        "mi",
        "sklearn_mi",
        "mrmr",
        "xi",
        "oof_bins",
        "ensemble",
    )
    priority = {name: i for i, name in enumerate(order)}
    for rows in controls.values():
        rows.sort(key=lambda r: priority.get(r["method"], len(order)))

    pairs = []
    for (name, effort, version), runs in groups.items():
        simulation = len(runs) > 2
        pairs.append(
            dict(
                dataset=name,
                effort=effort,
                version=version,
                simulation=simulation,
                count=len(runs),
                audit=runs[0]["audit"],
                positives=mean(r["positives"] for r in runs),
                ap=mean(r["ap"] for r in runs),
                width=mean(r["fields"] for r in runs),
                seconds=median(r["seconds"] for r in runs),
                rss=median(r["peak_mib"] for r in runs),
                passed=sum(r["decision"] == "confirmed" for r in runs),
                historical=runs[0].get("historical", False),
                names=[] if simulation else runs[0]["names"],
            )
        )
    path = {}
    for name in ("miniboone", "phishing", "musk", "aps"):
        rows = [r for r in reduction["results"] if r["dataset"] == name]
        op = next(r for r in rows if r["method"] == "reduction_path")
        reference = next(
            r
            for r in (exposed if name == "aps" else rows)
            if r["dataset"] == name and r["method"] == "all"
        )
        interval = next(
            (
                r
                for r in reduction["intervals"]
                if r["dataset"] == name and r["method"] == "reduction_path"
            ),
            None,
        )
        path[name] = dict(
            reference=reference["ap"],
            interval=interval,
            **{
                k: op[k]
                for k in (
                    "path",
                    "decision",
                    "fields",
                    "original",
                    "ap",
                    "audit",
                    "n_fits",
                    "units",
                    "seconds",
                )
            },
        )
    # Never embed input rows or individual predictions in the page.
    assert len(pairs) == 102 and {r["version"] for r in pairs} == {baseline, candidate}
    return dict(
        pairs=pairs,
        controls=controls,
        paths=path,
        drift=read("drift")["summary"],
        guard=read("queue")["summary"],
        admission=read("confirmation")["summary"],
        serving=read("serving"),
        shadow=read("shadow")["results"],
        perf=read("performance")["summary"],
    )
