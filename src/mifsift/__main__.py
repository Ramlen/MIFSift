"""Run automatic selection on a local CSV and write an offline report."""

import argparse
import json
from pathlib import Path

import pandas as pd

from . import OperatingPolicy, __version__, auto_select
from .asof import as_of_split


def main():
    parser = argparse.ArgumentParser(prog="python -m mifsift", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--effort", choices=("light", "medium", "heavy"), default="light")
    parser.add_argument("--family-tournament", choices=("auto", "report", "off"), default="auto")
    parser.add_argument("--time", help="Sorted decision timestamps for an explicit temporal split")
    parser.add_argument("--labels-at", help="Column with outcome publication times")
    parser.add_argument("--policy", help='OperatingPolicy JSON object, e.g. {"max_fpr": 0.01}')
    parser.add_argument("--output", type=Path, required=True, help="New HTML file")
    args = parser.parse_args()
    if args.labels_at and not args.time:
        parser.error("--labels-at requires --time")
    policy = None
    if args.policy is not None:
        try:
            policy = OperatingPolicy(**json.loads(args.policy))
        except (ValueError, TypeError) as error:
            parser.error(f"Invalid --policy: {error}")
    if args.output.exists() or args.output.suffix.lower() not in (".htm", ".html"):
        parser.error("Choose an unused .html path")
    data = pd.read_csv(args.csv)
    plan = None
    if args.time:
        plan = as_of_split(data, args.time, label_available_at=args.labels_at)
    selector = auto_select(
        data,
        args.target,
        effort=args.effort,
        split=plan,
        family_tournament=args.family_tournament,
        policy=policy,
    )
    with args.output.open("x", encoding="utf-8") as file:
        file.write(selector.to_html())
    print(
        json.dumps(
            dict(
                version=__version__,
                features=selector.selected_features_,
                conclusion=selector.conclusion_,
                report=str(args.output),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
