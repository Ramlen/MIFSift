"""Learn features from a local CSV, or apply a frozen JSON plan to new CSV batches."""

import argparse
import json
from pathlib import Path

import pandas as pd

from . import FeaturePlan, OperatingPolicy, __version__, auto_select
from .asof import as_of_split
from .csv_check import checked_csv, column_types, parse_integers, read_options
from .file_output import publish_file


def _apply(args):
    plan = FeaturePlan.load(args.apply_plan)
    if any(type(c) is not str for c in plan.required_features_):
        raise ValueError("CSV replay requires named string columns")
    dtypes = {
        row.name: "string" if row.kind == "text" else "boolean"
        for row in plan.input_schema_.itertuples()
        if row.kind in ("text", "boolean")
    }
    dtypes.update(args.csv_types)
    count = 0
    with (
        publish_file(args.output) as tmp,
        checked_csv(args.csv, columns=args.csv_types) as stream,
        pd.read_csv(
            stream,
            chunksize=args.batch_size,
            usecols=plan.required_features_,
            **read_options(dtypes, args.na_token),
        ) as chunks,
    ):
        parsed = (parse_integers(part, args.csv_types) for part in chunks)
        for block in plan.transform_batches(parsed, batch_size=args.batch_size):
            block.to_csv(tmp, index=False, header=count == 0, na_rep=args.na_token or "")
            count += len(block)
    print(
        json.dumps(
            dict(
                version=__version__,
                rows=count,
                features=plan.get_feature_names_out().tolist(),
                output=str(args.output),
            ),
            ensure_ascii=False,
        )
    )


def main():
    parser = argparse.ArgumentParser(prog="python -m mifsift", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("csv", type=Path)
    parser.add_argument(
        "--csv-types",
        type=column_types,
        default={},
        help='CSV column types as JSON, e.g. {"city":"string","key":"UInt64"}',
    )
    parser.add_argument("--na-token", help="Single missing token instead of pandas default tokens")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--target", help="Target column for training")
    parser.add_argument("--positive-label", help="Binary event label, e.g. fraud, 0 or true")
    mode.add_argument(
        "--apply-plan", type=Path, help="Apply a portable JSON feature plan without labels"
    )
    parser.add_argument("--batch-size", type=int, default=32768, help="Rows per CSV replay block")
    parser.add_argument(
        "--export-plan", type=Path, help="Save a new .json file for supported plans"
    )
    parser.add_argument("--effort", choices=("light", "medium", "heavy"), help="Default: light")
    parser.add_argument("--family-tournament", choices=("auto", "report", "off"))
    parser.add_argument("--generation", choices=("auto", "always", "off"))
    parser.add_argument("--review", choices=("auto", "report", "off"))
    parser.add_argument("--search-mode", choices=("adaptive", "full"))
    parser.add_argument("--pair-search", choices=("auto", "ordered", "guided"))
    parser.add_argument(
        "--on-unconfirmed",
        choices=("warn", "raise"),
        help="Use raise to stop before exporting an unconfirmed proposal",
    )
    parser.add_argument("--time", help="Sorted decision timestamps for an explicit temporal split")
    parser.add_argument("--labels-at", help="Column with outcome publication times")
    parser.add_argument("--policy", help='OperatingPolicy JSON object, e.g. {"max_fpr": 0.01}')
    parser.add_argument("--output", type=Path, required=True, help="New HTML report or replay CSV")
    args = parser.parse_args()
    if args.apply_plan is not None:
        if any(
            v is not None
            for v in (
                args.export_plan,
                args.policy,
                args.time,
                args.labels_at,
                args.positive_label,
                args.effort,
                args.family_tournament,
                args.generation,
                args.review,
                args.search_mode,
                args.pair_search,
                args.on_unconfirmed,
            )
        ):
            parser.error("--apply-plan does not accept fit options")
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        if args.output.exists() or args.output.suffix.lower() != ".csv":
            parser.error("Choose an unused .csv path")
        try:
            return _apply(args)
        except (ValueError, TypeError, OSError, OverflowError) as exc:
            parser.error(f"Cannot apply feature plan: {exc}")
    if args.export_plan and (
        args.export_plan.exists() or args.export_plan.suffix.lower() != ".json"
    ):
        parser.error("Choose an unused .json path")
    if args.labels_at and not args.time:
        parser.error("--labels-at requires --time")
    positive = None
    if args.positive_label is not None:
        try:
            positive = json.loads(args.positive_label)
        except ValueError:
            positive = args.positive_label
        if positive is None or not pd.api.types.is_scalar(positive) or pd.isna(positive):
            parser.error("--positive-label must be a non-null label")
    policy = None
    if args.policy is not None:
        try:
            policy = OperatingPolicy(**json.loads(args.policy))
        except (ValueError, TypeError) as error:
            parser.error(f"Invalid --policy: {error}")
    if args.output.exists() or args.output.suffix.lower() not in (".htm", ".html"):
        parser.error("Choose an unused .html path")
    try:
        with checked_csv(args.csv, columns=args.csv_types) as stream:
            data = pd.read_csv(stream, **read_options(args.csv_types, args.na_token))
            parse_integers(data, args.csv_types)
        plan = None
        if args.time:
            plan = as_of_split(data, args.time, label_available_at=args.labels_at)
        selector = auto_select(
            data,
            args.target,
            effort=args.effort or "light",
            split=plan,
            positive_label=positive,
            family_tournament=args.family_tournament or "auto",
            policy=policy,
            generation=args.generation or "auto",
            review=args.review or "auto",
            pair_search=args.pair_search or "auto",
            search_mode=args.search_mode or "adaptive",
            on_unconfirmed=args.on_unconfirmed or "warn",
        )
    except (ValueError, TypeError, OSError, OverflowError) as exc:
        parser.error(f"Cannot fit features: {exc}")
    report = selector.to_html()
    try:
        with publish_file(args.output) as file:
            file.write(report)
            if args.export_plan:
                try:
                    selector.export_plan(args.export_plan)
                except (ValueError, OSError) as exc:
                    parser.error(f"Cannot export plan: {exc}")
    except OSError as exc:
        parser.error(f"Cannot publish report: {exc}")
    print(
        json.dumps(
            dict(
                version=__version__,
                features=selector.selected_features_,
                decision=selector.audit_.decision.item(),
                positive_label=selector.positive_label_.item()
                if hasattr(selector.positive_label_, "item")
                else selector.positive_label_,
                conclusion=selector.conclusion_,
                report=str(args.output),
                **({"plan": str(args.export_plan)} if args.export_plan else {}),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
