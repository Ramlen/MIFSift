"""Learn features from a local CSV, or apply a frozen JSON plan to new CSV batches."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from . import FeaturePlan, OperatingPolicy, __version__, auto_select
from .asof import as_of_split


def _validate_header(path):
    # Read the first row as data, before pandas can rename duplicate headers.
    # Use the same CSV and compression inference as on the actual input.
    names = pd.read_csv(path, header=None, nrows=1, na_filter=False, dtype=str).iloc[0].tolist()
    if not names or len(set(names)) != len(names) or not all(names):
        raise ValueError("Expected unique, nonempty CSV column names")


def _apply(args):
    plan = FeaturePlan.load(args.apply_plan)
    if any(type(c) is not str for c in plan.required_features_):
        raise ValueError("CSV replay requires named string columns")
    _validate_header(args.csv)
    dtypes = {
        row.name: "string" if row.kind == "text" else "boolean"
        for row in plan.input_schema_.itertuples()
        if row.kind in ("text", "boolean")
    }
    count = 0
    # Publish only a complete file. Linking within the directory also rejects
    # a competing writer that created the destination after argument parsing.
    tmp = NamedTemporaryFile(
        "w", dir=args.output.parent, encoding="utf-8", newline="", delete=False
    )
    try:
        with (
            tmp,
            pd.read_csv(
                args.csv,
                chunksize=args.batch_size,
                usecols=plan.required_features_,
                dtype=dtypes,
            ) as chunks,
        ):
            for block in plan.transform_batches(chunks, batch_size=args.batch_size):
                block.to_csv(tmp, index=False, header=count == 0)
                count += len(block)
        os.link(tmp.name, args.output)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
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
        except (ValueError, TypeError, OSError) as exc:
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
        _validate_header(args.csv)
        data = pd.read_csv(args.csv)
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
    except (ValueError, TypeError, OSError) as exc:
        parser.error(f"Cannot fit features: {exc}")
    report = selector.to_html()
    if args.export_plan:
        try:
            selector.export_plan(args.export_plan)
        except (ValueError, OSError) as exc:
            parser.error(f"Cannot export plan: {exc}")
    with args.output.open("x", encoding="utf-8") as file:
        file.write(report)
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
