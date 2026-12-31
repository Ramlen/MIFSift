"""Portable data-only replay. No imports, expressions or executable code in a plan."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .auto_schema import clean_values
from .file_output import publish_file
from .input_checks import kind
from .memory_guard import guard
from .rule_atoms import Predicate
from .tabular_recipes import _BINARY, _UNARY, _formula, formula_values

_FORMAT = "mifsift-features/1"
_LIMIT = 8 * 1024**2
_KINDS = ("number", "text", "boolean", "datetime", "empty")
_ARITY = {
    **dict.fromkeys(_UNARY, 1),
    **dict.fromkeys(_BINARY, 2),
    "raw": 1,
    "missing": 1,
    "indicator": 1,
    "gate": 2,
    "same": 2,
    "xor": 2,
    "both": 2,
}


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate JSON keys")
    return result


def _scalar(v):
    if isinstance(v, np.generic):
        v = v.item()
    if type(v) in (str, bool, int) or (type(v) is float and math.isfinite(v)):
        return v
    raise ValueError("FeaturePlan requires finite JSON scalars")


def _number(v):
    if type(v) not in (int, float) or not math.isfinite(float(v)):
        raise ValueError("Expected a finite threshold")
    return v


def _name(v):
    v = _scalar(v)
    if type(v) not in (str, int) or v == "":
        raise ValueError("Use nonempty text or integer column names")
    return v


def _schema(row, *keys):
    if not isinstance(row, dict) or set(row) != set(keys):
        raise ValueError(f"Expected plan fields {keys}")


def _array(data, limit=4096):
    if not isinstance(data, list) or not 1 <= len(data) <= limit:
        raise ValueError(f"Expected a list of 1..{limit} items")
    return data


def _atom(src, arg):
    if not isinstance(arg, list) or len(arg) != 3 or type(arg[2]) is not bool:
        raise ValueError("Invalid predicate")
    op, value, numeric = arg
    if op == "is_null" and value is None:
        return Predicate(src, op, None, numeric)
    if numeric and op in ("<=", ">"):
        return Predicate(src, op, _number(value), True)
    if not numeric and op == "=":
        return Predicate(src, op, _scalar(value))
    raise ValueError("Unsupported predicate")


def _switch(arg):
    if isinstance(arg, list) and len(arg) == 2:
        if arg[0] in ("gt", "le"):
            return arg[0], _number(arg[1])
        if arg[0] == "eq":
            return "eq", _scalar(arg[1])
    raise ValueError("Invalid frozen comparison")


@dataclass(frozen=True)
class _Node:
    name: str | int
    op: str
    sources: tuple
    level: object

    def spec(self):
        value = self.level
        if self.op == "rule":
            value = [(a.op, a.value, a.numeric) for a in self.level]
        return dict(name=self.name, op=self.op, sources=self.sources, level=value)

    def formula(self):
        if self.op == "raw":
            return repr(self.name)
        if self.op == "rule":
            return " AND ".join(a.format() for a in self.level)
        return _formula(self.op, self.sources, self.level)["formula"]


def _node(row):
    _schema(row, "name", "op", "sources", "level")
    name = _name(row["name"])
    op = row["op"]
    src = tuple(_name(v) for v in _array(row["sources"], 256))
    value = row["level"]
    if op == "rule":
        if len(_array(value, 256)) != len(src):
            raise ValueError("Rule sources and predicates disagree")
        value = tuple(_atom(c, arg) for c, arg in zip(src, value))
    elif not isinstance(op, str) or _ARITY.get(op) != len(src):
        raise ValueError("Unsupported operation or invalid number of sources")
    elif op in ("both", "xor"):
        if len(_array(value, 2)) != 2:
            raise ValueError("Expected two switches")
        value = tuple(_switch(arg) for arg in value)
    elif op in ("indicator", "gate"):
        value = _scalar(value)
    elif value is not None or (op == "raw" and name != src[0]):
        raise ValueError("Unexpected parameter or name")
    return _Node(name, op, src, value)


def _decode(text):
    if not isinstance(text, str) or len(text) > _LIMIT or len(text.encode("utf-8")) > _LIMIT:
        raise ValueError("Expected UTF-8 plan up to 8 MiB")
    obj = json.loads(text, object_pairs_hook=_unique)
    _schema(obj, "format", "producer", "inputs", "outputs")
    if obj["format"] != _FORMAT or not isinstance(obj["producer"], str):
        raise ValueError(f"Expected a {_FORMAT} plan")
    fields = {}
    coerce = []
    for row in _array(obj["inputs"], 8192):
        _schema(row, "name", "kind", "coerce")
        c = _name(row["name"])
        if c in fields or row["kind"] not in _KINDS or type(row["coerce"]) is not bool:
            raise ValueError("Unsupported or duplicate input")
        fields[c] = row["kind"]
        if row["coerce"]:
            coerce.append(c)
    nodes = tuple(_node(r) for r in _array(obj["outputs"]))
    if len({n.name for n in nodes}) != len(nodes):
        raise ValueError("Duplicate output names")
    if {v for n in nodes for v in n.sources} != set(fields):
        raise ValueError("Plan inputs differ from dependencies")
    for n in nodes:
        if n.op != "raw" and n.name in fields:
            raise ValueError("A formula cannot shadow an input")
        if n.op in _UNARY or n.op in _BINARY:
            nums = n.sources
        elif n.op == "gate":
            nums = n.sources[1:]
        elif n.op in ("both", "xor"):
            nums = [c for c, (op, _) in zip(n.sources, n.level) if op in ("gt", "le")]
        else:
            nums = ()
        if any(fields[c] not in ("number", "empty") and c not in coerce for c in nums):
            raise ValueError("Numeric operand requires a numeric input")
    return obj["producer"], tuple(fields.items()), tuple(coerce), nodes


def _encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2, default=_scalar) + "\n"


@dataclass(frozen=True, init=False, repr=False)
class FeaturePlan:
    """Immutable replay of a validated JSON plan. Use export_plan on a fitted transformer."""

    _producer: str
    _inputs: tuple
    _coerce: tuple
    _nodes: tuple

    def __init__(self, json_text):
        try:
            values = _decode(json_text)
        except (OverflowError, RecursionError, TypeError) as err:
            raise ValueError("Invalid or oversized feature plan") from err
        for key, value in zip(("_producer", "_inputs", "_coerce", "_nodes"), values):
            object.__setattr__(self, key, value)

    def __repr__(self):
        return f"FeaturePlan(inputs={len(self._inputs)}, outputs={len(self._nodes)})"

    @classmethod
    def load(cls, path):
        """Read a local UTF-8 JSON file, validating names, literals, operations and dependencies."""
        with Path(path).open("rb") as stream:
            return cls(stream.read(_LIMIT + 1).decode("utf-8"))

    @property
    def required_features_(self):
        return [c for c, _ in self._inputs]

    @property
    def input_schema_(self):
        return pd.DataFrame(
            [dict(name=c, kind=k, coerce=c in self._coerce) for c, k in self._inputs]
        )

    @property
    def report_(self):
        return pd.DataFrame(
            [
                dict(feature=n.name, operation=n.op, sources=n.sources, formula=n.formula())
                for n in self._nodes
            ]
        )

    def get_feature_names_out(self):
        """Return ordered output columns, including originals if selected."""
        return np.array([n.name for n in self._nodes], dtype=object)

    def to_json(self, path=None):
        """Return the validated plan and optionally create a new local file."""
        text = _encode(
            dict(
                format=_FORMAT,
                producer=self._producer,
                inputs=[dict(name=c, kind=k, coerce=c in self._coerce) for c, k in self._inputs],
                outputs=[n.spec() for n in self._nodes],
            )
        )
        if len(text.encode("utf-8")) > _LIMIT:
            raise ValueError("Plan exceeds 8 MiB")
        if path is not None:
            with publish_file(path) as stream:
                stream.write(text)
        return text

    def transform(self, X):
        """Evaluate the plan on a named DataFrame. Extra columns and row indices are harmless."""
        if not isinstance(X, pd.DataFrame) or not X.columns.is_unique:
            raise ValueError("FeaturePlan requires a DataFrame with unique column names")
        missing = [c for c, _ in self._inputs if c not in X]
        if missing:
            raise ValueError(f"Missing plan inputs: {missing[:10]}")
        guard(
            "FeaturePlan output (use transform_batches)",
            len(X) * (24 * len(self._nodes) + 16 * len(self._coerce) + 128),
        )
        for c, expected in self._inputs:
            actual = kind(X[c])
            if actual not in (expected, "empty") and expected != "empty":
                raise ValueError(
                    f"Incompatible type for {c!r}: expected {expected}, observed {actual}"
                )
        inputs = clean_values(X, self._coerce) if self._coerce else X
        data = {}
        cache = {}
        for node in self._nodes:
            if node.op == "raw":
                data[node.name] = X[node.name]
            elif node.op == "rule":
                mask = np.ones(len(X), dtype=bool)
                for atom in node.level:
                    mask &= atom.apply(inputs)
                data[node.name] = mask.view(np.uint8)
            else:
                data[node.name] = formula_values(inputs, node.spec(), cache)
        return pd.DataFrame(data, index=X.index, copy=False)

    def transform_batches(self, X, *, batch_size=32768):
        """Transform a DataFrame or iterator of DataFrames in bounded output batches."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        for frame in [X] if isinstance(X, pd.DataFrame) else X:
            if not isinstance(frame, pd.DataFrame):
                raise ValueError("Expected DataFrame batches")
            if not len(frame):
                yield self.transform(frame)
            for start in range(0, len(frame), batch_size):
                yield self.transform(frame.iloc[start : start + batch_size])


def _outputs(op, prefix=""):
    from .rules import RuleSelector
    from .tabular import FeatureGenerator

    if isinstance(op, FeatureGenerator):
        if op._references_ is not None:
            raise ValueError(
                "Historical geometry requires fitted transform, cannot export FeaturePlan"
            )
        for s in op._recipes_:
            yield _Node(prefix + s["feature"], s["op"], tuple(s["sources"]), s.get("level"))
    elif isinstance(op, RuleSelector):
        for name, rule in op.rules_.items():
            yield _Node(prefix + name, "rule", tuple(a.column for a in rule), tuple(rule))
    else:
        raise ValueError(
            f"{type(op).__name__} requires fitted transform, cannot export FeaturePlan"
        )


def export_plan(op, path):
    from . import __version__
    from .reduction import ReductionSelector
    from .selector import MIFSiftSelector

    if getattr(op, "builders_", None):
        raise ValueError("Explicit builders require fitted transform, cannot export FeaturePlan")
    if not hasattr(op, "_input_profile_"):
        raise ValueError("Refit to capture input types before exporting")
    raw = getattr(op, "_raw_", getattr(op, "_original_", ()))
    mask = isinstance(op, (MIFSiftSelector, ReductionSelector))
    if mask:
        raw = op.required_features_
    nodes = {c: _Node(c, "raw", (c,), None) for c in raw}
    coerce = ()
    if hasattr(op, "_generators_"):
        for g in op._generators_:
            nodes.update((n.name, n) for n in _outputs(g.operator, g.family + "__"))
        if op._generators_:
            coerce = op.schema_["values"]
    elif not mask:
        nodes.update((n.name, n) for n in _outputs(op))
    names = raw if mask else list(op.get_feature_names_out())
    if not names or set(names) != set(nodes):
        raise ValueError("No outputs or incomplete plan. Use fitted transform.")
    plan = FeaturePlan(
        _encode(
            dict(
                format=_FORMAT,
                producer=__version__,
                inputs=[
                    dict(name=_name(f.name), kind=f.kind, coerce=f.name in coerce)
                    for f in op._input_profile_
                ],
                outputs=[nodes[c].spec() for c in names],
            )
        )
    )
    if path is not None:
        plan.to_json(path)
    return plan
