"""Bounded formula planning, independent of the target and feature names."""

from __future__ import annotations

from itertools import combinations, islice, permutations, product, zip_longest

import numpy as np
import pandas as pd

from .geometry import geometry_specs

# Templates are for display only. Never evaluate column names or formulas as code.
_UNARY = {
    "square": (np.square, "{a}²", "Квадрат значения"),
    "log": (
        lambda x: np.sign(x) * np.log1p(np.abs(x)),
        "sign({a}) × ln(1 + |{a}|)",
        "Знаковый логарифм",
    ),
    "abs": (np.abs, "|{a}|", "Модуль значения"),
    "sqrt": (lambda x: np.sign(x) * np.sqrt(np.abs(x)), "sign({a}) × √|{a}|", "Знаковый корень"),
    "inverse": (lambda x: _divide(np.ones_like(x), x), "1 / {a}", "Обратная величина"),
}
_BINARY = {
    "product": (np.multiply, "{a} × {b}", "Произведение двух признаков"),
    "difference": (np.subtract, "{a} − {b}", "Разность первого и второго признака"),
    "sum": (np.add, "{a} + {b}", "Сумма признаков"),
    "ratio": (lambda x, y: _divide(x, y), "{a} / {b}", "Отношение первого признака ко второму"),
    "absdiff": (lambda x, y: np.abs(x - y), "|{a} − {b}|", "Расстояние между значениями"),
    "minimum": (np.minimum, "min({a}, {b})", "Меньшее из двух значений"),
    "maximum": (np.maximum, "max({a}, {b})", "Большее из двух значений"),
    "contrast": (
        lambda x, y: _divide(x - y, np.abs(x) + np.abs(y)),
        "({a} − {b}) / (|{a}| + |{b}|)",
        "Относительная разность с учётом масштаба",
    ),
    "hypot": (np.hypot, "√({a}² + {b}²)", "Евклидово расстояние до начала координат"),
}
_LIGHT = ("product", "difference", "square", "log", "missing", "indicator")
_MEDIUM = _LIGHT + ("ratio", "sum", "abs", "sqrt", "gate", "absdiff")
_HEAVY = _MEDIUM + ("inverse", "minimum", "maximum", "contrast", "hypot")
LEVELS = {
    "light": (_LIGHT, 48, 3, 4096),
    "medium": (_MEDIUM, 160, 6, 8192),
    "heavy": (_HEAVY, 512, 12, 16384),
}


def _divide(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan), where=b != 0)


def number(s):
    if s.dtype.kind == "O":
        s = pd.to_numeric(s, errors="coerce")
    values = s.to_numpy(dtype=np.float64, na_value=np.nan)
    return np.where(np.isfinite(values), values, np.nan)


def _formula(op, columns, level=None):
    a, *rest = map(repr, columns)
    if op in _UNARY:
        _, text, desc = _UNARY[op]
        formula = text.format(a=a)
    elif op in _BINARY:
        _, text, desc = _BINARY[op]
        formula = text.format(a=a, b=rest[0])
    elif op == "missing":
        formula, desc = f"is_missing({a})", "Индикатор пропуска"
    else:
        formula, desc = f"1[{a} = {level!r}]", "Индикатор категории"
        if op == "gate":
            formula += f" × {rest[0]}"
            desc = "Значение в указанной категории, иначе ноль"
    if op in ("ratio", "inverse", "contrast"):
        desc += ". Нулевой знаменатель даёт пропуск"
    return dict(op=op, sources=columns, formula=formula, description=desc, level=level)


def _recipes(op, names, numeric, levels):
    if op in _BINARY:
        pairs = permutations if op == "ratio" else combinations
        for pair in pairs(numeric, 2):
            yield _formula(op, pair)
    elif op == "indicator":
        for col, val in levels:
            yield _formula(op, (col,), val)
    elif op == "gate":
        for (col, val), b in product(levels, numeric):
            yield _formula(op, (col, b), val)
    else:
        for col in names if op == "missing" else numeric:
            yield _formula(op, (col,))


def plan(frame, names, cats, classes, effort, feature_set, operations, budget):
    defaults, limit, levels_cap, _ = LEVELS[effort]
    allow_geo = effort != "light" and feature_set == "all" and len(classes) > 1
    if operations is None:
        ops = list(defaults)
        if allow_geo:
            ops.append("geometry")
    else:
        ops = [operations] if isinstance(operations, str) else list(operations)
        if (
            not ops
            or any(op not in (*_HEAVY, "geometry") for op in ops)
            or len(set(ops)) != len(ops)
        ):
            raise ValueError(f"Choose unique operations from {_HEAVY} or geometry")
        if "geometry" in ops and not allow_geo:
            raise ValueError("geometry needs labels, feature_set='all' and medium or heavy effort")
    limit = limit if budget is None else budget
    numeric = [c for c in names if c not in cats]
    levels = []
    if "indicator" in ops or "gate" in ops:
        for c in names:
            if c in cats:
                col = frame[c]
                if len(col) > 65536:
                    col = col.iloc[np.linspace(0, len(col) - 1, 65536, dtype=np.intp)]
                if isinstance(col.dtype, pd.CategoricalDtype):
                    col = col.astype(object)
                counts = col.value_counts()
                levels.extend(
                    (c, k) for k in counts[counts > 0].nlargest(levels_cap).index.tolist()
                )
    geo = []
    if "geometry" in ops and numeric:
        geo = [
            dict(spec, sources=tuple(numeric)) for spec in geometry_specs(numeric, classes, effort)
        ]
        if len(geo) > limit:
            raise ValueError(
                "budget must fit all class geometry columns. Increase budget or reduce classes"
            )
    streams = [_recipes(op, names, numeric, levels) for op in ops if op != "geometry"]
    interleaved = (s for batch in zip_longest(*streams) for s in batch if s is not None)
    formulas = list(islice(interleaved, limit - len(geo) + 1))
    truncated = len(formulas) > limit - len(geo)
    result = formulas[: limit - len(geo)] + geo
    used = set(frame.columns)
    for i, rec in enumerate(result):
        suffix = f"__c{rec['label_index']}__k{rec['k']}" if "label_index" in rec else ""
        name = f"gen__{rec['op']}__{i:04d}" + suffix
        while name in used:
            name += "_"
        used.add(name)
        rec["feature"] = name
    return result, truncated


def formula_values(frame, spec):
    op = spec["op"]
    c, *rest = spec["sources"]
    if op == "missing":
        return frame[c].isna().to_numpy(dtype=float)
    if op in ("indicator", "gate"):
        mask = frame[c].eq(spec["level"]).fillna(False).to_numpy(dtype=bool)
        if op == "indicator":
            return mask.astype(float)
        return np.where(mask, number(frame[rest[0]]), 0.0)
    a = number(frame[c])
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if op in _UNARY:
            result = _UNARY[op][0](a)
        else:
            result = _BINARY[op][0](a, number(frame[rest[0]]))
    return np.where(np.isfinite(result), result, np.nan)
