"""Дополнительные интеграционные проверки. Нужна установка .[all]."""

import os
import tempfile
from contextlib import redirect_stdout
from io import StringIO

from catalog import DATA
from pages import build_pages
from reports import REASONS, TABLES

import mifsift as ms


def validate(table, name):
    known = {key for _, group in TABLES[name] for keys in group for key in keys.split()}
    unknown = set(table.columns) - known
    if unknown:
        raise ValueError(f"{name}: {sorted(unknown)}")
    if name == "report":
        missing = set(table.reason.dropna()) - {s for keys in REASONS for s in keys.split()}
        if missing:
            raise ValueError(f"Unknown reasons: {sorted(missing)}")


def scenarios(df):
    cfg = ms.Config(
        iterations=3, neural_steps=4, gate_steps=4, neural_batch_size=64, mrmr_trace=True
    )
    table = ms.select(
        df,
        "fraud",
        conditional=["amount"],
        method=list(ms.METHODS),
        device="cpu",
        cv=2,
        p_value=True,
        n_bootstrap=4,
        config=cfg,
    )
    validate(table, "report")
    if set(table.method) != set(ms.METHODS):
        raise ValueError("Missing method")
    for mode in ("search", "tournament", "conditional_tournament", "quick"):
        if mode == "quick":
            result = ms.quick_select(
                df, "fraud", device="cpu", return_report=True, p_value=True, n_bootstrap=4
            )
        else:
            result = ms.recommend(
                df,
                "fraud",
                method=["mi", "anova", "extra_trees"],
                strategy=mode,
                conditional=["amount"] if mode == "conditional_tournament" else [],
                device="cpu",
                cv=2,
                config=cfg,
                elimination=mode != "search",
                final_model="boost",
            )
        for key in ("report", "ranking", "overview", "search", "audit"):
            validate(getattr(result, key), key)
    print(f"Checked {len(ms.METHODS)} selectors and 4 recommendation scenarios.")


def main():
    pages = build_pages()
    source = os.getcwd()
    with tempfile.TemporaryDirectory() as work:
        os.chdir(work)
        try:
            from matplotlib import pyplot as plt

            failed = {}
            for page in pages:
                ns = {}
                try:
                    with redirect_stdout(StringIO()):
                        exec(DATA, ns)
                        exec(page.example, ns)
                except Exception as exc:
                    failed[page.key] = repr(exc)
                    print(page.key, repr(exc), flush=True)
                finally:
                    plt.close("all")
            if failed:
                raise RuntimeError(failed)
            print(f"Executed {len(pages)} examples.")
            scenarios(ns["df"])
        finally:
            os.chdir(source)


if __name__ == "__main__":
    main()
