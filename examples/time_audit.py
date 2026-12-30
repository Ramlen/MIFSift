"""Train an as-of pipeline and evaluate on an untouched future period without downloads."""

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

import mifsift as ms


def sample(n=4800):
    rng = np.random.default_rng(42)
    at = pd.date_range("2025", periods=n, freq="min", tz="UTC")
    x, z = rng.normal(size=(2, n, 4))
    x /= np.linalg.norm(x, axis=1)[:, None]
    z /= np.linalg.norm(z, axis=1)[:, None]
    cosine = (x * z).sum(1)
    amount = rng.lognormal(3, 1, n)
    risk = -4 + 3 * cosine + 0.7 * (np.log(amount) - 3)
    return pd.DataFrame(
        dict(
            person=np.arange(n) % 47,
            at=at,
            seen=at + pd.to_timedelta(rng.integers(10, size=n), unit="min"),
            known=at + pd.Timedelta("20min"),
            published=at + pd.Timedelta("30min"),
            amount=amount,
            sender=list(x),
            recipient=list(z),
            fraud=rng.binomial(1, 1 / (1 + np.exp(-risk))),
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="Optional offline HTML report")
    args = parser.parse_args()
    data = sample()
    positions = ms.as_of_split(data, "at", label_available_at="known")
    print(positions.report.to_string(index=False))
    train, tune, audit = positions
    spec = ms.VectorSpec(4, "accounts", "v1")
    ops = [
        ms.TemporalFeatures("person", "at", available_at="seen", windows=(3,)),
        ms.EmbeddingFeatures({"sender": spec, "recipient": spec}, pairs=[("sender", "recipient")]),
    ]
    selector = ms.AutoSelector(
        effort="light",
        schema={"features": ["amount"], "time": "at", "label_available_at": "known"},
        builders=ops,
        generation="off",
    )
    # Keep every past event but hide labels that are not mature at the outer cutoff.
    history = data.iloc[: tune[0]].copy()
    history.loc[history.known >= data["at"].iloc[tune[0]], "known"] = pd.NaT
    X = selector.fit_transform(history, "fraud")
    future = selector.transform(data.iloc[tune[0] :].drop(columns="fraud"))
    print(selector.selected_features_)
    print(ms.transform_cost({"selected_bundle": selector}, data.iloc[tune[:100]], repeats=3))
    # Fit once and freeze the model before calibrating on separate negatives.
    y = data.fraud
    model = HistGradientBoostingClassifier(random_state=7).fit(X.loc[train], y.iloc[train])
    proba = pd.Series(model.predict_proba(future)[:, 1], index=future.index)
    negatives = tune[y.iloc[tune].to_numpy() == 0]
    cutoff = ms.calibrate_cutoff(
        proba.loc[negatives],
        0.01,
        available_at=data.known.iloc[negatives],
        cutoff=data["at"].iloc[audit[0]],
    )
    print("Future AP", average_precision_score(y.iloc[audit], proba.loc[audit]))
    print(ms.audit_cutoff(y.iloc[audit], proba.loc[audit], cutoff).to_string(index=False))
    op = ms.HistoricalNeighbors(
        "sender",
        "at",
        entity="person",
        scope="both",
        vector_spec=spec,
        index_at="published",
        label_available_at="known",
        max_refs=512,
    )
    # This independent demonstration uses the outer training bank only.
    bank, queries = op.split_transform(data, y, positions, stage="tune")
    print("Bank training rows", len(bank), "future queries", len(queries))
    print(queries.filter(regex="rank_tail").head())
    if args.output:
        selector.to_html(args.output)


if __name__ == "__main__":
    main()
