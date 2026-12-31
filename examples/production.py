"""Calibrate a separate model after feature selection and replay a capped review queue."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import mifsift as ms


def main():
    # Chronological synthetic data. Labels mature immediately in this example.
    rng = np.random.default_rng(815)
    n = 20_000
    velocity = rng.normal(size=n)
    velocity[16_000:] += 0.30
    event = velocity + rng.normal(0, 0.22, size=n) > 1.65
    frame = pd.DataFrame(
        {
            "velocity": velocity,
            "balance": rng.normal(size=n),
            "loss": rng.uniform(10, 100, size=n),
            "label": np.where(event, "fraud", "ok"),
        }
    )
    fit, calibration, future = frame.iloc[:12_000], frame.iloc[12_000:16_000], frame.iloc[16_000:]
    prices = dict(fp_cost=3.0, review_cost=0.5)
    policy = ms.OperatingPolicy(
        max_fpr=0.05,
        min_recall=0.5,
        objective="cost",
        fn_cost="loss",
        feature_costs={"velocity": 0.01, "balance": 0.05},
        max_feature_cost=0.05,
        max_alert_rate=0.10,
        validation_periods=2,
        **prices,
    )
    fs = ms.auto_select(
        fit,
        "label",
        effort="light",
        generation="off",
        positive_label="fraud",
        policy=policy,
        on_unconfirmed="raise",
    )
    print("Selected", fs.selected_features_, "price per score", fs.feature_cost_)
    print(fs.operating_audit_[["fpr", "recall", "monetary_recall", "feasible"]])

    # The checked plan contains the feature transformation only.
    plan = ms.FeaturePlan(fs.export_plan().to_json())

    def features(block):
        inputs = block[plan.required_features_]
        fs.validate_input(inputs, strict=True, max_psi=0.25)
        return plan.transform(inputs)

    def labels(block):
        return block["label"].eq("fraud").astype(int)

    model = HistGradientBoostingClassifier(max_depth=3, random_state=8)
    model.fit(features(fit), labels(fit))
    price = dict(feature_cost=fs.feature_cost_, **prices)
    choice = ms.optimize_cutoff(
        labels(calibration),
        model.predict_proba(features(calibration))[:, 1],
        fn_cost=calibration["loss"],
        max_fpr=0.03,
        min_recall=0.5,
        max_alert_rate=0.06,
        objective="cost",
        **price,
    ).iloc[0]
    if not choice.feasible:
        raise RuntimeError(f"Calibration failed ({choice.status})")

    # The whole queue is available before adjudication. Future labels are still unknown.
    score = pd.Series(model.predict_proba(features(future))[:, 1], index=future.index)
    mask = ms.allocate_alerts(
        score, threshold=choice.threshold, max_alert_rate=0.06, return_mask=True
    )

    # After maturity compare the frozen cutoff with the decisions actually taken.
    cost = dict(fn_cost=future["loss"], **price)
    y = labels(future)
    reports = {
        "threshold": ms.decision_cost(y, score, choice.threshold, **cost),
        "queue": ms.decision_cost(y, mask.astype(float), 0.5, **cost),
    }
    result = pd.concat(reports).droplevel(1)
    print(result[["alerts", "fpr", "recall", "monetary_recall", "total_cost"]])
    assert result.loc["queue", "alerts"] <= int(0.06 * len(future))


if __name__ == "__main__":
    main()
