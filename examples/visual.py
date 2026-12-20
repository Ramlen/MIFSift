"""Generate the standalone report and sample Matplotlib exports on synthetic data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from mifsift import Config, recommend, visualize


def dataset(n=40_000, seed=716):
    rng = np.random.default_rng(seed)
    base = -5.0 + rng.normal(size=n)
    speed = rng.normal(size=n)
    age = rng.exponential(300, n)
    codes = rng.choice(6, n, p=[0.43, 0.22, 0.16, 0.08, 0.07, 0.04])
    channels = np.array(
        [
            "Мобильное приложение",
            "Сайт",
            "Терминал",
            "QR-код",
            "Перевод по ссылке",
            "Платёжная форма",
        ]
    )
    shifts = np.array([-0.65, -0.25, -0.45, 0.4, 1.3, 1.9])
    p = expit(base + 1.15 * speed + shifts[codes] + 1.6 * (age < 25) - 0.8)
    df = pd.DataFrame(
        dict(
            base_logit=base,
            channel=channels[codes],
            velocity=speed,
            age_days=age,
            vendor=rng.integers(0, 400, n),
            noise=rng.normal(size=n),
            base_copy=base,
            event=rng.binomial(1, p),
        )
    )
    df.loc[rng.random(n) < 0.07, "channel"] = None
    df.loc[rng.random(n) < 0.05, "velocity"] = np.nan
    return df


def demo(directory=None):
    df = dataset()
    result = recommend(
        df,
        "event",
        conditional=["base_logit"],
        baseline="base_logit",
        categorical=["vendor"],
        method=["mi", "chi2", "g_test", "hellinger", "raw_ap", "tree", "boost"],
        final_model="boost",
        final_metric="ap",
        device="cpu",
        config=Config(cat_encoding="auto", cat_order="time", iterations=20, depth=3, bins=10),
        cv=3,
        top_k=3,
        shortlist_size=6,
        p_value=True,
        n_bootstrap=199,
    )
    folder = Path(directory) if directory else Path(__file__).parent / "gallery"
    folder.mkdir(exist_ok=True, parents=True)
    view = visualize(result, df, "event", title="Какие признаки улучшают прогноз риска?")
    view.to_html(folder / "overview.html")
    view.save(folder / "channel.png", "profile", feature="channel")
    view.save(folder / "channel.svg", "profile", feature="channel")
    view.save(folder / "agreement.png", "agreement")
    view.save(folder / "curves.png", "curves", feature="velocity")
    view.save(folder / "audit.svg", "audit")
    print(result.ranking.to_string(index=False))
    print(result.audit.to_string(index=False))
    print(
        result.report.loc[
            result.report.encoder.notna(), ["method", "feature", "encoder", "encoder_by_fold"]
        ].to_string(index=False)
    )
    return view


if __name__ == "__main__":
    demo()
