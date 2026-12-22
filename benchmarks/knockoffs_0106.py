"""Known-law controls. Execute from the repository root with mifsift installed."""

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from mifsift import gaussian_knockoffs


def run(rho, active, repeats=120):
    p, n = 64, 3000
    corr = rho ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    root = np.linalg.cholesky(corr)
    support = set(range(0, active * 3, 3))
    records = []
    for seed in range(repeats):
        rng = np.random.default_rng([3106, seed])
        x = rng.normal(size=(n, p)) @ root.T
        logit = np.full(n, -2.5)
        if active:
            logit += 0.55 * x[:, sorted(support)].sum(axis=1)
        y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
        out = gaussian_knockoffs(
            x, y, mean=np.zeros(p), covariance=corr, fdr=0.1, random_state=seed
        )
        names = {int(s[1:]) for s in out.feature[out.selected]}
        records.append([len(names), len(names - support)])
    results = np.array(records)
    selected, noise = results.T
    fdp = noise / np.maximum(selected, 1)
    return dict(
        n=n,
        p=p,
        rho=rho,
        active=active,
        records=records,
        mean_fdp=fdp.mean(),
        se_fdp=fdp.std(ddof=1) / np.sqrt(repeats),
        recall=(selected - noise).mean() / active if active else None,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        cases = [run(rho, k) for k in (0, 18) for rho in (0.0, 0.45)]
    Path(__file__).with_suffix(".json").write_text(json.dumps(cases, indent=2) + "\n")
    for case in cases:
        print({k: v for k, v in case.items() if k != "records"})
