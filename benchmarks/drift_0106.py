"""Time-ordered drift controls for noise_0106.py.

All columns are independent standard normals. Feature names and the position
of a relevant column in the input are independent of its role. Earlier signals
and future signals are recorded separately so that obsolete inputs are not
confused with variables that never entered the data-generating process.
"""

import numpy as np
import pandas as pd
from noise_0105 import TEST, TRAIN

SEEDS = {
    "previous": (7103, 7807, 8147, 9043, 9829, 9901),
    "new": (10139, 11057, 12703, 13421, 14327, 15901),
}
CASES = ("weak", "emerging", "vanishing", "reversal", "switch", "gradual", "late", "future_only")


def sample(case, seed):
    n = TRAIN + TEST
    rng = np.random.default_rng([seed, 7001 + CASES.index(case)])
    z = rng.normal(size=(8, n))
    x = pd.DataFrame({f"x{i}": z[i] for i in rng.permutation(8)})
    # P(event) is about 0.0545 under this rule. Keep the marginal rate
    # approximately unchanged when switching between signal and noise.
    p = 0.01 + 0.46 * (z[0] > 1.3)
    q = 0.01 + 0.46 * (z[1] > 1.3)
    start, end = ["x0"], ["x0"]
    transition = TRAIN // 2
    alternative = None
    if case == "weak":
        p = 0.02 + 0.04 * (z[0] > 0.75)
        transition = None
    elif case in ("emerging", "late"):
        if case == "late":
            transition = 3 * TRAIN // 4
        p[:transition] = 0.0545
        start = []
    elif case == "vanishing":
        p[transition:] = 0.0545
        end = []
    elif case == "reversal":
        p[transition:] = 0.01 + 0.46 * (z[0, transition:] < -1.3)
    elif case in ("switch", "future_only"):
        end = ["x1"]
        if case == "future_only":
            transition = TRAIN
            alternative = p.copy()
        p[transition:] = q[transition:]
    elif case == "gradual":
        transition = [TRAIN // 4, 3 * TRAIN // 4]
        weight = np.clip((np.arange(n) - transition[0]) / (TRAIN // 2), 0.0, 1.0)
        p = (1 - weight) * p + weight * q
        end = ["x1"]
    # weak and emerging reproduce the exact earlier stability experiment.
    if alternative is None:
        y = rng.binomial(1, p)
    else:
        # The counterfactual keeps both the fitted selector and the model
        # predictions unchanged. Only the test outcomes differ.
        u = rng.random(n)
        y = u < p
        alternative = (u[TRAIN:] < alternative[TRAIN:]).astype(np.int8)
    return x, y.astype(np.int8), start, end, transition, alternative
