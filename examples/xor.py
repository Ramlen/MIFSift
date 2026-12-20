"""A balanced XOR distribution. Both single features are marginally independent of Y."""

import numpy as np

from mifsift import Config, select

x = np.tile([[0, 0], [1, 1], [0, 1], [1, 0]], (500, 1))
y = x[:, 0] ^ x[:, 1]
report = select(
    x,
    y,
    features=[1],
    conditional=[0],
    method=["mi", "mrmr", "cmim", "jmi", "newton", "tree", "boost"],
    device="cpu",
    config=Config(bias_correction=False),
)
print(
    report[["method", "metric", "score", "mi", "omitted_term", "selected"]].to_string(index=False)
)
