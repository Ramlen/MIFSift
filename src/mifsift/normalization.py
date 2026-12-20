"""Entropy scales for discrete mutual information and excess pair information."""

from __future__ import annotations

import numpy as np

MODES = ("target", "feature", "geometric", "arithmetic", "min", "max", "none")


def denominator(mode, hx, hy):
    """Return the chosen scale for broadcastable feature and target entropies."""
    if not (np.isscalar(hx) and np.isscalar(hy)):
        hx, hy = np.broadcast_arrays(np.asarray(hx, dtype=float), np.asarray(hy, dtype=float))
    if mode == "target":
        return hy
    if mode == "feature":
        return hx
    if mode == "geometric":
        return np.sqrt(hx * hy)
    if mode == "arithmetic":
        return (hx + hy) * 0.5
    if mode == "min":
        return np.minimum(hx, hy)
    if mode == "max":
        return np.maximum(hx, hy)
    if mode == "none":
        return 1.0 if np.isscalar(hx) else np.ones_like(hx)
    raise ValueError(f"Unknown MI normalization: {mode!r}")


def divide(value, scale):
    """Give degenerate, zero-entropy observations a zero score, including in resamples."""
    if np.isscalar(value) and np.isscalar(scale):
        return float(value / scale) if scale > 1e-13 else 0.0
    value, scale = np.broadcast_arrays(value, scale)
    return np.divide(value, scale, out=np.zeros(value.shape, dtype=float), where=scale > 1e-13)


def metric_name(cfg, *, pair=False):
    """Preserve the historical target-normalized labels."""
    mode = cfg.mi_normalization
    if mode == "none":
        prefix = "corrected_" if cfg.bias_correction else ""
        return prefix + ("pair_gain_nats" if pair else "mi_nats")
    if pair:
        base = "corrected_pair_gain" if cfg.bias_correction else "normalized_pair_gain"
    else:
        base = "corrected_nmi" if cfg.bias_correction else "nmi"
    return base if mode == "target" else f"{base}_{mode}"


def report_fields(cfg, value, hx, hy):
    """Optional columns for one observed numerator and a fixed feature or pair."""
    if cfg.mi_normalization == "target" and not cfg.mi_report_all:
        return {}
    fields = dict(
        mi_normalization=cfg.mi_normalization,
        mi_denominator=denominator(cfg.mi_normalization, hx, hy),
    )
    if cfg.mi_report_all:
        for mode in MODES:
            fields["score_" + mode] = divide(value, denominator(mode, hx, hy))
    return fields
