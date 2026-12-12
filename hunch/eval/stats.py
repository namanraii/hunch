"""Bootstrap intervals over games."""

from __future__ import annotations

import numpy as np


def bootstrap_ratio_ci(
    numerators: list[float],
    denominators: list[float],
    seed: int,
    resamples: int = 2000,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Pooled rate sum(num)/sum(den) with a cluster bootstrap over games (one pair per game).

    Steps inside one game are not independent, so games are resampled, not steps.
    """
    if not numerators or sum(denominators) <= 0:
        return 0.0, 0.0, 0.0
    num = np.asarray(numerators, dtype=np.float64)
    den = np.asarray(denominators, dtype=np.float64)
    point = float(num.sum() / den.sum())
    if len(num) == 1:
        return point, point, point
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(num), size=(resamples, len(num)))
    totals = den[draws].sum(axis=1)
    rates = np.where(totals > 0, num[draws].sum(axis=1) / np.maximum(totals, 1e-12), 0.0)
    low, high = np.quantile(rates, [alpha / 2, 1 - alpha / 2])
    return point, float(low), float(high)


def bootstrap_mean_ci(
    values: list[float], seed: int, resamples: int = 2000, alpha: float = 0.05
) -> tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 1:
        point = float(array[0])
        return point, point, point
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(array), size=(resamples, len(array)))
    means = array[draws].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(array.mean()), float(low), float(high)
