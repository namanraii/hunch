"""Bootstrap intervals over games."""

from __future__ import annotations

import numpy as np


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
