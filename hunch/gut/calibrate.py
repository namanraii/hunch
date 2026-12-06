"""Isotonic calibration, including a conservative online update during wake."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression


class OnlineCalibrator:
    def __init__(self) -> None:
        self.scores: list[float] = []
        self.labels: list[int] = []
        self._xs: np.ndarray | None = None
        self._ys: np.ndarray | None = None

    def observe(self, score: float, label: int) -> None:
        self.scores.append(float(score))
        self.labels.append(int(label))

    def fit(self) -> bool:
        if len(self.scores) < 4 or len(set(self.labels)) < 2:
            return False
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(np.asarray(self.scores), np.asarray(self.labels))
        self._xs = np.asarray(iso.X_thresholds_, dtype=np.float64)
        self._ys = np.asarray(iso.y_thresholds_, dtype=np.float64)
        return True

    def apply(self, score: float) -> float:
        if self._xs is None or self._ys is None or len(self._xs) == 0:
            return float(score)
        return float(np.interp(score, self._xs, self._ys))


def fit_isotonic(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if len(scores) < 4 or len(np.unique(labels)) < 2:
        return None
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(scores, labels)
    return (
        np.asarray(iso.X_thresholds_, dtype=np.float64),
        np.asarray(iso.y_thresholds_, dtype=np.float64),
    )


def apply_isotonic(score: float, xs: np.ndarray, ys: np.ndarray) -> float:
    if len(xs) == 0:
        return float(score)
    return float(np.interp(score, xs, ys))
