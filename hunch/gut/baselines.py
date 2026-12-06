"""Output-uncertainty baselines and the position-only control."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression


def mean_logprob(logprobs: list[float]) -> float:
    if not logprobs:
        return 0.0
    return float(np.mean(logprobs))


def min_logprob(logprobs: list[float]) -> float:
    if not logprobs:
        return 0.0
    return float(np.min(logprobs))


def predictive_entropy(probs: np.ndarray) -> float:
    total = float(np.sum(probs))
    if total <= 0:
        return 0.0
    clipped = np.clip(probs / total, 1e-12, 1.0)
    return float(-np.sum(clipped * np.log(clipped)))


def verbalized_confidence(text: str) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?)\s*%?", text)
    if match is None:
        return None
    value = float(match.group(1))
    if "%" in text[match.start() : match.end() + 1] or value > 1:
        value /= 100.0
    return float(min(1.0, max(0.0, value)))


def self_consistency_disagreement(actions: list[str]) -> float:
    if not actions:
        return 0.0
    top = Counter(actions).most_common(1)[0][1]
    return 1.0 - top / len(actions)


def position_only_scores(
    step_index: np.ndarray, prompt_len: np.ndarray, labels: np.ndarray, seed: int
) -> np.ndarray:
    """Fit a probe on position features alone. High accuracy here means the gut is a clock."""
    features = np.column_stack([step_index.astype(np.float64), prompt_len.astype(np.float64)])
    if len(np.unique(labels)) < 2:
        return np.full(len(labels), float(labels[0]) if len(labels) else 0.0)
    model = LogisticRegression(C=1.0, max_iter=200, random_state=seed)
    model.fit(features, labels)
    return np.asarray(model.predict_proba(features)[:, 1], dtype=np.float64)
