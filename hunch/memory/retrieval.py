"""Maximal marginal relevance over a small in-memory library."""

from __future__ import annotations

import numpy as np

from hunch.textutil import cosine


def mmr_indices(
    query: np.ndarray, vectors: list[np.ndarray], k: int, diversity: float = 0.7
) -> list[int]:
    if k <= 0 or not vectors:
        return []
    chosen: list[int] = []
    remaining = set(range(len(vectors)))
    while remaining and len(chosen) < k:
        best: int | None = None
        best_score = -1e9
        for index in sorted(remaining):
            relevance = cosine(query, vectors[index])
            redundancy = 0.0
            if chosen:
                redundancy = max(cosine(vectors[index], vectors[other]) for other in chosen)
            score = diversity * relevance - (1.0 - diversity) * redundancy
            if score > best_score:
                best_score = score
                best = index
        if best is None:
            break
        chosen.append(best)
        remaining.remove(best)
    return chosen
