from __future__ import annotations

import numpy as np

from app.models.schemas import RetrievedChunk


def mmr_rerank(
    query: list[float], candidates: list[RetrievedChunk], k: int, lambda_: float
) -> list[RetrievedChunk]:
    """Maximal marginal relevance: keep relevant chunks while avoiding near-duplicates."""
    if len(candidates) <= 1 or any(c.embedding is None for c in candidates):
        return candidates[:k]
    matrix = np.vstack([c.embedding for c in candidates]).astype(np.float32)
    matrix /= np.where(np.linalg.norm(matrix, axis=1, keepdims=True) == 0, 1.0, np.linalg.norm(matrix, axis=1, keepdims=True))
    relevance = np.asarray([c.score for c in candidates])
    selected = [0]
    remaining = list(range(1, len(candidates)))
    while remaining and len(selected) < k:
        redundancy = (matrix[remaining] @ matrix[selected].T).max(axis=1)
        marginal = lambda_ * relevance[remaining] - (1 - lambda_) * redundancy
        selected.append(remaining.pop(int(np.argmax(marginal))))
    return [candidates[i] for i in selected]
